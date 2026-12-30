{
  description = "Strata for Radeon (rx9060 fork): development shells for nix develop";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      inherit (nixpkgs) lib;

      # ROCm is packaged for x86_64-linux only. Other Linux systems get the CPU shell.
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = f: lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (
        system: pkgs:
        let
          # The Terminal, the server and the checks. Versions follow terminal/requirements.txt and
          # terminal/requirements-dev.txt; nixpkgs carries the same or a nearby release. The default
          # Python (3.14) is used: nixpkgs' Python 3.12 set no longer evaluates (sphinx dropped it), and the
          # requirements support Python 3.10 and newer.
          python = pkgs.python3.withPackages (
            ps: with ps; [
              # terminal/requirements.txt
              numpy
              jinja2
              regex
              pyyaml
              tqdm
              requests
              pillow
              psutil
              zstandard
              certifi
              truststore
              # terminal/requirements-dev.txt and requirements-monitor.txt
              pytest
              textual
            ]
          );

          # Everything that does not need a GPU toolkit.
          commonPackages = with pkgs; [
            python
            cmake
            ninja
            pkg-config
            git
            curl
            nodejs_24 # app/host and tools/check (Node 24.12 or newer)
            ffmpeg-headless # video input: ffmpeg and ffprobe
            nixfmt
          ];

          # Make .venv/bin/python, which rx9060/README.md and rx9060/run-qwen4-strata.sh use, point at the
          # Nix Python above (with its packages through --system-site-packages). Skip the README's
          # "python3 -m venv" and "pip install" lines in this shell: the packages come from nixpkgs, and pip
          # wheels do not load on NixOS. A .venv that this shell did not make (no .nix-python marker) is
          # left alone; a marked one is made again when the Python changes or it was replaced.
          venvHook = ''
            strata_root=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
            if [ -f "$strata_root/flake.nix" ] && [ -d "$strata_root/terminal" ]; then
              strata_venv=$strata_root/.venv
              if [ ! -e "$strata_venv" ] && [ ! -L "$strata_venv" ]; then
                strata_make_venv=1
              elif [ -f "$strata_venv/.nix-python" ]; then
                if [ ! -x "$strata_venv/bin/python" ] \
                  || [ "$(cat "$strata_venv/.nix-python")" != "${python}" ] \
                  || ! grep -q '^include-system-site-packages = true' "$strata_venv/pyvenv.cfg" 2>/dev/null; then
                  echo "strata: remaking $strata_venv for ${python}"
                  strata_make_venv=1
                fi
              fi
              if [ -n "''${strata_make_venv:-}" ]; then
                rm -rf "$strata_venv"
                ${python}/bin/python -m venv --system-site-packages --without-pip "$strata_venv" \
                  && echo "${python}" > "$strata_venv/.nix-python"
              fi
              unset strata_make_venv strata_venv
            fi
            unset strata_root
          '';

          cpu = pkgs.mkShell {
            name = "strata-cpu";
            packages = commonPackages;
            shellHook = venvHook + ''
              echo "Strata CPU shell: tools/check, the Terminal tests and app/host (no GPU toolkit)."
            '';
          };

          # app/desktop: the Tauri 2 shell (tools/packaging/appimage/build_appimage.sh lists the same libraries).
          desktop = pkgs.mkShell {
            name = "strata-desktop";
            inputsFrom = [ cpu ];
            packages = with pkgs; [
              rustc
              cargo
              rustfmt
              clippy
              xdg-utils
            ];
            buildInputs = with pkgs; [
              webkitgtk_4_1
              gtk3
              libsoup_3
              librsvg
              libayatana-appindicator
              openssl
              xdotool
            ];
            shellHook = venvHook + ''
              # WebKitGTK needs the NixOS graphics driver libraries (GL, EGL).
              export LD_LIBRARY_PATH=/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
              echo "Strata desktop shell: app/desktop (Tauri 2) and app/host."
            '';
          };
        in
        {
          inherit cpu desktop;
          default = if system == "x86_64-linux" then self.devShells.${system}.rocm else cpu;
        }
        // lib.optionalAttrs (system == "x86_64-linux") {
          rocm =
            let
              rocm = pkgs.rocmPackages;

              # One /opt/rocm-like root for the documented commands: ROCM_PATH/llvm/bin/clang++ (from clr),
              # ROCM_PATH/lib/cmake/<pkg>, ROCM_PATH/include/hip. Nixpkgs keeps each ROCm package in its own prefix.
              rocmRoot = pkgs.symlinkJoin {
                name = "strata-rocm-root";
                paths = with rocm; [
                  clr
                  rocm-core
                  rocm-device-libs
                  hipblas
                  hipblas-common
                  rocblas
                  hipblaslt
                ];
              };
            in
            pkgs.mkShell {
              name = "strata-rocm";
              packages =
                commonPackages
                ++ [ pkgs.bc ] # WARM=1 in the launcher
                ++ (with rocm; [
                  clr
                  rocminfo
                  rocm-smi
                ]);
              buildInputs = with rocm; [
                clr
                hipblas
                hipblas-common
                rocblas
                hipblaslt
              ];

              ROCM_PATH = rocmRoot;
              HIP_PLATFORM = "amd";
              HIP_COMPILER = "clang";
              HIP_RUNTIME = "rocclr";
              # The RX 9060 XT. Use gfx1101 for the RX 7800 XT. STRATA_HIP_ARCH is for the README's
              # -DCMAKE_HIP_ARCHITECTURES; STRATA_CHECK_HIP_ARCHS narrows tools/check's hip-compile step.
              STRATA_HIP_ARCH = "gfx1200";
              STRATA_CHECK_HIP_ARCHS = "gfx1200";

              shellHook = venvHook + ''
                # clr's setup hook sets HIP_PATH to clr alone; use the joined root like ROCM_PATH.
                export HIP_PATH=$ROCM_PATH
                # rx9060/devshell.sh: commands for building, getting the model and starting it (strata-help lists them).
                STRATA_ROOT=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
                if [ -f "$STRATA_ROOT/rx9060/devshell.sh" ]; then
                  . "$STRATA_ROOT/rx9060/devshell.sh"
                  if [ -t 1 ]; then
                    echo "Strata ROCm shell: ROCm ${rocm.clr.version}, arch $STRATA_HIP_ARCH."
                    echo "Note: rx9060's hipBLASLt table is for hipBLASLt 100401; with this ROCm the engine skips it."
                    echo
                    strata-help
                    echo
                    echo "Status:"
                    strata-status
                  fi
                fi
              '';
            };
        }
      );

      formatter = forAllSystems (system: pkgs: pkgs.nixfmt);
    };
}
