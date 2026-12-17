# Strata for Radeon

Chat with Qwen4-35B-A3B on your own PC. This fork is tuned for the **16 GB RX 9060 XT** and also targets the **RX 7800 XT**. The model runs locally and opens in your browser.

| Your system | Where to start |
| --- | --- |
| Windows 10 or 11, 64-bit | [Download an installer](#windows) for your card. Experimental, text chat only. |
| Linux | [Build and run the fork](rx9060/README.md). Text, images and video. Tested on the RX 9060 XT. The RX 7800 XT build is experimental. |
| macOS | This fork's Radeon engine needs AMD HIP. There is no Mac build. |

## Windows

Use a 16 GB card and an up-to-date [AMD graphics driver](https://www.amd.com/en/support/download/drivers.html). Allow **80 GB of free space** on an SSD for the model, plus room for the app. The installer includes this fork's engine, Python and the AMD runtime.

1. Open [this fork's releases](https://github.com/yorunoken/strata-9060xt/releases). Under **Assets**, download the file that matches your card. If there are no installers yet, the first Windows release is still pending.
   - **RX 7800 XT** → `Strata-RX7800XT-windows-x64-setup.exe`
   - **RX 9060 XT** → `Strata-RX9060XT-windows-x64-setup.exe`
2. Double-click the installer. Choose a folder on your SSD where you can write files. The model goes in the `models` folder inside it.
3. Open **Strata Radeon** from the Start menu. When asked, type **Y** and press **Enter** to download Qwen4 and its data files (56.5 GB). Keep the window open while Strata checks and prepares the files. If the download stops, reopen Strata to resume.
4. Once the model loads, your browser opens [the local chat](http://127.0.0.1:8080). Send a message. Press **Ctrl+C** in the Strata window to stop it.

Next time, just open **Strata Radeon** from Start. Uninstalling the app leaves your model files in place.

The Windows installers are unsigned. Windows and Linux share engine code, but some memory optimizations require Linux and some GPU kernels require the RX 9060 XT. The speeds below were measured on Linux.

<details>
<summary>How the Windows installers are built</summary>

The [Windows workflow](.github/workflows/radeon-windows.yml) builds both cards on changes to the engine, launcher or packaging on `rx9060xt`. You can also run it manually under **Actions**. Each successful build saves its installer as a downloadable artifact. Pushing a release tag such as `rx9060.40` builds both installers and publishes them together with `SHA256SUMS.txt` after both checks pass.

</details>

## RX 9060 XT performance on Linux

In the rx9060.16 benchmarks, the fork averaged **116 tokens/s** writing replies with thinking off and **115 tokens/s** with thinking on, with its context limit set to **524,288 tokens (512K)**. Stock Strata v0.2.29 averaged **80** and **82 tokens/s** respectively with a 262,144-token (256K) limit. Both ran on the same RX 9060 XT and Ryzen 5 9600X with 32 GB RAM. The fork and stock used their respective launcher settings.

![Average reply speed in tokens per second. Thinking off: stock 80.3, fork 116.2. Thinking on: stock 81.6, fork 115.3.](rx9060/figures/reply-speed.png)

**Reading prompts.** Each run read fresh prompts of about 4K, 16K and 30K tokens. At 30K, the fork read 3,479 and 3,856 tokens/s across its two runs. The 512K figure is the available context window.

![Prompt throughput for both runs at 4K, 16K and 30K. The fork was faster than stock at each length.](rx9060/figures/prompt-speed.png)

**Prediction quality.** Perplexity changed by +0.08% on reply text and −0.30% on replies following a 16K prompt. Both 95% confidence intervals included zero. These tests measured text prediction. Coding and reasoning tasks were outside their scope.

![Perplexity change against stock. The 95% intervals span −1.14% to +1.20% on reply text and −0.91% to +0.28% after a 16K prompt.](rx9060/figures/quality-against-stock.png)

Both engines used the same ISTA IQ3_XXS model weights and the same Unsloth IQ4_NL n-gram table for these measurements. The current install guide uses ISTA’s BF16 n-gram table. Its performance and prediction quality have not been benchmarked here.

Based on Strata. Distributed under the [MIT license](LICENSE).
