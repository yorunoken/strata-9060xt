[Setup]
AppId=Strata-Radeon-{#Card}
AppName=Strata Radeon {#Card}
AppVersion={#Revision}
DefaultDirName={localappdata}\Programs\Strata-Radeon-{#Card}
DisableDirPage=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
WizardStyle=modern
SetupIconFile=..\..\app\desktop\src-tauri\icons\icon.ico
UninstallDisplayIcon={app}\strata.ico
OutputDir=..\..\dist
OutputBaseFilename=Strata-{#Card}-windows-x64-setup
Compression=lzma2/fast
SolidCompression=yes

[Files]
Source: "..\..\dist\strata-windows-x64-hip\*"; DestDir: "{app}\engine"; Flags: recursesubdirs ignoreversion
Source: "..\..\dist\control\*"; DestDir: "{app}\control"; Flags: recursesubdirs ignoreversion
Source: "launch.py"; DestDir: "{app}\control"; Flags: ignoreversion
Source: "..\expert-profile-trace.bin"; DestDir: "{app}\control\data"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\app\desktop\src-tauri\icons\icon.ico"; DestDir: "{app}"; DestName: "strata.ico"; Flags: ignoreversion

[Icons]
Name: "{userprograms}\Strata Radeon {#Card}"; Filename: "{app}\control\python\python.exe"; Parameters: "-I -B -X utf8 ""{app}\control\launch.py"""; WorkingDir: "{app}"; IconFilename: "{app}\strata.ico"

[Run]
Filename: "{app}\control\python\python.exe"; Parameters: "-I -B -X utf8 ""{app}\control\launch.py"""; WorkingDir: "{app}"; Description: "Open Strata Radeon {#Card}"; Flags: postinstall nowait skipifsilent
