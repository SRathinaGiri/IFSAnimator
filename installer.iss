[Setup]
AppName=IFS Animator
AppVersion=0.9.0
AppPublisher=IFS Animator
DefaultDirName={autopf}\IFS Animator
DefaultGroupName=IFS Animator
OutputDir=installer
OutputBaseFilename=IFSAnimatorSetup
Compression=lzma
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "dist\IFS Animator\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Icons]
Name: "{group}\IFS Animator"; Filename: "{app}\IFS Animator.exe"
Name: "{commondesktop}\IFS Animator"; Filename: "{app}\IFS Animator.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\IFS Animator.exe"; Description: "Launch IFS Animator"; Flags: nowait postinstall skipifsilent
