; CockpitTrack installer script
#define MyAppName "CockpitTrack"
#define MyAppVersion "1.1.0"
#define MyAppExeName "CockpitTrack.exe"

[Setup]
AppId={{7C3E2A91-5B64-4D0E-9F18-C0C917A4B6D2}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher=CockpitTrack
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\CockpitTrack
DefaultGroupName=CockpitTrack
DisableProgramGroupPage=yes
SetupIconFile=CockpitTrack.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName=CockpitTrack
OutputDir=installer
OutputBaseFilename=CockpitTrack-{#MyAppVersion}-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
InfoAfterFile=QuickStart.txt

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "dist\CockpitTrack\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "QuickStart.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\CockpitTrack"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{group}\CockpitTrack Quick Guide"; Filename: "{app}\QuickStart.txt"
Name: "{autodesktop}\CockpitTrack"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch CockpitTrack"; Flags: nowait postinstall skipifsilent

