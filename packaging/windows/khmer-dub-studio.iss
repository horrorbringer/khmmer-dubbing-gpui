; Inno Setup 6 script for Khmer Dub Studio (Windows self-contained installer)
; Bundles khmer-dub-studio.exe, GStreamer 1.0 runtime DLLs & plugins, Python pipeline, and uv.
; Installs per-user by default (%LOCALAPPDATA%\Programs\Khmer Dub Studio) so no UAC prompt is
; required and in-app updates can safely update files in place.

#ifndef MyAppName
  #define MyAppName "Khmer Dub Studio"
#endif
#ifndef MyAppExeName
  #define MyAppExeName "khmer-dub-studio.exe"
#endif
#ifndef MyAppPublisher
  #define MyAppPublisher "Khmer Dub Studio"
#endif
#ifndef MyAppURL
  #define MyAppURL "https://github.com/horrorbringer/khmmer-dubbing-gpui"
#endif
#ifndef MyAppVersion
  #define MyAppVersion "0.3.16"
#endif
#ifndef MyAppNumericVersion
  #define MyAppNumericVersion "0.3.16.0"
#endif
#ifndef MyAppArch
  #define MyAppArch "x64compatible"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\staging\khmer-dub-studio-windows-x86_64"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif
#ifndef OutputBaseFilename
  #define OutputBaseFilename "khmer-dub-studio-windows-x86_64-setup"
#endif
#ifndef IconFile
  #define IconFile "khmer-dub-studio.ico"
#endif

[Setup]
AppId={{8F3B7D4E-9C2A-4F61-B2A5-6E4C1D9A8F02}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
VersionInfoVersion={#MyAppNumericVersion}
VersionInfoProductName={#MyAppName}
VersionInfoProductVersion={#MyAppVersion}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed={#MyAppArch}
ArchitecturesInstallIn64BitMode={#MyAppArch}
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\khmer-dub-studio.ico
UninstallDisplayName={#MyAppName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
#if MyAppArch == "arm64"
WindowsVersionNotSupported=This installer is for Windows ARM64 (Snapdragon) PCs only.%n%nFor standard Intel/AMD 64-bit Windows PCs, please download the windows-x86_64-setup.exe installer instead.
#else
WindowsVersionNotSupported=This installer requires 64-bit Windows (x64 or Windows 11 ARM64).
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\khmer-dub-studio.ico"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\khmer-dub-studio.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: files; Name: "{app}\*.old"
Type: files; Name: "{app}\lib\gstreamer-1.0\*.old"
Type: files; Name: "{app}\lib\gio\modules\*.old"
Type: files; Name: "{app}\libexec\gstreamer-1.0\*.old"
Type: filesandordirs; Name: "{app}\pipeline\__pycache__"
