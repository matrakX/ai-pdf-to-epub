[Setup]
AppId=matrakX.PDFtoEPUB
AppName=PDF to EPUB
AppVersion=1.0.0
DefaultDirName={localappdata}\Programs\PDF to EPUB
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
OutputDir=..\dist
OutputBaseFilename=PDF-to-EPUB-Windows-x64-Setup
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"
[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked
[Files]
Source: "..\build\app\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{autoprograms}\PDF to EPUB"; Filename: "{app}\python\pythonw.exe"; Parameters: "-I -B ""{app}\launch.py"""; WorkingDir: "{app}"
Name: "{autodesktop}\PDF to EPUB"; Filename: "{app}\python\pythonw.exe"; Parameters: "-I -B ""{app}\launch.py"""; WorkingDir: "{app}"; Tasks: desktopicon
