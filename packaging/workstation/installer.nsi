Unicode true
!include "x64.nsh"
!include "WinVer.nsh"
Name "Quant Futures Workstation ${VERSION}"
OutFile "${INSTALLER}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\QuantPatchTST\Workstation-${VERSION}"
SetCompressor zlib
ShowInstDetails show
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles
!define KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\QuantPatchTST-Workstation-${VERSION}"
!define LINK "Quant Futures Workstation ${VERSION}.lnk"

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "This package requires Windows 11 x64." /SD IDOK
    Abort
  ${EndIf}
  ReadRegStr $0 HKLM "SOFTWARE\Microsoft\Windows NT\CurrentVersion" "CurrentBuildNumber"
  IntCmp $0 22000 okay old okay
  old:
    MessageBox MB_ICONSTOP "This package requires Windows 11 build 22000 or later." /SD IDOK
    Abort
  okay:
  IfFileExists "$INSTDIR\*.*" 0 empty
    MessageBox MB_ICONSTOP "The destination already exists. Uninstall the existing version before reinstalling." /SD IDOK
    Abort
  empty:
FunctionEnd

Section "Workstation"
  SetShellVarContext current
  SetOutPath "$INSTDIR"
  File /r "${STAGE}/*"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateShortcut "$SMPROGRAMS\${LINK}" "$INSTDIR\QuantWorkstation.exe"
  CreateShortcut "$DESKTOP\${LINK}" "$INSTDIR\QuantWorkstation.exe"
  WriteRegStr HKCU "${KEY}" "DisplayName" "Quant Futures Workstation"
  WriteRegStr HKCU "${KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
SectionEnd

Section "Uninstall"
  SetShellVarContext current
  Delete "$SMPROGRAMS\${LINK}"
  Delete "$DESKTOP\${LINK}"
  !include "${OWNED_FILES}"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${KEY}"
SectionEnd
