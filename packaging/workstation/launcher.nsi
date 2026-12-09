Unicode true
Name "Quant Futures Workstation"
OutFile "${LAUNCHER}"
RequestExecutionLevel user
SilentInstall silent
AutoCloseWindow true

!ifndef ENTRY
!define ENTRY "quant_patchtst.workstation.desktop"
!endif

Section
  System::Call 'kernel32::SetEnvironmentVariableW(w "QUANT_PATCHTST_OFFICIAL_BUNDLE", w "$EXEDIR\models\final-v1")'
  System::Call 'kernel32::SetEnvironmentVariableW(w "QUANT_PATCHTST_DIB_PYTHON", w "$EXEDIR\dib\python.exe")'
  System::Call 'kernel32::SetEnvironmentVariableW(w "SSL_CERT_FILE", w "$EXEDIR\runtime\Lib\site-packages\certifi\cacert.pem")'
  SetOutPath "$EXEDIR"
  ClearErrors
  Exec '"$EXEDIR\runtime\pythonw.exe" -IB -m ${ENTRY}'
  IfErrors 0 done
  MessageBox MB_ICONSTOP "The workstation runtime could not start. Extract the full archive or reinstall the application."
  SetErrorLevel 1
  done:
SectionEnd
