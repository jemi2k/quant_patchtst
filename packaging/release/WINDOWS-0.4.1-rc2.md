# Quant Futures Workstation 0.4.1-rc2 for Windows x64

**Pre-release targeting Windows 11 x64.** Choose the per-user setup EXE for Start Menu and desktop shortcuts, or extract the complete portable ZIP and run `QuantWorkstation.exe`. Both include PSF embedded Python 3.10.11 and 3.8.5, Qt, CPU PyTorch, the isolated DIB worker, the ETH recording and 15 official models. No separate Python or Conda installation is required.

```powershell
Get-FileHash -Algorithm SHA256 .\quant-workstation-0.4.1-rc2-windows-x64-setup.exe
```

Compare the printed value with the installer entry in `SHA256SUMS`. The installer is unsigned. Use **Dashboard → Recorded ETH · January 2020** for the offline demonstration. Close the app before uninstalling from Windows Settings. Keep recordings outside the application directory.

The installer payload and ZIP matched at 20,169 application paths. A clean Windows 11 client installation, restart and uninstall remain to be independently qualified. Hosted Windows Server checks have a separate [CI run history](https://github.com/jemi2k/quant_patchtst/actions/workflows/windows-release-check.yml). Production live connectivity also remains unqualified. See the [installation and recovery guide](https://github.com/jemi2k/quant_patchtst/blob/master/docs/WORKSTATION.md) and [acceptance checklist](https://github.com/jemi2k/quant_patchtst/blob/master/docs/INSTALLATION_TESTS.md). The accompanying MIT grant for the official weights supersedes earlier packaging notes about model licensing.
