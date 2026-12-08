# Run in a fresh Windows 11 x64 user session from outside the source tree.
# Keep the JSON receipt for review together with the checksum used at installation.
param(
    [Parameter(Mandatory=$true)][string]$Installer,
    [Parameter(Mandatory=$true)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$ExpectedSHA256,
    [Parameter(Mandatory=$true)][string]$Receipt,
    [switch]$HostedServerSmoke
)
$ErrorActionPreference = 'Stop'
$os = Get-CimInstance Win32_OperatingSystem
$isX64 = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq 'X64'
if (!$isX64 -or [int]$os.BuildNumber -lt 22000) { throw 'Unsupported Windows build or architecture.' }
if ($HostedServerSmoke) {
    if ($os.ProductType -ne 3 -or $env:GITHUB_ACTIONS -ne 'true') {
        throw 'Hosted server smoke requires a GitHub Actions Windows Server runner.'
    }
    $coverage = 'windows-server-ci-smoke'
} else {
    if ($os.ProductType -ne 1) { throw 'Native qualification requires Windows 11 x64 client.' }
    $coverage = 'windows-11-client'
}
if (Test-Path $Receipt) { throw 'Use a new receipt path.' }
$Receipt = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Receipt)
$Installer = (Resolve-Path $Installer).Path
$actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $Installer).Hash
if ($actual -ne $ExpectedSHA256) { throw 'Installer checksum differs.' }
$dst = Join-Path $env:LOCALAPPDATA 'QuantPatchTST\Workstation-0.4.1-rc2'
if (Test-Path $dst) { throw 'The candidate is already installed. Use a clean VM snapshot.' }
$p = Start-Process -Wait -PassThru -FilePath $Installer -ArgumentList '/S'
if ($p.ExitCode -ne 0) { throw "Installer exited $($p.ExitCode)" }
$link = Join-Path ([Environment]::GetFolderPath('Programs')) 'Quant Futures Workstation 0.4.1-rc2.lnk'
if (!(Test-Path $link)) { throw 'Start Menu shortcut missing.' }
$target = (New-Object -ComObject WScript.Shell).CreateShortcut($link).TargetPath
if ($target -ne (Join-Path $dst 'QuantWorkstation.exe')) { throw 'Shortcut target differs.' }
$env:QUANT_PATCHTST_DIB_PYTHON = Join-Path $dst 'dib\python.exe'
$env:QUANT_PATCHTST_OFFICIAL_BUNDLE = Join-Path $dst 'models\final-v1'
$env:QT_QPA_PLATFORM = 'windows'
$env:OMP_NUM_THREADS = '1'
$probe = Join-Path $env:TEMP ("workstation-replay-" + [guid]::NewGuid() + ".json")
Push-Location $env:TEMP
try {
    & "$dst\runtime\python.exe" -IB "$dst\qualify_linux.py" --output $probe
    if ($LASTEXITCODE -ne 0) { throw "Installed Qt replay exited $LASTEXITCODE" }
    $r = Get-Content -Raw $probe | ConvertFrom-Json
    if (!$r.all_compared_fields_equal -or $r.model_count -ne 15 -or $r.qt_platform -ne 'windows') {
        throw 'Native replay/restart acceptance failed.'
    }
    Write-Host "Replay and mid-bar recovery passed: $($r.compared_bar_rows) bars, $($r.compared_signal_rows) signals."
    Start-Process $link
    $until = (Get-Date).AddSeconds(60)
    do {
        Start-Sleep -Milliseconds 300
        $window = Get-Process pythonw -ErrorAction SilentlyContinue | Where-Object {
            $_.Path -eq "$dst\runtime\pythonw.exe" -and $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle -eq 'Quant Futures Workstation'
        } | Select-Object -First 1
    } until ($window -or (Get-Date) -gt $until)
    if (!$window) { throw 'The shortcut did not open the expected workstation window.' }
    # Get-Process discovers a process by ID. Retain its native handle before
    # requesting close so the exit code remains available after it terminates.
    $handle = $window.Handle
    Write-Host "Closing window '$($window.MainWindowTitle)', PID $($window.Id), handle $handle."
    if (!$window.CloseMainWindow()) { throw 'The workstation window rejected the close request.' }
    if (!$window.WaitForExit(30000)) { throw 'The workstation remained open 30 seconds after close.' }
    if ($null -eq $window.ExitCode) { throw 'The probe could not read the workstation exit code.' }
    if ($window.ExitCode -ne 0) { throw "The workstation exited with code $($window.ExitCode)." }
    # NSIS can relaunch its uninstaller from TEMP. Wait for the actual cleanup.
    $un = Start-Process -PassThru -Wait "$dst\Uninstall.exe" -ArgumentList '/S'
    $until = (Get-Date).AddSeconds(120)
    while (((Test-Path $target) -or (Test-Path $link) -or (Test-Path "$dst\Uninstall.exe")) -and (Get-Date) -lt $until) {
        Start-Sleep -Milliseconds 200
    }
    if ($un.ExitCode -ne 0 -or (Test-Path $target) -or (Test-Path $link) -or (Test-Path "$dst\Uninstall.exe")) {
        throw 'Uninstaller did not remove the application and shortcuts.'
    }
    [ordered]@{coverage=$coverage;os=$os.Caption;build=$os.BuildNumber;arch='x64';installer_sha256=$actual;
        runtime='bundled CPU';shortcut_open_and_close=$true;uninstall=$true;replay=$r} |
        ConvertTo-Json -Depth 12 | Set-Content -Encoding UTF8 $Receipt
} finally { Pop-Location }
