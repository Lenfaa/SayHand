#requires -Version 7
param([switch]$Offline,[switch]$UseRsproxyCache,[string]$InstallDir,[string]$LicenseFile)
$ErrorActionPreference="Stop"
Set-Location (Split-Path $PSScriptRoot)
. "$PSScriptRoot/check-env.ps1"
if (!$env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR=Join-Path $PWD "target" }
$target = $env:CARGO_TARGET_DIR
$extra=@()
if ($Offline) { $env:CARGO_NET_OFFLINE="true" }
if ($UseRsproxyCache) {
    if (!$Offline) {throw "UseRsproxyCache is for offline builds only"}
    $extra=@('--config','source.crates-io.replace-with="rsproxy"','--config','source.rsproxy.registry="sparse+https://rsproxy.cn/index/"')
}
$version=(Select-String -Path Cargo.toml -Pattern '^version = "([^"]+)"'|Select-Object -First 1).Matches[0].Groups[1].Value
$tag="SayHand-$version-local-$(Get-Date -Format yyyyMMdd-HHmmss)"
$out=Join-Path $target $tag
New-Item -ItemType Directory -Path $out | Out-Null
cargo @extra test --locked --release --bin sayhand -- accounts:: settings_window:: services:: providers:: hearing:: offers:: transcriber:: write_along:: config::
if ($LASTEXITCODE) {throw "Regression failed"}
$html=Join-Path $target "check.html"
node tools/check-local-ui.cjs $html
if ($LASTEXITCODE) {throw "UI fixture failed"}
$edge="${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
$uri=([uri]$html).AbsoluteUri
$report=& $edge --headless --disable-gpu --disable-background-networking --no-first-run "--user-data-dir=$target\edge-test" --virtual-time-budget=1000 --dump-dom $uri 2>$null | Select-String '<body>PASS '
if (!$report) {throw "UI regression failed"}
$report.Line
cargo @extra build --locked --release
if ($LASTEXITCODE) {throw "Build failed"}
Copy-Item "$target/release/sayhand.exe" $out
Copy-Item "$target/release/terminal.exe" "$out/sayhand.com"
Copy-Item LICENSE,README*.md,defaults/SETTINGS.md,defaults/设置说明.md,docs/本地服务.md,.env.example $out
Copy-Item defaults/settings.toml $out
Copy-Item defaults/prompts $out -Recurse
New-Item -ItemType Directory -Path "$out/defaults" | Out-Null
Copy-Item defaults/settings.toml "$out/defaults"
Copy-Item defaults/prompts "$out/defaults" -Recurse
if ($LicenseFile) { Copy-Item -LiteralPath $LicenseFile -Destination "$out/THIRD-PARTY-LICENSES.txt" }
else {
    python tools/third_party.py "$out/THIRD-PARTY-LICENSES.txt"
    if ($LASTEXITCODE) {throw "Third-party licence generation failed"}
}
Set-Content "$out/build.txt" "$tag / $(rustc -V) / $(Get-FileHash Cargo.lock | Select-Object -ExpandProperty Hash)"
[IO.Compression.ZipFile]::CreateFromDirectory($out,"$out.zip",[IO.Compression.CompressionLevel]::Optimal,$true)
Get-FileHash "$out.zip"
if ($InstallDir) {
    $dir=(Resolve-Path -LiteralPath $InstallDir).Path
    if (!(Test-Path "$dir/settings.toml")) {throw "Select an existing SayHand directory"}
    $backup=Join-Path $dir "backup/$tag"
    New-Item -ItemType Directory -Path $backup | Out-Null
    foreach ($name in 'settings.toml','prompts','fallback-work.json','fallback-hear.json','sayhand-local.exe') {
        if(Test-Path "$dir/$name"){ Copy-Item -LiteralPath "$dir/$name" -Destination $backup -Recurse }
    }
    Copy-Item -LiteralPath "$out/sayhand.exe" -Destination "$dir/sayhand-local.exe"
    if ((Get-FileHash "$dir/sayhand-local.exe").Hash -ne (Get-FileHash "$out/sayhand.exe").Hash) {throw "Hash check failed"}
    "Backup $backup"
}
