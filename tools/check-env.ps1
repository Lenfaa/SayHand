$ErrorActionPreference='Stop'
foreach ($tool in 'cargo','rustc','node','python') {
    Get-Command $tool -ErrorAction Stop | Select-Object Name,Source
}
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (!(Test-Path $vswhere)) { throw "Install VS Build Tools with Desktop development with C++" }
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw "Missing MSVC x64" }
if (!(Get-Command cmake -ErrorAction SilentlyContinue)) {
    $env:PATH = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;$env:PATH"
}
Get-Command cmake -ErrorAction Stop | Select-Object Name,Source
$env:CMAKE_POLICY_VERSION_MINIMUM="3.5"
$env:CARGO_PROFILE_RELEASE_LTO="false"
$env:PYTHONUTF8="1"
