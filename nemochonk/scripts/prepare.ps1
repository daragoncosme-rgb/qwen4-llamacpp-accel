# Clones Strata at the commit these patches were written for and applies them.
param([string]$Dest = "Strata-nemochonk")
$ErrorActionPreference = "Stop"
$base = "464a7bde8c67caf98a65a971fa8bc9856720941c"
$patches = Get-ChildItem (Join-Path $PSScriptRoot "..\patches\*.patch") | Sort-Object Name
git clone -c core.autocrlf=false https://github.com/Niko1221/Strata $Dest
if ($LASTEXITCODE) { throw "git clone failed" }
git -C $Dest checkout -q $base
if ($LASTEXITCODE) { throw "commit $base not found" }
foreach ($p in $patches) {
    git -C $Dest apply --index $p.FullName
    if ($LASTEXITCODE) { throw "patch failed: $($p.Name)" }
    "applied $($p.Name)"
}
"Ready: $Dest"
