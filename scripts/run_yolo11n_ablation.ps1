# Select the recorded cases without reusing the archived run names or checkpoints.
param(
    [ValidateSet('E0', 'E1', 'E2', 'E3')] [string] $Case,
    [ValidateSet(42)] [int] $Seed = 42,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')] [string] $Prefix = 'course',
    [switch] $DryRun
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $PSScriptRoot 'run_yolo11n_full.ps1'
$index = Join-Path $root 'experiments\experiment_records.csv'
$selected = @(Import-Csv -LiteralPath $index -Encoding utf8 | Where-Object {
    (-not $Case -or $_.id -eq $Case) -and ([int]$_.seed -eq $Seed)
})
if (-not $selected.Count) { throw 'No matching experiment in experiment_records.csv.' }

foreach ($row in $selected) {
    $name = $Prefix + '_' + $row.experiment
    if ($name -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]*$') { throw 'Invalid experiment name.' }
    $settings = @{
        RunName = $name
        Seed = [int]$row.seed
        CloseMosaic = [int]$row.close_mosaic
        Scale = $row.scale
        Batch = 32
    }
    Write-Output ("{0}: seed={1} close_mosaic={2} scale={3} batch=32" -f $name,$row.seed,$row.close_mosaic,$row.scale)
    if ($DryRun) { continue }

    $record = [ordered]@{
        settings = $settings
        git_commit = $null
        source_hashes = [ordered]@{}
        manifest_hashes = [ordered]@{}
    }
    if ((Test-Path -LiteralPath (Join-Path $root '.git')) -and (Get-Command git -ErrorAction SilentlyContinue)) {
        $commit = & git -C $root rev-parse --verify HEAD 2>$null
        if ($LASTEXITCODE -eq 0) { $record.git_commit = $commit }
    }
    foreach ($part in 'train','val') {
        $manifest = Join-Path $root ("datasets\coco\{0}2017.txt" -f $part)
        $hash = (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash.ToLowerInvariant()
        $reference = $row.($part + '_manifest_sha256')
        if ($hash -ne $reference) { throw "Data manifest does not match the archived split: $part" }
        $record.manifest_hashes[$part] = $hash
    }
    foreach ($file in 'scripts/run_yolo11n_full.ps1','scripts/run_yolo11n_val.ps1','src/reproduce_yolo11n.py','scripts/run_yolo11n_ablation.ps1') {
        $record.source_hashes[$file] = (Get-FileHash -LiteralPath (Join-Path $root $file) -Algorithm SHA256).Hash
    }
    $directory = Join-Path $root "runs\$name"
    $path = Join-Path $directory 'reproduction.json'
    $json = $record | ConvertTo-Json -Depth 5
    if (Test-Path -LiteralPath $path) {
        if ((Get-Content -LiteralPath $path -Raw).Trim() -ne $json.Trim()) {
            throw "Run settings or inputs changed. Use a new -Prefix for $name."
        }
    } else {
        if ((Test-Path -LiteralPath $directory) -or (Test-Path -LiteralPath ($directory + '_val'))) {
            throw "Existing untracked run. Choose a new -Prefix for $name."
        }
        New-Item -ItemType Directory -Path $directory -Force | Out-Null
        Set-Content -LiteralPath $path -Value $json -Encoding utf8
    }
    & $runner @settings
}
