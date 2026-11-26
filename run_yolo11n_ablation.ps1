$ErrorActionPreference = 'Stop'
$workspace = $PSScriptRoot
$runProject = Join-Path $workspace 'runs'
$matrixDirectory = Join-Path $runProject 'yolo11n_ablation'
$gitDirectory = Join-Path $workspace 'yolo11n_experiment.git'
$gitArguments = @("--git-dir=$gitDirectory", "--work-tree=$workspace")
$workerShell = (Get-Process -Id $PID).Path
$runner = Join-Path $workspace 'run_yolo11n_full.ps1'
$sourceFiles = @(
    'download_coco_train.py',
    'reproduce_yolo11n.py',
    'run_yolo11n_val.ps1',
    'run_yolo11n_full.ps1',
    'run_yolo11n_ablation.ps1',
    'datasets/coco/coco_train2017.yaml',
    'datasets/coco/coco_val2017.yaml',
    'datasets/coco/train2017.txt',
    'datasets/coco/val2017.txt'
)
$experiments = @(
    @{ id='E0'; seed=42; close=10; scale='0.5' },
    @{ id='E1'; seed=42; close=5;  scale='0.5' },
    @{ id='E2'; seed=42; close=10; scale='0.7' },
    @{ id='E3'; seed=42; close=5;  scale='0.7' },
    @{ id='E0'; seed=43; close=10; scale='0.5' },
    @{ id='E3'; seed=43; close=5;  scale='0.7' }
)

New-Item -ItemType Directory -Path $matrixDirectory -Force | Out-Null
$lock = [IO.File]::Open((Join-Path $matrixDirectory 'matrix.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $sourceCommit = & git @gitArguments rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $sourceCommit -notmatch '^[0-9a-f]{40}$') {
        throw 'Create the experiment source commit before launching the matrix'
    }
    $gpu = (nvidia-smi --query-gpu=name --format=csv,noheader | Select-Object -First 1).Trim()
    $trainManifest = (Get-FileHash -LiteralPath (Join-Path $workspace 'datasets\coco\train2017.txt')).Hash.ToLowerInvariant()
    $validationManifest = (Get-FileHash -LiteralPath (Join-Path $workspace 'datasets\coco\val2017.txt')).Hash.ToLowerInvariant()
    foreach ($case in $experiments) {
        & git @gitArguments diff --quiet $sourceCommit -- @sourceFiles
        if ($LASTEXITCODE -ne 0) { throw 'Training inputs or source changed after the recorded Git commit' }
        $runName = 'yolo11n_{0}_seed{1}' -f $case.id.ToLowerInvariant(), $case.seed
        $runDirectory = Join-Path $runProject $runName
        $metricsFile = Join-Path $runProject ($runName + '_val\metrics.json')
        $metadataFile = Join-Path $runDirectory 'experiment.json'
        New-Item -ItemType Directory -Path $runDirectory -Force | Out-Null
        if (Test-Path -LiteralPath $metadataFile) {
            $metadata = Get-Content -LiteralPath $metadataFile -Raw | ConvertFrom-Json
            if ($metadata.source_commit -ne $sourceCommit) { throw "Source commit mismatch for $runName" }
        } else {
            $metadata = [pscustomobject][ordered]@{
                id=$case.id
                seed=$case.seed
                close_mosaic=$case.close
                scale=[double]$case.scale
                train_count=118287
                val_count=5000
                gpu=$gpu
                source_commit=$sourceCommit
                train_manifest_sha256=$trainManifest
                val_manifest_sha256=$validationManifest
                started_at=(Get-Date).ToString('o')
            }
            $metadata | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath $metadataFile
        }
        if (Test-Path -LiteralPath $metricsFile) {
            Write-Output "$(Get-Date -Format o) $runName has completed metrics"
            continue
        }
        $logId = Get-Date -Format 'yyyyMMdd_HHmmss'
        $workerArguments = @(
            '-NoLogo', '-NoProfile', '-File', $runner, '-RunName', $runName,
            '-CloseMosaic', $case.close, '-Scale', $case.scale, '-Seed', $case.seed
        )
        $workerOptions = @{
            FilePath=$workerShell; ArgumentList=$workerArguments; WorkingDirectory=$workspace
            WindowStyle='Hidden'; Wait=$true; PassThru=$true
            RedirectStandardOutput=(Join-Path $runDirectory "train_$logId.stdout.log")
            RedirectStandardError=(Join-Path $runDirectory "train_$logId.stderr.log")
        }
        Write-Output "$(Get-Date -Format o) starting $runName"
        $worker = Start-Process @workerOptions
        if ($worker.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $metricsFile)) {
            throw "$runName failed with exit code $($worker.ExitCode)"
        }
        Write-Output "$(Get-Date -Format o) completed $runName"
    }
} finally {
    $lock.Dispose()
}
