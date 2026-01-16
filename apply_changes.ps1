# filepath: apply_changes.ps1
# C:\llama_cpp_custm縺ｮ螟画峩繧貞挨迺ｰ蠅・・llama.cpp縺ｫ驕ｩ逕ｨ

$CustomRoot = $PSScriptRoot
$TargetRoot = Read-Host "Enter target llama.cpp path (e.g., C:\llama_cpp_prod)"

if (-not (Test-Path $TargetRoot)) {
    Write-Host "Error: Target directory does not exist: $TargetRoot" -ForegroundColor Red
    exit 1
}

# 繝舌ャ繧ｯ繧｢繝・・繝・ぅ繝ｬ繧ｯ繝医Μ菴懈・
$BackupRoot = "$TargetRoot_backup_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
New-Item -ItemType Directory -Path $BackupRoot -Force | Out-Null
Write-Host "Backup directory: $BackupRoot" -ForegroundColor Yellow

# 螟画峩繝輔ぃ繧､繝ｫ繧貞叙蠕・
$ChangeLog = Join-Path $CustomRoot "changespg.txt"
if (-not (Test-Path $ChangeLog)) {
    Write-Host "Error: changespg.txt not found" -ForegroundColor Red
    exit 1
}

$ChangedFiles = Get-Content -Path $ChangeLog -Encoding UTF8 | Where-Object { 
    $_ -match "^C:\\llama_cpp\\" 
} | ForEach-Object {
    $_.Substring("C:\llama_cpp\".Length)
}

Write-Host "=== Applying Changes ===" -ForegroundColor Cyan
Write-Host "Custom source: $CustomRoot"
Write-Host "Target: $TargetRoot"
Write-Host "Backup: $BackupRoot
"

$AppliedCount = 0
$SkippedCount = 0

foreach ($RelPath in $ChangedFiles) {
    $CustomPath = Join-Path $CustomRoot $RelPath
    $TargetPath = Join-Path $TargetRoot $RelPath
    $BackupPath = Join-Path $BackupRoot $RelPath
    
    # 繝・ぅ繝ｬ繧ｯ繝医Μ縺ｮ縺ｿ縺ｮ繧ｨ繝ｳ繝医Μ縺ｯ繧ｹ繧ｭ繝・・
    if ((Test-Path $CustomPath) -and (Test-Path $CustomPath -PathType Container)) {
        continue
    }
    
    if (-not (Test-Path $CustomPath)) {
        Write-Host "[SKIP] Custom file missing: $RelPath" -ForegroundColor Yellow
        $SkippedCount++
        continue
    }
    
    # 譌｢蟄倥ヵ繧｡繧､繝ｫ繧偵ヰ繝・け繧｢繝・・
    if (Test-Path $TargetPath) {
        $BackupDir = Split-Path $BackupPath -Parent
        if (-not (Test-Path $BackupDir)) {
            New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
        }
        Copy-Item -Path $TargetPath -Destination $BackupPath -Force
    }
    
    # 繧ｫ繧ｹ繧ｿ繝繝輔ぃ繧､繝ｫ繧帝←逕ｨ
    $TargetDir = Split-Path $TargetPath -Parent
    if (-not (Test-Path $TargetDir)) {
        New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
    }
    Copy-Item -Path $CustomPath -Destination $TargetPath -Force
    Write-Host "[APPLIED] $RelPath" -ForegroundColor Green
    $AppliedCount++
}

Write-Host "
=== Apply Summary ===" -ForegroundColor Cyan
Write-Host "Applied files: $AppliedCount" -ForegroundColor Green
Write-Host "Skipped files: $SkippedCount" -ForegroundColor Yellow
Write-Host "Backup location: $BackupRoot" -ForegroundColor Yellow
Write-Host "
Next steps:" -ForegroundColor Cyan
Write-Host "1. cd $TargetRoot"
Write-Host "2. cmake -B build"
Write-Host "3. cmake --build build --config Release -j 4"
