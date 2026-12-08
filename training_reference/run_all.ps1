# 1. Chạy từ thư mục gốc dự án E:\Work_Space\router-benchmark bằng lệnh: .\scripts\router\v1\run_all.ps1
# 2. Dùng khi bổ sung dữ liệu trả lời mới (ví dụ thêm ô của chat-gpt-6.2-astra vào data/gateway/new_v1/).
# 3. Tự động dựng lại ma trận, gộp v1, fit lại IRT, train lại đúng cấu hình ở predictor_chosen.json và đánh giá Bước 5 & 6f.

$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..\..")

$env:HF_HOME = "E:\Work_Space\_hf"
$env:HUGGINGFACE_HUB_CACHE = "E:\Work_Space\_hf\hub"
$env:HF_MODULES_CACHE = "E:\Work_Space\_hf\modules"
$env:TORCH_HOME = "E:\Work_Space\_hf\torch"
$env:PIP_CACHE_DIR = "E:\Work_Space\_pipcache"
$env:TEMP = "E:\Work_Space\_tmp"
$env:TMP = "E:\Work_Space\_tmp"
$env:MPLCONFIGDIR = "E:\Work_Space\_tmp\mpl"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONIOENCODING = "utf-8"

$PY = ".\.venv\Scripts\python.exe"

Write-Host "=== [1/7] Dựng lại ma trận new_v1 ===" -ForegroundColor Cyan
& $PY scripts/gateway/build_new_matrix.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [2/7] Gộp bộ dữ liệu thống nhất data/gateway/v1 ===" -ForegroundColor Cyan
& $PY scripts/gateway/merge_v1.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [3/7] Bước 1–2: Chuẩn bị ô fit và fit lại IRT ===" -ForegroundColor Cyan
& $PY scripts/router/v1/step1_2_irt.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [4/7] Bước 4: Tính chi phí quy đổi và độ trễ ước tính mỗi ô ===" -ForegroundColor Cyan
& $PY scripts/router/v1/step4_cost_latency.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [5/7] Bước 3 (chuẩn bị fold, IRT theo fold, đặc trưng số) ===" -ForegroundColor Cyan
& $PY scripts/router/v1/step3_prepare.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [6/7] Train lại OOF cho đúng cấu hình đã chọn ở predictor_chosen.json (và C0) ===" -ForegroundColor Cyan
& $PY scripts/router/v1/retrain_chosen_only.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [7/7] Bước 5 & 6f: Chọn lại τ preset trên OOF, xuất model cuối và đánh giá trên tập test ===" -ForegroundColor Cyan
& $PY scripts/router/v1/step5_6_eval_test.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== HOÀN TẤT TOÀN BỘ PIPELINE ===" -ForegroundColor Green
