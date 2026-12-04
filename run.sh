#!/usr/bin/env bash
# 用法：
#   ./run.sh                 開啟 Streamlit 展示（預設 runs/v1）
#   ./run.sh demo [RUN]      同上，可指定 run 目錄
#   ./run.sh test            執行 pytest
#   ./run.sh full [RUN]      從頭跑完整實驗（預設 runs/v2），完成後開啟展示
#   ./run.sh smoke           用合成資料做流程測試（runs/smoke）
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "建立虛擬環境並安裝套件..."
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
source .venv/bin/activate

pipeline() {
  local data="$1" run="$2"; shift 2
  python -m ecg.prepare  --data "$data" --run "$run" --seed 42
  python -m ecg.train    --run "$run" --models A B C "$@"
  python -m ecg.evaluate --run "$run"
  python -m ecg.report   --run "$run"
}

cmd="${1:-demo}"
case "$cmd" in
  demo)
    streamlit run app.py -- --run "${2:-runs/v1}"
    ;;
  test)
    pytest -q
    ;;
  full)
    run="${2:-runs/v2}"
    python -m ecg.download --dest data/mitdb
    pipeline data/mitdb "$run"
    streamlit run app.py -- --run "$run"
    ;;
  smoke)
    python -m ecg.synthetic --dest data/synthetic
    pipeline data/synthetic runs/smoke --max-epochs 2
    streamlit run app.py -- --run runs/smoke
    ;;
  *)
    sed -n '2,7p' "$0"
    exit 1
    ;;
esac
