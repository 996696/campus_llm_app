#!/usr/bin/env bash
# 一键复现全部实验与测试（S11 收尾脚本）
#
# 用法:
#   bash scripts/reproduce_all.sh              # 数据 -> 基线 -> 三组测试 -> S3~S8 实验脚本
#   bash scripts/reproduce_all.sh --core-only  # 只跑 数据 -> 基线 -> 三组测试（约 1 分钟）
#   bash scripts/reproduce_all.sh --with-bench # 额外重跑 S7 性能对照（需临时 git worktree 取 108935a）
#
# 产物:
#   data/*.csv                    六张表（seed=20260101，逐字节可复现，md5 记在 reports/data_profile.json）
#   reports/*.json / *.md         全部实验指标（训练基线 + S3~S8 实验）
#   figures/*.png                 全部实验图
#   deliverables/                 S9 报告 docx/PDF 与 S10 答辩 PPT（由 scripts/build_report.py / build_ppt.py 生成，
#                                 本脚本不重建：报告 docx 目录域与 PDF 分页经 Word/LibreOffice 校准过，勿覆盖）
#
# 说明:
#   - 所有随机种子都写死在各自脚本里，重复运行数值逐项一致；reports 里只有耗时/生成时间字段会变。
#   - bench_api.py（S7）需要旧版 108935a 的独立 worktree（默认路径见该脚本 DEFAULT_OLD_ROOT），
#     因此默认不跑，用 --with-bench 时由本脚本自动 git worktree add / remove。
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY="${PYTHON:-python}"

MODE="all"
for arg in "$@"; do
  case "$arg" in
    --core-only) MODE="core" ;;
    --with-bench) MODE="all+bench" ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "未知参数: $arg (支持 --core-only / --with-bench / --help)" >&2; exit 2 ;;
  esac
done

step() { echo; echo "==> $*"; }
t0=$(date +%s)

step "[1/4] 生成数据集 scripts/gen_data.py (seed=20260101)"
"$PY" scripts/gen_data.py

step "[2/4] 基线实验 ml/train.py --all (supervised / cluster / recommend / llm)"
"$PY" ml/train.py --all

step "[3/4] 三组测试 tests/*.py"
for t in tests/test_consistency.py tests/test_llm.py tests/test_api.py; do
  echo "--- $t ---"
  "$PY" "$t"
done

if [ "$MODE" != "core" ]; then
  step "[4/4] 实验脚本 experiments/*.py (S3~S8)"
  "$PY" scripts/profile_data.py
  "$PY" experiments/exp_feature.py
  "$PY" experiments/exp_logreg.py
  "$PY" experiments/exp_kmeans.py
  "$PY" experiments/exp_socialmf.py
  "$PY" experiments/eval_llm.py
  "$PY" experiments/exp_diversity.py
  if [ "$MODE" = "all+bench" ]; then
    OLD_ROOT="C:/Users/her'man/WorkBuddy/2026-12-23-13-53-46/_bench_old"
    if [ ! -f "$OLD_ROOT/app/main.py" ]; then
      git worktree add --detach "$OLD_ROOT" 108935a
    fi
    "$PY" experiments/bench_api.py --old-root "$OLD_ROOT"
    git worktree remove --force "$OLD_ROOT"
  fi
fi

t1=$(date +%s)
echo
echo "==> 全部完成，用时 $((t1 - t0)) 秒。reports/ 与 figures/ 已刷新；如需恢复仓库干净：git checkout -- reports figures"
