# 校园社群大模型推荐与内容审核平台

《人工智能》课程综合项目最终提交仓库（王永凯 / 2025404030525 / 25 计科 1 班 / 指导教师：张剑）。

本仓库在课程基线代码包基础上完成：修正 B1–B13 共 13 处实现与注释不一致；补齐数据画像、超参搜索、SocialMF 诊断与冷启动、大模型审核评测与故障注入、接口性能优化等实验；按任务书完成界面与三项选做；并交付实验报告（docx + PDF）、答辩 PPT、演示视频（4:09，字幕 + 配音）、视频讲稿与可复现脚本。全部数字均由仓库内脚本与固定随机种子生成，后端全程为离线 **mock**（无 API key），报告中已如实标注。

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: py -3.11 -m venv .venv
pip install -r requirements.txt                       # 运行依赖: numpy / fastapi / uvicorn / httpx / matplotlib
```

Windows 下本项目使用 `.venv\Scripts\python.exe`（Python 3.11.9）。仓库运行只需要 `requirements.txt`；下列工具仅在重建文档/截图时使用，不影响复现实验：`python-docx`（生成报告）、`python-pptx`（生成 PPT）、`playwright`（界面截图）、`PyMuPDF`（PDF 目录页码核对）。

大模型后端默认 `mock`（纯离线规则实现），无 GPU、无网络也能跑通全部流程。接入真实模型时改环境变量即可，代码无需改动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
# 本地 Ollama / 阿里云百炼 / DeepSeek / 智谱
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx
export LLM_BACKEND=deepseek  LLM_API_KEY=sk-xxx
export LLM_BACKEND=zhipu     LLM_API_KEY=sk-xxx
```

## 2. 一键复现

```bash
bash scripts/reproduce_all.sh              # 数据 -> 基线 -> 三组测试 -> S3~S8 实验（本机实测约 59 秒）
bash scripts/reproduce_all.sh --core-only  # 只跑 gen_data + train --all + tests
bash scripts/reproduce_all.sh --with-bench # 额外重跑 S7 性能对照（自动创建/删除 108935a 临时 worktree，约 12 秒）
```

脚本会依次刷新 `data/`、`reports/`、`figures/`。重复运行数值逐项一致：`data/*.csv` 六个文件 md5 逐字节不变；`reports/*.json` 除 `sec`/`generated_at`/`elapsed_sec` 等耗时与时间字段外完全一致（S11 收尾时全量重跑核验，14 个 JSON 指标 0 处差异，三组测试 `fails = 0`）。

只启动服务：

```bash
./.venv/Scripts/python.exe app/main.py     # 打开 http://127.0.0.1:8000 ，默认演示用户 u0030
```

> 注意：`deliverables/` 中的报告 docx/PDF 经 Word 更新目录域、LibreOffice 转换并逐条校准过 PDF 目录页码，**不要**直接重跑 `scripts/build_report.py` 覆盖已交付文件；确需重建请按报告 9.6 节流程（`build_report.py` → Word 更新域 → LibreOffice 转 PDF → 核对目录页码）。

## 3. 实验、测试与产物对照

| 阶段 | 入口脚本 | 主要产物 | 耗时（本机） |
|---|---|---|---|
| 数据生成 | `scripts/gen_data.py`（seed=20260101） | `data/*.csv`（320/60/5290/971/900/5290 行） | <1 s |
| 训练基线 | `ml/train.py --all` | `reports/supervised.*` `cluster.*` `recommend.*` `llm.*` | 约 15 s |
| 测试 | `tests/test_consistency.py`（6 项）、`tests/test_llm.py`（7 项）、`tests/test_api.py`（6 项） | 均输出 `fails = 0` | 约 3 s |
| S3 数据画像 | `scripts/profile_data.py` | `reports/data_profile.*`、`logs/01_profile.log` | 0.07 s |
| S3 特征/噪声对照 | `experiments/exp_feature.py` | `reports/feature_compare.*`、`noise_compare.*`、`logs/01b_feature_noise.log` | 约 7 s |
| S4 LR 网格 | `experiments/exp_logreg.py` | `reports/grid_logreg.*`、`figures/fig_logreg_*.png` | 14.5 s |
| S4 KMeans 稳定性 | `experiments/exp_kmeans.py` | `reports/grid_kmeans.*`、`figures/fig_kmeans_silhouette.png` | 4.9 s |
| S5 SocialMF | `experiments/exp_socialmf.py` | `reports/socialmf_compare.*`、`figures/fig_socialmf_cold.png` | 11.5 s |
| S6 LLM 审核评测 | `experiments/eval_llm.py` | `reports/llm_eval.*`、`llm_fault_injection.*`、`figures/fig_llm_confusion.png` | 0.6 s |
| S7 性能对照 | `experiments/bench_api.py` | `reports/bench_api.*`、`figures/fig_latency.png` | 12 s |
| S8 选做A 多样性 | `experiments/exp_diversity.py` | `reports/diversity.*`、`figures/fig_diversity.png` | 2.1 s |
| S8 界面截图 | `scripts/capture_ui.py`（需 playwright + 服务） | `docs/screenshots/*.png`（6 张） | 约 20 s |
| S9 报告 | `scripts/build_report.py` | `deliverables/实验报告_2025404030525_王永凯.{docx,pdf}` | — |
| S10 PPT | `scripts/build_ppt.py` | `deliverables/答辩_2025404030525_王永凯.pptx`（16 页） | 约 2 s |

## 4. 核心结果速览

- 有监督（8.44% 标注噪声天花板 0.9111/0.8999）：最优 logreg/nb 测试 Acc 0.9111、Macro-F1 0.8999；LR 验证集选参稳健档 lr=0.2, l2=0.01（val F1 0.8854，test 0.9611/0.9550 为 60/20/20 切分口径）。
- 聚类：默认 k=2，silhouette 0.1339（5 个种子逐位相同）；k≥4 不稳定（seed123 为负），k=3 为稳定备选。簇结构按类目偏好二分（生活事务型 vs 学术活动型），**不是**院系或活跃度。
- 推荐（drop_noise=True，26 个冷用户）：ItemKNN P@10 0.1875 / R@10 0.6550 / 冷 0.0385；MF 0.1506 / 0.5262 / 0.0115；SocialMF（α0.6, β5, 冷保护）0.1531 / 0.5349 / 0.0115；Popularity 0.1112。SocialMF 修正了符号错误（`+=`→`-=`）并补上度数归一化；`blend_cold_start` 冷启动上限 0.0269，低于纯好友信号 0.0346 与 ItemKNN 0.0385，线上仍用 ItemKNN。
- LLM 审核（同分层 200 条，seed=42）：修后 Acc 0.905 / Macro-F1 0.8889 / 证据回溯 114-200，19 条错误全部是 groupB 标注噪声；同分层修前复刻 0.7700 / 0.7444，公平改进 +0.1350 / +0.1445。故障注入 4 场景 × 100 次：重试/降级均按预期。
- 性能（TestClient 进程内，mock）：冷请求 P50 2.007→1.555 ms（×1.291）、P95 2.558→2.034 ms（−20.5%）；直调路由函数 P50 ×5.56、P95 ×5.98；`/batch` 50 用户冷批 200 用户累计 ×5.70。P99 受调度抖动会翻转，不作收益判据。
- 选做：多样性/新颖性（ItemKNN「准而窄」，MF 最多样）；冷启动接口标记 + 前端引导条；移动端单列适配。

## 5. 交付物与文档

| 交付物 | 位置 |
|---|---|
| 实验报告 PDF（42 页） | `deliverables/实验报告_2025404030525_王永凯.pdf`（桌面同名副本） |
| 实验报告 Word（Word 中 43 页） | `deliverables/实验报告_2025404030525_王永凯.docx`（桌面同名副本） |
| 答辩 PPT（16 页，含演讲者备注） | `deliverables/答辩_2025404030525_王永凯.pptx`（桌面同名副本） |
| 演示视频（4:09，字幕 + 配音） | `deliverables/演示视频_2025404030525_王永凯.mp4`（附 `.srt`，桌面同名副本） |
| 演示视频讲稿/分镜（4:20） | `docs/演示视频讲稿.md` |
| B1–B13 不一致清单 | `docs/不一致清单.md` |
| 数据说明书 / 超参 / SocialMF / LLM / 性能 / 界面选做记录 | `docs/数据说明书.md`、`docs/实验记录_超参.md`、`docs/实验记录_SocialMF.md`、`docs/实验记录_LLM审核.md`、`docs/性能报告.md`、`docs/界面与选做说明.md` |
| 界面截图（6 张） | `docs/screenshots/` |
| 全部实验 JSON/Markdown | `reports/`（`reports/baseline_shipment/` 为随包修前基线备份） |
| 原始日志 | `logs/` |
| 图表 | `figures/` |

公开仓库：<https://github.com/996696/campus_llm_app>（分支 `main`；各阶段实验分支保留在远端）。

## 6. 目录结构

```
ml/data.py            数据加载、矩阵构建、drop_noise、切分
ml/supervised.py      逻辑回归 / KNN / 高斯朴素贝叶斯 / CART 决策树
ml/cluster.py         K-Means 与轮廓系数
ml/recommend.py       Popularity / ItemKNN / MF / SocialMF / blend_cold_start 与 P@K、R@K、冷启动指标
ml/llm_client.py      大模型统一调用层（mock / local / ollama / dashscope / deepseek / zhipu），schema 校验、重试、降级
ml/train.py           基线实验入口（--all / --supervised / --cluster / --recommend / --llm）
app/main.py           FastAPI 后端（登录 / 推荐 / 批量推荐 / 发布审核 / 审核记录 / 画像 / 统计）
app/static/index.html 前端单页（推荐流、发布、审核记录、冷启动引导、移动端适配）
scripts/gen_data.py   数据生成
scripts/reproduce_all.sh 一键复现（数据→基线→测试→实验）
scripts/profile_data.py / capture_ui.py / build_report.py / build_ppt.py  画像、截图、报告与 PPT 生成
experiments/          S3~S8 全部实验脚本
tests/                test_consistency.py / test_llm.py / test_api.py
reports/ figures/ logs/ docs/ deliverables/   产物
```

## 7. 注意

- 本项目数据全部由 `scripts/gen_data.py` 合成，未使用任何公开数据集。
- 报告中每个数字都能在 `reports/` 找到对应脚本、随机种子与输出文件；mock 后端与真实 LLM 估算均已如实标注。
- 重新运行 `ml/train.py --all` 会刷新 `reports/` 的耗时与生成时间字段（数值不变），演示后可用 `git checkout -- reports/` 恢复干净工作区。
