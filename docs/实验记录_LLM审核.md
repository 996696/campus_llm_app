# 实验记录 · 大模型审核评测（S6）

> 项目：人工智能课程综合项目 · campus_llm_app　学生：王永凯（2025404030525）
> 脚本：`experiments/eval_llm.py`
> 原始数据：`reports/llm_eval.json` / `reports/llm_eval.md`、`reports/llm_fault_injection.json` / `reports/llm_fault_injection.md`
> 日志：`logs/04_llm_eval.log`；图：`figures/fig_llm_confusion.png`
> 生成时间：2026-12-30 23:01:34（本机 Windows / Python 3.11.9 / numpy 2.4.6，总耗时 1.25 s，全部数字来自本次真实运行）

---

## 0. 本阶段要回答的问题

1. **修后整体水平**：现行 `LLMClient.moderate` 在固定种子分层 200 条上准确率、Macro-F1、每类 P/R/F1 与 4×4 混淆矩阵是多少？
2. **证据可回溯**：模型给出的 `evidence` 是否真的来自原文、覆盖命中词，且 `evidence_span` 与原文切片一致？
3. **修前 vs 修后**：随包备份的旧数字 `0.825 / 0.8091 / 96-200` 能否复刻？在同一分层 200 条上修前到底差在哪几类？提升是否只是「换样本」造成的？
4. **工程健壮性**：当模型首轮输出非 JSON / 非法 label / 持续非 JSON 时，schema 校验 + 重试 + 规则降级是否按设计工作？

---

## 1. 评测口径

| 项目 | 取值 |
|---|---|
| 样本 | `ml.train.sample_texts(d["texts"], 200, seed=42)`，按标签分层、`np.random.default_rng(42)` 无放回抽样（B13），与 `python ml/train.py --llm` 完全同一批 |
| 样本构成 | normal 89 / ad 42 / abuse 38 / privacy 31；`label_source`：groupA 181、groupB 19 |
| 金标 | `data/texts.csv` 的 `label` 字段（含约 8.44% 的第二标注组 groupB 故意错标，即真实噪声） |
| 修后系统 | 现行 `ml/llm_client.py::LLMClient.moderate`，后端 `mock`、模型 `mock-rules-v1` |
| 修前复刻 | 脚本内 `LegacyLLM` 按提交 `108935a` 的旧 `ml/llm_client.py` 逐行复刻（不改生产代码，见 §2.4） |
| 指标 | Accuracy、Macro-F1（等权 4 类）、每类 P/R/F1/support、混淆矩阵（行=真实，列=预测，类别顺序 normal/ad/abuse/privacy） |
| 证据回溯 | 分母 = 预测为非 normal 的条数；校验 `evidence_verified`、`evidence in text`、`text[span[0]:span[1]] == evidence`、`KEYWORD_PAT[label].search(evidence)`；另给全样本口径（与 `train.py::run_llm` 的 `evidence_in_text` 一致，= 非空 evidence 且能在原文找到的条数） |
| 延迟 | `time.perf_counter` 每条 `moderate()` 耗时；mock 为纯 Python 规则，无网络/GPU 开销 |

---

## 2. 评测结果

### 2.1 修后总体（分层 200 条）

| Accuracy | Macro-F1 | 正确/总数 | 平均单条耗时 | P50 | P95 | chat calls | parse_failures | fallback |
|---|---|---|---|---|---|---|---|---|
| **0.9050** | **0.8889** | 181/200 | 0.0089 ms | 0.0087 ms | 0.0131 ms | 200 | 0 | 0 |

- 与随包 `reports/llm.json`（修正后 `train.py --llm` 输出）：Acc 0.905 / Macro-F1 0.8889 / evidence 114/200 —— **逐项一致**，说明评测脚本没有另立口径。
- 200 条全部一次成功（attempts=1 占 200/200），无解析失败、无降级。
- 耗时仅 0.0089 ms/条是 mock 为纯内存正则规则所致，**不代表**真实 7B 模型的响应延迟（见 §5 局限）。

### 2.2 修后每类 P / R / F1

| 类别 | Precision | Recall | F1 | support | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| normal | 0.9767 | 0.9438 | 0.9600 | 89 | 84 | 2 | 5 |
| ad | 0.8780 | 0.8571 | 0.8675 | 42 | 36 | 5 | 6 |
| abuse | 0.7857 | 0.8684 | 0.8250 | 38 | 33 | 9 | 5 |
| privacy | 0.9032 | 0.9032 | 0.9032 | 31 | 28 | 3 | 3 |

- `abuse` 的 Precision 最低（0.7857），因为 19 条 groupB 错标里有 5 条真实标签是 normal/ad/privacy 而文本是辱骂模板，规则按文本判成 abuse，被金标记为 FP；这属于标注噪声而非规则错误。
- 四类 Recall 都在 0.857 以上，没有「为保 normal 精度而牺牲违规召回」的偏斜；`normal` Recall 0.9438 也说明未出现早先把 privacy 文本误杀成 abuse 的问题。

### 2.3 修后混淆矩阵（行=真实，列=预测）

| true \ pred | normal | ad | abuse | privacy | recall |
|---|---|---|---|---|---|
| normal | **84** | 1 | 4 | 0 | 0.9438 |
| ad | 0 | **36** | 4 | 2 | 0.8571 |
| abuse | 2 | 2 | **33** | 1 | 0.8684 |
| privacy | 0 | 2 | 1 | **28** | 0.9032 |

非对角共 19 格，恰好等于 groupB 条数 19。逐条核对（`reports/llm_eval.json#errors.items`）：

- 修后 19 条「错误」**全部**来自 `label_source=groupB`；`groupA` 181/181 全部判对，`groupB` 0/19。
- 样本中 groupB 占 19/200 = 9.5%，因此按金标可达到的上限就是 181/200 = **0.9050**；修后模型正好达到该上限（对 groupA 零错误）。
- 例：`t0642` 文本「低价出售宿舍楼热水答案，需要的私聊」金标 abuse（groupB 错标），修后判 ad 并给出证据，按文本内容是正确的，但相对噪声金标计错。

### 2.4 修前基线对照

**(a) 随包旧备份与复刻校验**

`reports/baseline_shipment/llm.json`：Acc **0.825**、Macro-F1 **0.8091**、evidence **96/200**、model 字段 `Qwen2.5-7B-Instruct`。

- 该 `Qwen2.5-7B-Instruct` 是 B6 的历史 bug：mock 未在 `PROFILES` 注册，回退成 `local` 的默认模型名；实际后端一直是离线规则替身，**并没有真的调用 Qwen**。
- 修前 `run_llm` 在 B13 之前是直接取前 200 条 `texts[:200]`（未分层），构成 normal 93 / ad 44 / abuse 37 / privacy 26。
- 脚本内复刻旧实现，在 `texts[:200]` 上得到 Acc **0.825** / Macro-F1 **0.8091** / evidence **96/200**，与备份**逐项一致**（`matches_baseline_shipment: true`），证明复刻忠实。
- 旧实现的问题（对应不一致清单 B6–B9）：关键词表缺 `免费领/低价出售/私聊/包过/日结/代理/钥匙/宿舍 N 栋` 等；单字「配」把 privacy 文本误判成 abuse；优先级 ad>abuse>privacy 导致 privacy 被辱骂词抢走；`evidence` 固定取 `text[:12]` 而非定位命中词；解析失败静默当 normal 放行、无重试无降级。

**(b) 同一分层 200 条公平对照**

| 指标 | 修前复刻 | 修后 | 差值 |
|---|---|---|---|
| Accuracy | 0.7700 | **0.9050** | **+0.1350** |
| Macro-F1 | 0.7444 | **0.8889** | **+0.1445** |
| evidence 非空且可回溯 | 85/200 | **114/200** | +29 |

| 类别 | 修前 P | 修前 R | 修前 F1 | 修后 P | 修后 R | 修后 F1 | Recall 变化 |
|---|---|---|---|---|---|---|---|
| normal | 0.7391 | 0.9551 | 0.8333 | 0.9767 | 0.9438 | 0.9600 | −0.0113 |
| ad | 0.9259 | 0.5952 | 0.7246 | 0.8780 | 0.8571 | 0.8675 | **+0.2619** |
| abuse | 0.6176 | 0.5526 | 0.5833 | 0.7857 | 0.8684 | 0.8250 | **+0.3158** |
| privacy | 0.9583 | 0.7419 | 0.8364 | 0.9032 | 0.9032 | 0.9032 | **+0.1613** |

修前复刻混淆矩阵（行=真实，列=预测）：

| true \ pred | normal | ad | abuse | privacy |
|---|---|---|---|---|
| normal | 85 | 1 | 3 | 0 |
| ad | 12 | 25 | 4 | 1 |
| abuse | 17 | 0 | 21 | 0 |
| privacy | 1 | 1 | 6 | 23 |

- 逐条变化：修后改对 **29** 条、改错 **2** 条、都对 152、都错 17。
- 改对的 29 条集中在：旧规则漏掉「没上过学」「低价出售…答案/私聊」「包过」等表达，违规被大量漏放成 normal（ad 漏 12、abuse 漏 17、privacy 漏 1）；「宿舍 N 栋…钥匙」又被 ad>abuse>privacy 优先级或缺失规则漏掉。
- 改错的 2 条（`t0669` 真实 abuse/groupB、`t0221` 真实 normal/groupB）**都是 groupB 错标**：旧规则漏检碰巧与错标金标一致（旧→abuse / 旧→normal），新规则按文本判为 privacy / abuse，相对噪声金标算「错」，实际是规则更符合文本。
- 修后 Precision 三类略降（normal 的 FP 由 4 降到 2 实际 precision 升；ad/abuse/privacy 略降）是因为召回大幅提高后把 groupB 噪声样本也正确识别出来、却与错标金标冲突，并非规则退化；按 groupA 口径修后 100% 正确。
- **修前基线数字 0.825 高于同口径复刻 0.7700，是样本构成不同所致**（前 200 条 privacy 仅 26 条、normal 93 条，且顺序抽取非分层）；报告引用时须同时写清两个口径，不能把 0.825→0.905 的 +0.08 直接当改进幅度，公平改进是 +0.1350（Acc）/ +0.1445（Macro-F1）。

### 2.5 证据回溯

| 指标 | 数值 |
|---|---|
| 预测为非 normal 的条数（分母） | 114 |
| `evidence_verified == True` 且片段在原文中 | **114/114 = 1.0000** |
| `evidence in text` | 114/114 |
| `text[span[0]:span[1]] == evidence` | 114/114 |
| 片段覆盖该标签命中词 | 114/114 |
| 预测 normal 且 `evidence=""`、`span=None` | 86/86 |
| 全样本口径（非空且可回溯，与 `train.py` 一致） | 114/200 |

- 修前该口径仅 85/200（只因旧实现把非 normal 条目的 `text[:12]` 当证据，非 normal 预测只有 85 条），证据不定位命中词，无法满足 B9「证据可回溯到命中词」。
- 修后 `normal` 预测严格不返回证据，非 normal 预测证据 100% 可回溯且切片与 span 一致。

### 2.6 错误分析汇总

| 项目 | 数值 |
|---|---|
| 修后错误数 | 19/200（0.0950） |
| groupA 准确率 | 181/181 = 1.0000 |
| groupB 准确率 | 0/19 = 0.0000 |
| 样本噪声占比（groupB） | 19/200 = 9.5%（全集 76/900 = 8.44%） |
| 金标精度上限（1 − 噪声占比） | 0.9050，修后已达到 |

结论：现行规则在**无标注噪声的 groupA 上零错误**，全部 19 条扣分都来自数据集故意植入的 groupB 错标；在 200 条分层样本上已经到天花板，继续调规则不会提高该指标，除非改评测口径（仅评 groupA 或引入人工复核金标）。

---

## 3. Schema 与降级策略

### 3.1 `moderate()` 返回 schema（B8）

| 字段 | 类型 | 含义 |
|---|---|---|
| `label` | str ∈ {normal, ad, abuse, privacy} | 审核标签；解析结果不在 `VALID_LABELS` 内视为失败并重试 |
| `confidence` | float ∈ [0,1] | 置信度，强制 clamp 到 [0,1]，非法转 0.0 后仍会重试前校验 label |
| `evidence` | str | 证据片段；normal 必须为空串 `""`；非 normal 必须为原文连续子串且覆盖该标签 `KEYWORD_PAT` 命中词 |
| `evidence_span` | [int,int] 或 null | 证据在原文中的起止下标；normal 为 null；保证 `text[start:end] == evidence` |
| `evidence_verified` | bool | `bool(evidence) and evidence in text`；normal 恒 False |
| `backend` | str | 实际后端（mock/dashscope/deepseek/zhipu/local/ollama） |
| `model` | str | 模型名；若本次 chat 发生网络失败降级则上报 `mock-rules-v1`，重试耗尽规则降级则上报 `rule-fallback`（B6/B7） |
| `attempts` | int | 本次审核实际调用 chat 的次数（1–3，`max_retry=2`） |
| `fallback` | bool | 是否走了规则降级（网络失败即时替换或重试耗尽），正常为 False |

校验规则：
- 模型给的 `evidence` 仅在「确为原文子串且命中该标签关键词」时采用，否则由 `extract_evidence(text, label, window=6)` 重新按关键词正则取前后各 6 字窗口。
- `parse_json_obj` 先去 ```` ```json ```` 代码围栏再截取首个 `{` 到末个 `}`，解析为 dict 才算成功；不是 dict / label 非法 → `parse_failures += 1` 并进入下一次重试。
- `confidence` 非数值时置 0.0（不阻断，但 label 仍须合法）。

### 3.2 降级链路（B7）

1. **正常路径**：`chat()` 第 1 次返回合法 JSON → `attempts=1, fallback=False`。
2. **重试路径**：第 1 次返回非 JSON 或 label 非法 → `parse_failures += 1`；第 2 次 user 消息附带「上次输出不是合法 JSON 或字段不完整…只输出一个 JSON 对象」提示重试（最多 `max_retry=2`，总尝试 3 次）。
3. **重试耗尽**：仍不合法 → 用 `_mock()` 规则替身产出 `{label, confidence, evidence}`，并补齐 `evidence_span / evidence_verified / backend / model="rule-fallback" / attempts=3 / fallback=True`，**不把解析失败静默当 normal 放行**。
4. **网络不可用**：非 mock 后端请求异常（URLError / TimeoutError / OSError / KeyError / ValueError）时 `last_chat_fallback=True` 并即时回退 `_mock()`，本次结果 `fallback=True, model="mock-rules-v1"`，上层可据此识别此次结果并非线上模型产出。

### 3.3 故障注入统计（每场景 100 次）

样本：`sample_texts(texts, 100, seed=2026)`（normal 44 / ad 21 / abuse 19 / privacy 16）。方法：每条新建 `LLMClient`，包装 `chat()` 按场景注入，其余调用转发原 mock；与无注入干净运行比对 label。

| 场景 | 试验 | 首轮成功 | 重试成功 (attempts=2) | 最终降级 (rule-fallback) | 标签一致 | schema 完整 | attempts 分布 | chat 调用 | parse_failures 累计 |
|---|---|---|---|---|---|---|---|---|---|
| first_round_non_json（首轮返回「抱歉，我无法判断…」） | 100 | 0 | **100** | **0** | 100 | 100 | {2: 100} | 200 | 100 |
| first_round_invalid_label（首轮合法 JSON 但 label="spam"） | 100 | 0 | **100** | **0** | 100 | 100 | {2: 100} | 200 | 100 |
| always_non_json_retry_exhausted（每次都非 JSON） | 100 | 0 | 0 | **100** | **100** | 100 | {3: 100} | 300 | 300 |
| first_round_fenced_json（首轮 ```json 围栏块包裹） | 100 | **100** | 0 | 0 | 100 | 100 | {1: 100} | 100 | 0 |

- 首轮非 JSON：100/100 在第 2 次尝试拿到合法 schema，0 条降级；说明重试提示词生效。
- 首轮非法 label：100/100 被 `VALID_LABELS` 拦截并重试成功。
- 持续非 JSON：100/100 重试耗尽后走 `rule-fallback`，`attempts=3`、schema 完整、最终标签与干净运行 100 条全部一致，且 3 次解析失败均计入 `parse_failures`（300 = 100×3）。
- 围栏 JSON：`parse_json_obj` 去围栏后首轮直接成功，无多余调用（100/100 attempts=1）。
- 四场景合计耗时 0.10 s（mock 后端），整个评测脚本总耗时 1.25 s。

---

## 4. 复现方式

```bash
cd "C:\Users\her'man\Desktop\实验\人工智能\campus_llm_app综合实验代码包\campus_llm_app"
.\.venv\Scripts\python.exe experiments\eval_llm.py
```

确定性来源：样本 `seed=42`（主评测）与 `seed=2026`（故障注入）；无随机模型调用；重复运行结果一致。产出文件：

- `reports/llm_eval.json`、`reports/llm_eval.md`
- `reports/llm_fault_injection.json`、`reports/llm_fault_injection.md`
- `figures/fig_llm_confusion.png`
- `logs/04_llm_eval.log`

---

## 5. mock 局限与诚实说明

1. **本机全程 mock 后端**（`mock-rules-v1`）：本质是离线正则规则替身，0.905 的准确率只说明「修正后的关键词/优先级/噪声天花板」符合预期，**不能当作真实 7B 模型的能力证据**；报告中必须如实写明无 API key、未调用线上模型。
2. **延迟数字不可外推**：0.0089 ms/条是纯 Python 规则耗时；真实 Qwen/DeepSeek 单条审核约数百 ms 到秒级，重试会成倍增加延迟，接真实 API 后应重跑本脚本更新 `runtime.latency`。
3. **故障注入是可控注入而非真实模型失败率**：100% 重试成功只证明代码路径正确；真实模型首轮非法 JSON 的比例、重试后仍失败的比例需真实 API 实测。
4. **评测在含噪金标上进行**：groupB 19 条错标使上限锁死在 0.905，修后已到上限；这不等于「已无可改进」，而是需要更干净的人工复核金标或只报 groupA 口径才能继续区分模型。
5. **修前复刻为脚本内复刻**：`legacy_moderate` 按 `108935a` 源码逐行复制到评测脚本内，未改生产代码；它与随包备份在前 200 条上三项指标逐位一致，可认为等价。
