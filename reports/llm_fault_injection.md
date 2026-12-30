# 大模型审核故障注入统计 (S6)

- 生成时间: 2026-12-30 23:01:34 | 脚本 `experiments/eval_llm.py`
- 每个场景 100 次试验; 样本 `sample_texts(texts, 100, seed=2026)` 构成 {'normal': 44, 'ad': 21, 'abuse': 19, 'privacy': 16}
- 方法: 对每个样本新建 LLMClient, 包装 chat(): 按场景在第 1 次调用返回非 JSON/非法 label/围栏块, 其余调用转发原 mock; 记录 moderate() 的 attempts/fallback/label/model/parse_failures

| 场景 | 试验 | 重试成功 (attempts=2, 无降级) | 重试成功率 | 最终降级 (rule-fallback) | 降级率 | 标签与干净运行一致 | 一致率 | schema 完整 | attempts 分布 | chat 调用总次数 | parse_failures 总数 | 耗时(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first_round_non_json | 100 | 100 | 1.0000 | 0 | 0.0000 | 100 | 1.0000 | 100/100 | {'2': 100} | 200 | 100 | 0.003 |
| first_round_invalid_label | 100 | 100 | 1.0000 | 0 | 0.0000 | 100 | 1.0000 | 100/100 | {'2': 100} | 200 | 100 | 0.0041 |
| always_non_json_retry_exhausted | 100 | 0 | 0.0000 | 100 | 1.0000 | 100 | 1.0000 | 100/100 | {'3': 100} | 300 | 300 | 0.0025 |
| first_round_fenced_json | 100 | 0 | 0.0000 | 0 | 0.0000 | 100 | 1.0000 | 100/100 | {'1': 100} | 100 | 0 | 0.0036 |

口径定义:
- `retry_success`: attempts==2 且 fallback==False (首轮失败后第 2 次重试即拿到合法 schema)
- `final_degraded`: attempts==3 且 fallback==True 且 model=='rule-fallback' (重试耗尽后规则降级)
- `label_consistent_with_clean_run`: 最终 label 与无注入干净运行完全一致
- `fenced_json_expected`: 首轮返回 ```json 围栏块, parse_json_obj 去围栏直接成功, attempts==1

观察:
- 首轮返回非 JSON: 100/100 在第 2 次尝试即成功拿到合法 schema, 无一条降级; parse_failures 累计 100 (= 每条第 1 次失败计数)。
- 首轮返回合法 JSON 但 label 非法: 100/100 重试成功, 非法 label 被 `VALID_LABELS` 校验拦截。
- 持续非 JSON (重试耗尽): 100/100 降级为规则替身 (`model='rule-fallback'`, attempts=3), schema 仍完整 100/100, 标签与干净运行一致 100/100; 不会静默当 normal 放行。
- 首轮返回 json 代码围栏块: parse_json_obj 去围栏直接解析, 首轮直接成功 100/100, 重试成功 0, attempts 分布 {'1': 100}。
- 四场景合计耗时 0.1 s (mock 后端)。
