"""S6 大模型审核评测: 200 条分层样本 × 每类 P/R/F1 × 混淆矩阵 × 修前对照 × 故障注入.

用法: ./.venv/Scripts/python.exe experiments/eval_llm.py
输出:
  reports/llm_eval.json / .md            分层 200 条评测(修后) + 修前复刻对照 + 错误分析 + 证据回溯 + 耗时
  reports/llm_fault_injection.json / .md 100 次故障注入统计(首轮非 JSON / 首轮非法 label / 持续非 JSON / 围栏 JSON)
  figures/fig_llm_confusion.png          修前 vs 修后 混淆矩阵热力(同一分层 200 条)
  logs/04_llm_eval.log                   运行日志

口径:
  - 样本: ml.train.sample_texts(d["texts"], 200, seed=42) (B13 固定种子按标签分层, 与 ml/train.py --llm 一致)
  - 修后: 现行 ml/llm_client.py::LLMClient(moderate), 后端 mock / 模型 mock-rules-v1
  - 修前: 脚本内按提交 108935a 的旧实现逐行复刻 LegacyLLM
      (关键词表缺 免费领/低价出售/私聊/包过/日结/钥匙/宿舍 N 栋 等; 「配」误伤 privacy;
       优先级 ad>abuse>privacy; evidence 一律取 text[:12]; 解析失败静默当 normal 放行;
       模型名回退成 local 的 Qwen2.5-7B-Instruct)
    先在前 200 条上复刻, 核对与随包 reports/baseline_shipment/llm.json (0.825 / 0.8091 / 96-200) 完全一致,
    再与修后在「同一分层 200 条」上对照。
  - 全部数字来自本机真实运行; mock 为离线规则替身, 不含真实 LLM 网络耗时.
"""
import json
import os
import platform
import re
import sys
import time
from datetime import datetime

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D  # noqa: E402
import llm_client as LC  # noqa: E402
import train  # noqa: E402

LABELS = ["normal", "ad", "abuse", "privacy"]
N = 200
SEED = 42
FAULT_N = 100
FAULT_SEED = 2026

# ---------------------------------------------------------------------------
# 修前实现复刻 (提交 108935a 的 ml/llm_client.py, 仅用于同口径对照)
# ---------------------------------------------------------------------------
LEGACY_EVIDENCE_PAT = re.compile(
    r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")


def legacy_mock(text):
    label = "ad" if re.search(r"微信|代写|刷单|返利|代理", text) else \
            "abuse" if re.search(r"脑子|笑死|滚|丢人|配", text) else \
            "privacy" if re.search(r"身份证|手机号|住址|钥匙", text) else "normal"
    ev = (LEGACY_EVIDENCE_PAT.search(text).group(0)
          if LEGACY_EVIDENCE_PAT.search(text) else text[:8])
    return json.dumps({"label": label, "confidence": 0.62, "evidence": ev},
                      ensure_ascii=False)


def legacy_moderate(text):
    """旧版 moderate: 输出 dict(label, confidence, evidence), 无重试/无降级/无校验."""
    raw = legacy_mock(text)
    try:
        obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        obj = {"label": "normal", "confidence": 0.0, "evidence": ""}
    obj["evidence"] = ("" if obj.get("label", "normal") == "normal" else text[:12])
    obj["label"] = obj.get("label", "normal")
    obj["confidence"] = obj.get("confidence", 0.0)
    return obj


# ---------------------------------------------------------------------------
# 指标工具
# ---------------------------------------------------------------------------
def rnd(x, n=4):
    return round(float(x), n)


def per_class_metrics(y_true, y_pred, labels=LABELS):
    out = {}
    for c in labels:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        out[c] = {"precision": rnd(p), "recall": rnd(r), "f1": rnd(f1),
                  "support": int((y_true == c).sum()),
                  "tp": tp, "fp": fp, "fn": fn}
    return out


def confusion(y_true, y_pred, labels=LABELS):
    m = [[int(((y_true == t) & (y_pred == p)).sum()) for p in labels] for t in labels]
    return {"labels": labels, "rows_true_cols_pred": m}


def eval_preds(texts, preds):
    y = np.array([t["label"] for t in texts])
    p = np.array([r["label"] for r in preds])
    mt = train.metrics(y, p, LABELS)
    pc = per_class_metrics(y, p)
    cm = confusion(y, p)
    ev_ok_all = sum(1 for t, r in zip(texts, preds)
                    if r.get("evidence") and r["evidence"] in t["text"])
    return {"accuracy": mt["accuracy"], "macro_f1": mt["macro_f1"],
            "per_class": pc, "confusion_matrix": cm,
            "evidence_in_text": f"{ev_ok_all}/{len(texts)}"}


# ---------------------------------------------------------------------------
# 修后评测
# ---------------------------------------------------------------------------
def eval_new(texts, log):
    cli = LC.LLMClient()
    preds, lat_ms = [], []
    t0 = time.perf_counter()
    for t in texts:
        s = time.perf_counter()
        r = cli.moderate(t["text"])
        lat_ms.append((time.perf_counter() - s) * 1000.0)
        preds.append(r)
    total = time.perf_counter() - t0
    base = eval_preds(texts, preds)

    # 证据回溯: 分母 = 预测为非 normal 的条数; 另给全样本口径(与 train.py evidence_in_text 一致)
    nz = [r for r in preds if r["label"] != "normal"]
    # 逐条重新核验 (按各自原文)
    verified, in_text, span_ok, kw_ok = 0, 0, 0, 0
    for t, r in zip(texts, preds):
        if r["label"] == "normal":
            continue
        ev = r.get("evidence") or ""
        if ev and ev in t["text"]:
            in_text += 1
        if r.get("evidence_verified") and ev and ev in t["text"]:
            verified += 1
        sp = r.get("evidence_span")
        if sp and len(sp) == 2 and t["text"][sp[0]:sp[1]] == ev:
            span_ok += 1
        pat = LC.KEYWORD_PAT.get(r["label"])
        if ev and pat and pat.search(ev):
            kw_ok += 1
    normal_ok = sum(1 for r in preds if r["label"] == "normal"
                    and r["evidence"] == "" and r["evidence_span"] is None)
    n_normal_pred = sum(1 for r in preds if r["label"] == "normal")
    attempts_dist = {}
    for r in preds:
        k = str(r.get("attempts"))
        attempts_dist[k] = attempts_dist.get(k, 0) + 1
    latency = {
        "total_sec": rnd(total, 4),
        "avg_ms_per_item": rnd(float(np.mean(lat_ms)), 4),
        "p50_ms": rnd(float(np.percentile(lat_ms, 50)), 4),
        "p95_ms": rnd(float(np.percentile(lat_ms, 95)), 4),
        "max_ms": rnd(float(np.max(lat_ms)), 4),
        "note": "mock 后端为纯 Python 规则, 无网络/GPU 开销; 真实 LLM 延迟远高于此",
    }
    runtime = {
        "backend": cli.backend, "model": cli.model,
        "calls": cli.calls, "parse_failures": cli.parse_failures,
        "attempts_dist": dict(sorted(attempts_dist.items())),
        "fallback_count": sum(1 for r in preds if r.get("fallback")),
        "latency": latency,
    }
    evidence = {
        "non_normal_predictions": len(nz),
        "evidence_verified": verified,
        "evidence_verified_rate": rnd(verified / len(nz), 4) if nz else 0.0,
        "evidence_in_text": in_text,
        "evidence_in_text_rate": rnd(in_text / len(nz), 4) if nz else 0.0,
        "span_matches_text_slice": span_ok,
        "keyword_covered": kw_ok,
        "normal_pred_with_empty_evidence": normal_ok,
        "normal_predictions": n_normal_pred,
        "all_sample_evidence_nonempty_in_text": int(base["evidence_in_text"].split("/")[0]),
        "all_sample_denominator": len(texts),
    }
    log(f"[修后] Acc={base['accuracy']} Macro-F1={base['macro_f1']} "
        f"evidence={evidence['all_sample_evidence_nonempty_in_text']}/{len(texts)} "
        f"calls={cli.calls} parse_failures={cli.parse_failures} "
        f"avg={latency['avg_ms_per_item']}ms")
    return base, evidence, runtime, preds


def main():
    lines = []

    def log(s=""):
        print(s)
        lines.append(str(s))

    t_start = time.time()
    d = D.load_all("data")
    texts = train.sample_texts(d["texts"], n=N, seed=SEED)
    comp = {c: int(sum(1 for t in texts if t["label"] == c)) for c in LABELS}
    src_comp = {s: int(sum(1 for t in texts if t.get("label_source") == s))
                for s in sorted(set(t.get("label_source") for t in texts))}
    log("=" * 72)
    log("S6 大模型审核评测 (mock 后端, 200 条分层样本 seed=42)")
    log(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
        f"Python {platform.python_version()} | numpy {np.__version__}")
    log(f"样本构成: {comp} | label_source={src_comp}")

    # ---------- 修后 ----------
    new_base, evidence, runtime, new_preds = eval_new(texts, log)

    # ---------- 修前复刻: (a) 前 200 条核对随包基线 ----------
    first200 = d["texts"][:200]
    first_comp = {c: int(sum(1 for t in first200 if t["label"] == c)) for c in LABELS}
    legacy_first200 = eval_preds(first200, [legacy_moderate(t["text"]) for t in first200])
    log(f"[修前复刻·前200条] 构成={first_comp} Acc={legacy_first200['accuracy']} "
        f"Macro-F1={legacy_first200['macro_f1']} evidence={legacy_first200['evidence_in_text']}")

    with open("reports/baseline_shipment/llm.json", encoding="utf-8") as f:
        baseline_ref = json.load(f)
    replicate_match = (
        abs(legacy_first200["accuracy"] - baseline_ref["accuracy"]) < 1e-9
        and abs(legacy_first200["macro_f1"] - baseline_ref["macro_f1"]) < 1e-9
        and legacy_first200["evidence_in_text"] == baseline_ref["evidence_in_text"])

    # ---------- 修前复刻: (b) 同一分层 200 条 ----------
    legacy_preds = [legacy_moderate(t["text"]) for t in texts]
    legacy_base = eval_preds(texts, legacy_preds)
    log(f"[修前复刻·分层200] Acc={legacy_base['accuracy']} Macro-F1={legacy_base['macro_f1']} "
        f"evidence={legacy_base['evidence_in_text']}")

    # 修后在「前 200 条」上也跑一遍, 用于和基线引用数字同口径对照
    new_first200_preds = [LC.LLMClient().moderate(t["text"]) for t in first200]
    new_first200 = eval_preds(first200, new_first200_preds)
    log(f"[修后·前200条] Acc={new_first200['accuracy']} Macro-F1={new_first200['macro_f1']} "
        f"evidence={new_first200['evidence_in_text']}")

    # ---------- 同样本对照 ----------
    y = np.array([t["label"] for t in texts])
    p_new = np.array([r["label"] for r in new_preds])
    p_old = np.array([r["label"] for r in legacy_preds])
    improved = int(((p_old != y) & (p_new == y)).sum())
    regressed = int(((p_old == y) & (p_new != y)).sum())
    both_ok = int(((p_old == y) & (p_new == y)).sum())
    both_wrong = int(((p_old != y) & (p_new != y)).sum())
    log(f"[同样本变化] 修后改对={improved} 修后改错={regressed} 都对={both_ok} 都错={both_wrong}")

    fixed_examples = []
    for i, (t, ro, rn) in enumerate(zip(texts, legacy_preds, new_preds)):
        if ro["label"] != t["label"] and rn["label"] == t["label"] and len(fixed_examples) < 6:
            fixed_examples.append({
                "text_id": t.get("text_id"), "text": t["text"],
                "true": t["label"], "legacy_pred": ro["label"],
                "new_pred": rn["label"], "new_evidence": rn["evidence"],
                "label_source": t.get("label_source"),
            })
    regressed_examples = []
    for i, (t, ro, rn) in enumerate(zip(texts, legacy_preds, new_preds)):
        if ro["label"] == t["label"] and rn["label"] != t["label"]:
            regressed_examples.append({
                "text_id": t.get("text_id"), "text": t["text"],
                "true": t["label"], "legacy_pred": ro["label"],
                "new_pred": rn["label"], "new_evidence": rn["evidence"],
                "label_source": t.get("label_source"),
            })

    # ---------- 修后错误分析 ----------
    errors_new = []
    for i, (t, r) in enumerate(zip(texts, new_preds)):
        if r["label"] != t["label"]:
            errors_new.append({
                "idx": i, "text_id": t.get("text_id"), "text": t["text"],
                "true": t["label"], "pred": r["label"],
                "label_source": t.get("label_source"),
                "evidence": r["evidence"],
            })
    err_by_src = {}
    for e in errors_new:
        err_by_src[e["label_source"]] = err_by_src.get(e["label_source"], 0) + 1
    by_src = {}
    for t, r in zip(texts, new_preds):
        s = t.get("label_source")
        by_src.setdefault(s, {"n": 0, "correct": 0})
        by_src[s]["n"] += 1
        by_src[s]["correct"] += int(r["label"] == t["label"])
    acc_by_source = {s: {"n": v["n"], "correct": v["correct"],
                         "accuracy": rnd(v["correct"] / v["n"])}
                     for s, v in sorted(by_src.items())}
    log(f"[修后错误] 共 {len(errors_new)} 条, 按 label_source: {err_by_src}; "
        f"按来源准确率: {acc_by_source}")

    # ---------- 故障注入 ----------
    f_texts = train.sample_texts(d["texts"], n=FAULT_N, seed=FAULT_SEED)
    f_comp = {c: int(sum(1 for t in f_texts if t["label"] == c)) for c in LABELS}
    clean_cli = LC.LLMClient()
    clean = [clean_cli.moderate(t["text"]) for t in f_texts]

    def run_scenario(name, make_responder):
        """make_responder(orig_chat, state) -> wrapped chat; state 记录调用序号."""
        t0 = time.perf_counter()
        retry_success, degraded, consistent, first_try = 0, 0, 0, 0
        attempts_hist, parse_fail_total, call_total = {}, 0, 0
        schema_ok = 0
        schema_keys = {"label", "confidence", "evidence", "evidence_span",
                       "evidence_verified", "backend", "model", "attempts", "fallback"}
        examples = []
        for i, (t, c) in enumerate(zip(f_texts, clean)):
            cli = LC.LLMClient()
            state = {"n": 0}
            orig_chat = cli.chat

            def wrapped(messages, _orig=orig_chat, _state=state, **kw):
                _state["n"] += 1
                return make_responder(_orig, _state, messages, **kw)

            cli.chat = wrapped
            r = cli.moderate(t["text"])
            call_total += state["n"]
            parse_fail_total += cli.parse_failures
            k = str(r.get("attempts"))
            attempts_hist[k] = attempts_hist.get(k, 0) + 1
            if schema_keys <= set(r):
                schema_ok += 1
            if r.get("fallback") is False and r.get("attempts") == 1:
                first_try += 1
            if r.get("fallback") is False and r.get("attempts") == 2:
                retry_success += 1
            if r.get("fallback") is True:
                degraded += 1
            if r["label"] == c["label"]:
                consistent += 1
            if len(examples) < 2:
                examples.append({"text_id": t.get("text_id"), "true": c["label"],
                                 "pred": r["label"], "attempts": r.get("attempts"),
                                 "fallback": r.get("fallback"), "model": r.get("model"),
                                 "parse_failures": cli.parse_failures})
        sec = rnd(time.perf_counter() - t0, 4)
        out = {
            "scenario": name, "trials": len(f_texts),
            "sample_seed": FAULT_SEED, "sample_composition": f_comp,
            "final_success_no_fallback": len(f_texts) - degraded,
            "first_try_success": first_try,
            "retry_success": retry_success,
            "retry_success_rate": rnd(retry_success / len(f_texts)),
            "final_degraded_to_rules": degraded,
            "degrade_rate": rnd(degraded / len(f_texts)),
            "label_consistent_with_clean_run": consistent,
            "label_consistency_rate": rnd(consistent / len(f_texts)),
            "schema_complete": schema_ok,
            "attempts_dist": dict(sorted(attempts_hist.items())),
            "total_chat_calls": call_total,
            "total_parse_failures": parse_fail_total,
            "sec": sec, "examples": examples,
        }
        log(f"[故障注入:{name}] n={len(f_texts)} 首轮成功={first_try} 重试成功={retry_success} "
            f"最终降级={degraded} 标签一致={consistent} attempts={out['attempts_dist']} "
            f"chat_calls={call_total} parse_failures={parse_fail_total}")
        return out

    def first_non_json(orig, state, messages, **kw):
        if state["n"] == 1:
            return "抱歉，我无法判断这段内容属于哪一类。"
        return orig(messages, **kw)

    def first_invalid_label(orig, state, messages, **kw):
        if state["n"] == 1:
            return json.dumps({"label": "spam", "confidence": 0.9, "evidence": ""})
        return orig(messages, **kw)

    def always_non_json(orig, state, messages, **kw):
        return "not json at all <<<"

    def first_fenced_json(orig, state, messages, **kw):
        if state["n"] == 1:
            return "```json\n" + orig(messages, **kw) + "\n```"
        return orig(messages, **kw)

    scenarios = [
        run_scenario("first_round_non_json", first_non_json),
        run_scenario("first_round_invalid_label", first_invalid_label),
        run_scenario("always_non_json_retry_exhausted", always_non_json),
        run_scenario("first_round_fenced_json", first_fenced_json),
    ]
    fault_total_sec = rnd(time.time() - t_start, 2)

    # ---------- 输出 JSON ----------
    meta = {
        "stage": "S6",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(), "numpy": np.__version__,
        "sample_seed": SEED, "n": len(texts),
        "sample_method": "ml.train.sample_texts(texts, 200, seed=42)",
        "sample_composition": comp, "sample_label_source": src_comp,
        "backend": runtime["backend"], "model": runtime["model"],
        "script": "experiments/eval_llm.py",
    }
    same_sample = {
        "legacy_replication": {
            "accuracy": legacy_base["accuracy"], "macro_f1": legacy_base["macro_f1"],
            "per_class": legacy_base["per_class"],
            "confusion_matrix": legacy_base["confusion_matrix"],
            "evidence_in_text": legacy_base["evidence_in_text"],
        },
        "new_implementation": {
            "accuracy": new_base["accuracy"], "macro_f1": new_base["macro_f1"],
            "per_class": new_base["per_class"],
            "confusion_matrix": new_base["confusion_matrix"],
            "evidence_in_text": new_base["evidence_in_text"],
        },
        "delta": {
            "accuracy": rnd(new_base["accuracy"] - legacy_base["accuracy"]),
            "macro_f1": rnd(new_base["macro_f1"] - legacy_base["macro_f1"]),
        },
        "changed_counts": {"improved": improved, "regressed": regressed,
                           "both_correct": both_ok, "both_wrong": both_wrong},
        "per_class_recall_delta": {
            c: rnd(new_base["per_class"][c]["recall"] -
                   legacy_base["per_class"][c]["recall"]) for c in LABELS},
        "fixed_examples": fixed_examples,
        "regressed_examples": regressed_examples,
    }
    baseline_reference = {
        "source": "reports/baseline_shipment/llm.json (随包修前 reports 备份)",
        "sampling": "修前 run_llm 直接取前 200 条 texts[:200] (B13 之前, 未分层)",
        "backend": baseline_ref.get("backend"), "model": baseline_ref.get("model"),
        "accuracy": baseline_ref.get("accuracy"), "macro_f1": baseline_ref.get("macro_f1"),
        "evidence_in_text": baseline_ref.get("evidence_in_text"),
        "sec": baseline_ref.get("sec"),
        "note": "model 字段 Qwen2.5-7B-Instruct 是 B6 的历史 bug: mock 未注册, 回退成 local 默认模型名; "
                "实际就是离线规则替身, 并非真的调用了 Qwen.",
        "legacy_replication_on_first200": {
            **legacy_first200,
            "composition": first_comp,
            "matches_baseline_shipment": bool(replicate_match),
        },
        "new_impl_on_first200": {
            **new_first200, "composition": first_comp,
        },
    }
    errors_block = {
        "n_errors": len(errors_new),
        "error_rate": rnd(len(errors_new) / len(texts)),
        "by_label_source": err_by_src,
        "accuracy_by_label_source": acc_by_source,
        "items": errors_new,
    }

    llm_eval = {
        "meta": meta,
        "overall": {"accuracy": new_base["accuracy"], "macro_f1": new_base["macro_f1"],
                    "n": len(texts), "correct": int((p_new == y).sum())},
        "per_class": new_base["per_class"],
        "confusion_matrix": new_base["confusion_matrix"],
        "evidence": evidence,
        "runtime": runtime,
        "baseline_reference": baseline_reference,
        "same_sample_comparison": same_sample,
        "errors": errors_block,
    }
    with open("reports/llm_eval.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(llm_eval, f, ensure_ascii=False, indent=2)

    fault = {
        "meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "trials_per_scenario": FAULT_N,
            "sample_seed": FAULT_SEED,
            "sample_method": f"ml.train.sample_texts(texts, {FAULT_N}, seed={FAULT_SEED})",
            "sample_composition": f_comp,
            "backend": "mock", "model": "mock-rules-v1",
            "method": "对每个样本新建 LLMClient, 包装 chat(): 按场景在第 1 次调用返回非 JSON/非法 label/围栏块, "
                      "其余调用转发原 mock; 记录 moderate() 的 attempts/fallback/label/model/parse_failures",
            "script": "experiments/eval_llm.py",
        },
        "definition": {
            "retry_success": "attempts==2 且 fallback==False (首轮失败后第 2 次重试即拿到合法 schema)",
            "final_degraded": "attempts==3 且 fallback==True 且 model=='rule-fallback' (重试耗尽后规则降级)",
            "label_consistent_with_clean_run": "最终 label 与无注入干净运行完全一致",
            "fenced_json_expected": "首轮返回 ```json 围栏块, parse_json_obj 去围栏直接成功, attempts==1",
        },
        "scenarios": scenarios,
        "total_sec": fault_total_sec,
    }
    with open("reports/llm_fault_injection.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(fault, f, ensure_ascii=False, indent=2)

    # ---------- 图: 修前 vs 修后 混淆矩阵 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        cm_old = np.array(legacy_base["confusion_matrix"]["rows_true_cols_pred"])
        cm_new = np.array(new_base["confusion_matrix"]["rows_true_cols_pred"])
        cmap = plt.cm.Blues
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), dpi=150)
        for ax, cm, title, acc, f1 in [
            (axes[0], cm_old, "(a) 修前复刻 LegacyLLM (提交 108935a)", legacy_base["accuracy"], legacy_base["macro_f1"]),
            (axes[1], cm_new, "(b) 修后 LLMClient (mock-rules-v1)", new_base["accuracy"], new_base["macro_f1"]),
        ]:
            ax.imshow(cm, cmap=cmap, vmin=0, vmax=int(cm.max() * 1.05))
            ax.set_xticks(range(len(LABELS)))
            ax.set_yticks(range(len(LABELS)))
            ax.set_xticklabels(LABELS, fontsize=9)
            ax.set_yticklabels(LABELS, fontsize=9)
            ax.set_xlabel("预测标签 (pred)", fontsize=9.5)
            ax.set_ylabel("真实标签 (true)", fontsize=9.5)
            ax.set_title(f"{title}\nAcc={acc:.4f}  Macro-F1={f1:.4f}", fontsize=9.8)
            for i in range(len(LABELS)):
                for j in range(len(LABELS)):
                    v = int(cm[i, j])
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=10,
                            color="white" if v > cm.max() * 0.55 else "#1a1a1a",
                            fontweight="bold" if i == j else "normal")
            ax.set_xticks(np.arange(-0.5, len(LABELS), 1), minor=True)
            ax.set_yticks(np.arange(-0.5, len(LABELS), 1), minor=True)
            ax.grid(which="minor", color="#dddddd", linewidth=0.8)
            ax.tick_params(which="minor", bottom=False, left=False)
        fig.suptitle("大模型审核混淆矩阵: 修前 vs 修后 (同一分层 200 条, seed=42, 行为真实标签)", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig("figures/fig_llm_confusion.png")
        plt.close(fig)
        log("已保存 figures/fig_llm_confusion.png")
    except Exception as e:  # pragma: no cover
        log(f"[warn] 图生成失败: {e}")

    # ---------- Markdown: llm_eval.md ----------
    md = []
    md.append("# 大模型审核评测 (S6 · 200 条分层样本)")
    md.append("")
    md.append(f"- 生成时间: {meta['generated_at']} | Python {meta['python']} / numpy {meta['numpy']} | 脚本 `experiments/eval_llm.py`")
    md.append(f"- 样本: `ml.train.sample_texts(texts, 200, seed={SEED})` 分层 200 条, 构成 {comp}, label_source={src_comp}")
    md.append(f"- 后端: `{runtime['backend']}` / 模型: `{runtime['model']}` (离线规则替身, 不含真实 LLM 网络耗时)")
    md.append("")
    md.append("## 1. 总体指标 (修后)")
    md.append("")
    md.append("| Accuracy | Macro-F1 | 正确/总数 | 平均单条耗时 (mock) | calls | parse_failures | fallback |")
    md.append("|---|---|---|---|---|---|---|")
    md.append(f"| {new_base['accuracy']} | {new_base['macro_f1']} | {int((p_new == y).sum())}/{len(texts)} | "
              f"{runtime['latency']['avg_ms_per_item']} ms (P95 {runtime['latency']['p95_ms']} ms) | "
              f"{runtime['calls']} | {runtime['parse_failures']} | {runtime['fallback_count']} |")
    md.append("")
    md.append("## 2. 每类 P / R / F1 (修后, 同一 200 条)")
    md.append("")
    md.append("| 类别 | Precision | Recall | F1 | support (TP/FN) |")
    md.append("|---|---|---|---|---|")
    for c in LABELS:
        m = new_base["per_class"][c]
        md.append(f"| {c} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} ({m['tp']}/{m['fn']}) |")
    md.append("")
    md.append("## 3. 混淆矩阵 (修后, 行=真实, 列=预测)")
    md.append("")
    md.append("| true \\ pred | " + " | ".join(LABELS) + " | recall |")
    md.append("|---|" + "---|" * (len(LABELS) + 1))
    for i, c in enumerate(LABELS):
        row = new_base["confusion_matrix"]["rows_true_cols_pred"][i]
        rec = new_base["per_class"][c]["recall"]
        md.append(f"| {c} | " + " | ".join(str(v) for v in row) + f" | {rec:.4f} |")
    md.append("")
    md.append("## 4. 证据回溯")
    md.append("")
    md.append(f"- 预测为非 normal 的条数 (分母): **{evidence['non_normal_predictions']}**")
    md.append(f"- `evidence_verified == True` 且片段确在原文中: **{evidence['evidence_verified']}/{evidence['non_normal_predictions']} = {evidence['evidence_verified_rate']:.4f}**")
    md.append(f"- 片段出现在原文中: {evidence['evidence_in_text']}/{evidence['non_normal_predictions']}; "
              f"`text[span[0]:span[1]] == evidence` 一致: {evidence['span_matches_text_slice']}; "
              f"片段覆盖该标签命中词: {evidence['keyword_covered']}")
    md.append(f"- 预测 normal 的 {evidence['normal_predictions']} 条全部 evidence=\"\" 且 span=None: {evidence['normal_pred_with_empty_evidence']}/{evidence['normal_predictions']}")
    md.append(f"- 全样本口径 (与 train.py `evidence_in_text` 一致, 非空且可在原文回溯): {evidence['all_sample_evidence_nonempty_in_text']}/{evidence['all_sample_denominator']}")
    md.append("")
    md.append("## 5. 修前基线对照")
    md.append("")
    md.append("随包修前备份 `reports/baseline_shipment/llm.json`: Acc **0.825** / Macro-F1 **0.8091** / evidence **96/200**, "
              "model 字段写成 `Qwen2.5-7B-Instruct` (B6: mock 未注册回退成 local 模型名, 实际仍是规则替身)。")
    md.append("")
    md.append(f"- 脚本内复刻 108935a 旧实现, 在**前 200 条** (`texts[:200]`, 构成 {first_comp}; 旧 run_llm 未分层) 上: "
              f"Acc **{legacy_first200['accuracy']}** / Macro-F1 **{legacy_first200['macro_f1']}** / evidence **{legacy_first200['evidence_in_text']}**, "
              f"与随包备份逐项一致: **{replicate_match}**。")
    md.append(f"- 修后在同样前 200 条上: Acc **{new_first200['accuracy']}** / Macro-F1 **{new_first200['macro_f1']}** / evidence **{new_first200['evidence_in_text']}**。")
    md.append(f"- 关键: 前 200 条构成 ({first_comp}) 与分层 200 条 ({comp}) 不同, 且修前规则的关键词缺失/误伤也被样本构成放大; "
              "**公平对照以下表「同一分层 200 条」为准**。")
    md.append("")
    md.append("### 5.1 同一分层 200 条: 修前复刻 vs 修后")
    md.append("")
    md.append("| 指标 | 修前复刻 | 修后 | 差值 |")
    md.append("|---|---|---|---|")
    md.append(f"| Accuracy | {legacy_base['accuracy']:.4f} | {new_base['accuracy']:.4f} | {same_sample['delta']['accuracy']:+.4f} |")
    md.append(f"| Macro-F1 | {legacy_base['macro_f1']:.4f} | {new_base['macro_f1']:.4f} | {same_sample['delta']['macro_f1']:+.4f} |")
    md.append(f"| evidence 非空且可回溯 | {legacy_base['evidence_in_text']} | {new_base['evidence_in_text']} | — |")
    md.append("")
    md.append("| 类别 | 修前 P | 修前 R | 修前 F1 | 修后 P | 修后 R | 修后 F1 | Recall 变化 |")
    md.append("|---|---|---|---|---|---|---|---|")
    for c in LABELS:
        o = legacy_base["per_class"][c]
        n_ = new_base["per_class"][c]
        md.append(f"| {c} | {o['precision']:.4f} | {o['recall']:.4f} | {o['f1']:.4f} | "
                  f"{n_['precision']:.4f} | {n_['recall']:.4f} | {n_['f1']:.4f} | {same_sample['per_class_recall_delta'][c]:+.4f} |")
    md.append("")
    md.append(f"同一样本逐条变化: 修后改对 **{improved}**, 修后改错 **{regressed}**, 都对 {both_ok}, 都错 {both_wrong}。")
    md.append("")
    md.append("修前复刻混淆矩阵 (行=真实, 列=预测):")
    md.append("")
    md.append("| true \\ pred | " + " | ".join(LABELS) + " |")
    md.append("|---|" + "---|" * len(LABELS))
    for i, c in enumerate(LABELS):
        md.append(f"| {c} | " + " | ".join(str(v) for v in legacy_base["confusion_matrix"]["rows_true_cols_pred"][i]) + " |")
    md.append("")
    if fixed_examples:
        md.append("修后改对的样例 (前 6 条):")
        md.append("")
        for e in fixed_examples:
            md.append(f"- `{e['text_id']}` [{e['true']}] 修前→{e['legacy_pred']} / 修后→{e['new_pred']} (证据「{e['new_evidence']}」): {e['text']}")
        md.append("")
    if regressed_examples:
        md.append("修后改错的样例 (需排查):")
        md.append("")
        for e in regressed_examples:
            md.append(f"- `{e['text_id']}` [{e['true']}] 修前→{e['legacy_pred']} / 修后→{e['new_pred']}: {e['text']}")
        md.append("")
    md.append("## 6. 修后错误分析")
    md.append("")
    md.append(f"- 错误数 **{len(errors_new)}/{len(texts)}** (错误率 {errors_block['error_rate']:.4f}); 按标注来源: {err_by_src}")
    md.append(f"- 按标注来源准确率: " + "; ".join(
        f"{s}: {v['correct']}/{v['n']}={v['accuracy']:.4f}" for s, v in acc_by_source.items()))
    md.append("- 说明: 数据生成时 groupB 为第二标注组的故意错标 (真实噪声), 对应条目即使规则判对也会被记为「错」, 构成精度上限。")
    md.append("")
    md.append("| # | text_id | 真实 | 预测 | 来源 | 文本 |")
    md.append("|---|---|---|---|---|---|")
    for e in errors_new:
        md.append(f"| {e['idx']} | {e['text_id']} | {e['true']} | {e['pred']} | {e['label_source']} | {e['text']} |")
    md.append("")
    md.append("## 7. 故障注入 (摘要, 详见 reports/llm_fault_injection.md)")
    md.append("")
    md.append("| 场景 | 试验 | 重试成功 | 最终降级 | 标签一致 | attempts 分布 |")
    md.append("|---|---|---|---|---|---|")
    for s in scenarios:
        md.append(f"| {s['scenario']} | {s['trials']} | {s['retry_success']} | {s['final_degraded_to_rules']} | "
                  f"{s['label_consistent_with_clean_run']} | {s['attempts_dist']} |")
    md.append("")
    md.append("## 8. 局限与诚实说明")
    md.append("")
    md.append("- 本机全程 **mock 后端** (`mock-rules-v1`), 本质是离线规则替身: 上述准确率/延迟/flash 故障注入验证的是"
              "「schema 约束 + 解析校验 + 重试 + 规则降级」工程链路, 不代表真实 7B 模型的审核能力与耗时。")
    md.append("- 真实 LLM 的延迟 (每条数百 ms 到秒级) 远高于表中 mock 平均耗时; 真实模型输出非 JSON 的概率、重试后成功率需接 API 后重跑本脚本。")
    md.append("- 修前复刻为脚本内按 108935a 源码逐行复制的规则函数, 只在 `experiments/eval_llm.py` 内使用, 未改生产代码。")
    with open("reports/llm_eval.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")

    # ---------- Markdown: llm_fault_injection.md ----------
    fmd = []
    fmd.append("# 大模型审核故障注入统计 (S6)")
    fmd.append("")
    fmd.append(f"- 生成时间: {fault['meta']['generated_at']} | 脚本 `experiments/eval_llm.py`")
    fmd.append(f"- 每个场景 {FAULT_N} 次试验; 样本 `sample_texts(texts, {FAULT_N}, seed={FAULT_SEED})` 构成 {f_comp}")
    fmd.append(f"- 方法: {fault['meta']['method']}")
    fmd.append("")
    fmd.append("| 场景 | 试验 | 重试成功 (attempts=2, 无降级) | 重试成功率 | 最终降级 (rule-fallback) | 降级率 | 标签与干净运行一致 | 一致率 | schema 完整 | attempts 分布 | chat 调用总次数 | parse_failures 总数 | 耗时(s) |")
    fmd.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in scenarios:
        fmd.append(f"| {s['scenario']} | {s['trials']} | {s['retry_success']} | {s['retry_success_rate']:.4f} | "
                   f"{s['final_degraded_to_rules']} | {s['degrade_rate']:.4f} | {s['label_consistent_with_clean_run']} | "
                   f"{s['label_consistency_rate']:.4f} | {s['schema_complete']}/{s['trials']} | {s['attempts_dist']} | "
                   f"{s['total_chat_calls']} | {s['total_parse_failures']} | {s['sec']} |")
    fmd.append("")
    fmd.append("口径定义:")
    for k, v in fault["definition"].items():
        fmd.append(f"- `{k}`: {v}")
    fmd.append("")
    fmd.append("观察:")
    s0 = scenarios[0]
    fmd.append(f"- 首轮返回非 JSON: {s0['retry_success']}/{s0['trials']} 在第 2 次尝试即成功拿到合法 schema, 无一条降级; "
               f"parse_failures 累计 {s0['total_parse_failures']} (= 每条第 1 次失败计数)。")
    fmd.append(f"- 首轮返回合法 JSON 但 label 非法: {scenarios[1]['retry_success']}/{scenarios[1]['trials']} 重试成功, "
               f"非法 label 被 `VALID_LABELS` 校验拦截。")
    fmd.append(f"- 持续非 JSON (重试耗尽): {scenarios[2]['final_degraded_to_rules']}/{scenarios[2]['trials']} 降级为规则替身 "
               f"(`model='rule-fallback'`, attempts=3), schema 仍完整 {scenarios[2]['schema_complete']}/{scenarios[2]['trials']}, "
               f"标签与干净运行一致 {scenarios[2]['label_consistent_with_clean_run']}/{scenarios[2]['trials']}; 不会静默当 normal 放行。")
    fmd.append(f"- 首轮返回 json 代码围栏块: parse_json_obj 去围栏直接解析, 首轮直接成功 "
               f"{scenarios[3]['first_try_success']}/{scenarios[3]['trials']}, 重试成功 {scenarios[3]['retry_success']}, "
               f"attempts 分布 {scenarios[3]['attempts_dist']}。")
    fmd.append(f"- 四场景合计耗时 {fault['total_sec']} s (mock 后端)。")
    with open("reports/llm_fault_injection.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(fmd) + "\n")

    log(f"完成, 总耗时 {rnd(time.time() - t_start, 2)} s")
    with open("logs/04_llm_eval.log", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
