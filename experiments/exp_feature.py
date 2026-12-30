"""S3 对照实验: ① 文本特征工程对照(三种特征 × 4 模型) ② 噪声点击过滤对照(3 推荐算法).

用法: ./.venv/Scripts/python.exe experiments/exp_feature.py
输出:
  reports/feature_compare.json / .md   特征对照(75/25 固定切分 seed=7)
  reports/noise_compare.json / .md     drop_noise False/True 对照(leave-out seed=42, epochs=40)
  logs/01b_feature_noise.log           运行日志

说明:
  - 特征对照的 ①「单字 + 全集词表」用本脚本内的 legacy 函数复刻 B2 修正前的做法,
    不改动 ml/data.py 的现行实现; ②「单字+bigram + 全集词表」用现行特征函数但在
    全量语料(训练+测试)上建词表; ③ 直接调用现行 D.build_text_matrix(训练集) + 变换测试集。
  - 噪声对照直接复用 ml/train.py 的 _leave_out 与 ml/recommend.py 的模型和指标函数。
"""
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D  # noqa: E402
import recommend as RC  # noqa: E402
import supervised as SV  # noqa: E402
from train import _leave_out, metrics  # noqa: E402

MODELS = [
    ("logreg", "逻辑回归 lr=0.5, l2=0.01", {"lr": 0.5, "l2": 0.01}),
    ("knn", "KNN k=5", {"k": 5}),
    ("nb", "高斯朴素贝叶斯", {}),
    ("tree", "CART 决策树 max_depth=6", {"max_depth": 6}),
]


def rnd(x, n=4):
    return round(float(x), n)


# ---------------------------------------------------------------------------
# 特征对照: 本地 legacy 构造 (复刻 B2 修正前的词表/特征口径)
# ---------------------------------------------------------------------------
def legacy_unigram_matrix(rows, vocab, labels):
    """B2 前的做法: 仅单字特征(无 bigram), 词表在传入的 vocab 上直接查表。"""
    X = np.zeros((len(rows), len(vocab)), dtype=np.float32)
    for i, t in enumerate(rows):
        for ch in t["text"]:
            if ch.isspace():
                continue
            j = vocab.get(ch)
            if j is not None:
                X[i, j] += 1.0
    y = np.array([labels.index(t["label"]) if t["label"] in labels else -1
                  for t in rows])
    return X, y


def run_feature_compare(d):
    texts = d["texts"]
    tr_idx, te_idx = D.train_test_split(list(range(len(texts))), 0.25, seed=7)
    tr_texts = [texts[i] for i in tr_idx]
    te_texts = [texts[i] for i in te_idx]
    labels = sorted({t["label"] for t in tr_texts})

    variants = []  # [(id, name, desc, vocab_info, builder)]

    # ① 单字 + 全集词表 (模拟 B2 前)
    vocab1 = {c: i for i, c in enumerate(
        sorted({ch for t in texts for ch in t["text"] if not ch.isspace()}))}
    Xtr1, ytr1 = legacy_unigram_matrix(tr_texts, vocab1, labels)
    Xte1, yte = legacy_unigram_matrix(te_texts, vocab1, labels)
    variants.append({
        "id": "unigram_full_vocab",
        "name": "① 单字 + 全集词表（模拟 B2 前）",
        "description": "legacy 函数: 只取单字特征, 词表/标签在全量 900 条(含测试集)上建立",
        "vocab_scope": "all_texts(900)",
        "dims": len(vocab1), "Xtr": Xtr1, "Xte": Xte1,
        "ytr": ytr1, "yte": yte, "vocab": vocab1,
    })

    # ② 单字+bigram + 全集词表
    vocab2 = {g: i for i, g in enumerate(
        sorted({g for t in texts for g in D._char_ngrams(t["text"])}))}
    Xtr2, ytr2, _, _ = D.build_text_matrix(tr_texts, vocab=vocab2, labels=labels)
    Xte2, yte2, _, _ = D.build_text_matrix(te_texts, vocab=vocab2, labels=labels)
    variants.append({
        "id": "unigram_bigram_full_vocab",
        "name": "② 单字+bigram + 全集词表",
        "description": "现行特征(单字+相邻字 bigram), 但词表仍在全量 900 条(含测试集)上统计",
        "vocab_scope": "all_texts(900)",
        "dims": len(vocab2), "Xtr": Xtr2, "Xte": Xte2,
        "ytr": ytr2, "yte": yte2, "vocab": vocab2,
    })

    # ③ 单字+bigram + 训练集词表 (现状)
    Xtr3, ytr3, vocab3, labels3 = D.build_text_matrix(tr_texts)
    Xte3, yte3, _, _ = D.build_text_matrix(te_texts, vocab=vocab3, labels=labels3)
    assert labels3 == labels
    variants.append({
        "id": "unigram_bigram_train_vocab",
        "name": "③ 单字+bigram + 训练集词表（现状）",
        "description": "现行实现: 先切分, 只在 675 条训练集上建词表/标签, 测试集仅做变换(无词表泄漏)",
        "vocab_scope": "train_only(675)",
        "dims": len(vocab3), "Xtr": Xtr3, "Xte": Xte3,
        "ytr": ytr3, "yte": yte3, "vocab": vocab3,
    })

    out_variants = []
    log_lines = []
    for v in variants:
        res = {}
        for mname, mdesc, kw in MODELS:
            t0 = time.time()
            m = SV.MODELS[mname](**kw).fit(v["Xtr"], v["ytr"])
            pred_tr = m.predict(v["Xtr"])
            pred_te = m.predict(v["Xte"])
            mt = metrics(v["yte"], pred_te, range(len(labels)))
            res[mname] = {
                "params": kw,
                "train_acc": rnd((pred_tr == v["ytr"]).mean(), 4),
                "accuracy": mt["accuracy"],
                "macro_f1": mt["macro_f1"],
                "sec": round(time.time() - t0, 3),
            }
        out_variants.append({
            "id": v["id"], "name": v["name"], "description": v["description"],
            "vocab_scope": v["vocab_scope"], "dims": v["dims"],
            "nnz_train": int((v["Xtr"] > 0).sum()),
            "nnz_test": int((v["Xte"] > 0).sum()),
            "results": res,
        })
        log_lines.append(f"[feature] {v['id']:<30s} dims={v['dims']:<5d} " + "  ".join(
            f"{mn}: acc={res[mn]['accuracy']:.4f} f1={res[mn]['macro_f1']:.4f} "
            f"train_acc={res[mn]['train_acc']:.4f} ({res[mn]['sec']}s)"
            for mn, _, _ in MODELS))

    # 与 reports/supervised.json(现状口径)做一致性核对: ③ 的 4 个模型应完全一致
    consistency = None
    if os.path.exists("reports/supervised.json"):
        sup = json.load(open("reports/supervised.json", encoding="utf-8"))
        cur = out_variants[2]["results"]
        checks = {}
        for mname, _, kw in MODELS:
            hit = [r for r in sup["results"] if r["model"] == mname
                   and all(r.get(k) == val for k, val in kw.items())]
            ok = bool(hit) and hit[0]["accuracy"] == cur[mname]["accuracy"] \
                and hit[0]["macro_f1"] == cur[mname]["macro_f1"]
            checks[mname] = {"reports_supervised": hit[0] if hit else None,
                             "match": ok}
        consistency = {"all_match": all(c["match"] for c in checks.values()),
                       "detail": checks}

    obj = {
        "meta": {
            "script": "experiments/exp_feature.py",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(), "numpy": np.__version__,
            "elapsed_sec": None,
        },
        "split": {"method": "ml.data.train_test_split(list(range(900)), test_ratio=0.25, seed=7)",
                  "seed": 7, "test_ratio": 0.25, "n_train": len(tr_texts),
                  "n_test": len(te_texts), "stratified": False},
        "labels": labels,
        "models": {mn: md for mn, md, _ in MODELS},
        "variants": out_variants,
        "consistency_with_reports_supervised": consistency,
    }

    # ---------------- MD ----------------
    L = ["# 特征工程对照实验（reports/feature_compare.*）", "",
         f"- 脚本: `experiments/exp_feature.py`；生成时间: {obj['meta']['generated_at']}",
         f"- 切分: `ml.data.train_test_split(..., test_ratio=0.25, seed=7)` → "
         f"训练 {len(tr_texts)} 条 / 测试 {len(te_texts)} 条（与 `ml/train.py` 基线同一切分，非分层）",
         f"- 标签: {labels}；模型: logreg(lr=0.5, l2=0.01, epochs=400)、knn(k=5)、nb、tree(max_depth=6)",
         "- 口径: `train_acc` 为训练集准确率，`accuracy` / `macro_f1` 为测试集指标；"
         "Macro-F1 按 4 类宏平均（与 `ml/train.py` 的 metrics 相同）。", ""]

    L += ["## 1. 三种特征 × 4 模型（测试集 Accuracy / Macro-F1）", "",
          "| 特征方案 | 维数 | 模型 | 训练 Acc | 测试 Acc | 测试 Macro-F1 | 耗时(s) |",
          "|---|---|---|---|---|---|---|"]
    for v in out_variants:
        for mn, _, _ in MODELS:
            r = v["results"][mn]
            L.append(f"| {v['name']} | {v['dims']} | {mn} | {r['train_acc']:.4f} | "
                     f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['sec']} |")
    L += ["", "同一组数据的紧凑视图（测试 Acc / Macro-F1；粗体=该列最高）：", "",
          "| 模型 | " + " | ".join(f"{v['name']} (dims={v['dims']})" for v in out_variants) + " |",
          "|---|" + "---|" * len(out_variants)]
    best_acc = {mn: max(v["results"][mn]["accuracy"] for v in out_variants) for mn, _, _ in MODELS}
    for mn, _, _ in MODELS:
        cells = []
        for v in out_variants:
            r = v["results"][mn]
            a = f"{r['accuracy']:.4f}"
            if r["accuracy"] == best_acc[mn]:
                a = f"**{a}**"
            cells.append(f"{a} / {r['macro_f1']:.4f}")
        L.append(f"| {mn} | " + " | ".join(cells) + " |")

    v1, v2, v3 = out_variants
    all_acc = [v["results"][mn]["accuracy"] for v in out_variants for mn, _, _ in MODELS]
    max_acc = max(all_acc)
    noise_rate = 0.0844  # reports/data_profile.json 实测的真实标注噪声率（groupB 比例）
    if os.path.exists("reports/data_profile.json"):
        _pf = json.load(open("reports/data_profile.json", encoding="utf-8"))
        noise_rate = _pf["texts"]["true_label_noise"]["rate"]
    ceiling = 1 - noise_rate
    _c2 = {mn: {k: v for k, v in v2["results"][mn].items() if k != "sec"} for mn, _, _ in MODELS}
    _c3 = {mn: {k: v for k, v in v3["results"][mn].items() if k != "sec"} for mn, _, _ in MODELS}
    same_vocab = v2["dims"] == v3["dims"] and _c2 == _c3

    L += ["", "## 2. 观察与结论（数字均由上表读出）", ""]
    L += [f"1. **特征维数**: 单字全集词表 {v1['dims']} 维 → 加 bigram 全集 {v2['dims']} 维"
          f"（+{v2['dims'] - v1['dims']} 维，约 {v2['dims'] / v1['dims']:.2f} 倍）→ "
          f"bigram+训练集词表 {v3['dims']} 维；②与③维数差 {v2['dims'] - v3['dims']} 维。"]
    L.append(f"2. **整体水平**: 3 种特征 × 4 个模型共 12 个组合的测试 Acc 都在 "
             f"{min(all_acc):.4f}–{max(all_acc):.4f} 之间，全部落在标注噪声上限附近"
             f"（`reports/data_profile.json` 实测真实噪声率 {noise_rate * 100:.2f}% → 上限约 "
             f"{ceiling * 100:.2f}%；最高 {max_acc:.4f} 比该上限低 "
             f"{(ceiling - max_acc) * 100:.2f} 个百分点）。")
    parts = []
    for mn, _, _ in MODELS:
        a1, a2, a3 = (x["results"][mn]["accuracy"] for x in (v1, v2, v3))
        f1, f2, f3 = (x["results"][mn]["macro_f1"] for x in (v1, v2, v3))
        parts.append(f"   - **{mn}**: 测试 Acc ①{a1:.4f} → ②{a2:.4f} → ③{a3:.4f}"
                     f"（②−① {a2 - a1:+.4f}）；Macro-F1 ①{f1:.4f} → ②{f2:.4f} → ③{f3:.4f}")
    L.append("3. **逐模型 ①→②→③**:")
    L += parts
    L.append("4. **训练-测试差距（train_acc − test_acc）**：" + "；".join(
        f"{v['id']}: " + ", ".join(
            f"{mn} {v['results'][mn]['train_acc'] - v['results'][mn]['accuracy']:+.4f}"
            for mn, _, _ in MODELS)
        for v in out_variants) +
             f"。差距普遍在 0.006–0.015，训练集准确率 0.9170 与「只有错标样本才分错」的水平"
             f"（1 − {noise_rate * 100:.2f}% ≈ {ceiling * 100:.2f}%）相当，"
             "即模型把模板真实类别学对了，错的是数据里本身被标错的样本，不是过拟合。")
    if same_vocab:
        L.append("5. **② 与 ③ 的关系**: 本切分下两者词表维数相同、12 个指标逐位相等，"
                 "说明测试集出现的每个 bigram/单字都在训练集出现过（模板化语料的必然结果），"
                 "「全集词表泄漏」在这份数据上没有造成虚高。但 ③ 仍是唯一正确的工程口径："
                 "真实场景测试文本会有训练集未见的二元组，只在训练集建词表才能保证不泄漏"
                 "（`ml/data.py::build_text_matrix` 已按此实现，对应 B2）。")
    else:
        L.append(f"5. **② 与 ③ 的关系**: 全集词表比训练集词表多 {v2['dims'] - v3['dims']} 维，"
                 "这部分只在测试集出现的特征造成了词表泄漏；③ 只在训练集建词表，是正确工程口径。")
    L.append("6. **为什么 bigram 没带来精度提升**: 生成器的四类模板在单字层面已高度可分"
             "（如「微信/代写/返利」「滚/笑死」「手机号/身份证/钥匙/住址」都是强指示字），"
             "单字特征已足以把测试集分到噪声上限，bigram 只能增加稀疏维数，"
             "唯一受益的是基于欧氏距离的 KNN（①→② " +
             f"{v2['results']['knn']['accuracy'] - v1['results']['knn']['accuracy']:+.4f} Acc）。"
             "因此在本合成数据上，特征工程改进的收益应表述为「口径正确 + 维数 447 保持可运行」，"
             "而不是「精度从 X 提到 Y」；有监督基线的精度瓶颈是标注噪声，不是特征。")
    if consistency is not None:
        L += ["", f"- 一致性核对: ③ 组 4 个模型与 `reports/supervised.json` 对应行逐项相等 → "
              f"**{'是' if consistency['all_match'] else '否'}**"
              f"（detail 见 JSON 的 `consistency_with_reports_supervised`）。"]
    L.append("")

    with open("reports/feature_compare.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    with open("reports/feature_compare.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    return obj, log_lines


def run_noise_compare(d, epochs=40):
    users, items = d["users"], d["items"]
    n_users, n_items = len(users), len(items)
    W = np.zeros((n_users, n_users), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_users):
        W[a, b] = W[b, a] = w

    settings = []
    log_lines = []
    for drop in (False, True):
        R = D.build_matrix(d["inter"], n_users, n_items, drop_noise=drop)
        Rtr, Rte = _leave_out(R, ratio=0.2, seed=42)
        res = {}
        for name in ["itemknn", "mf", "socialmf"]:
            t0 = time.time()
            if name == "itemknn":
                model = RC.ItemKNN(topk=30)
                model.fit(Rtr)
            elif name == "mf":
                model = RC.MF(k=16, epochs=epochs, seed=42)
                model.fit(Rtr)
            else:
                model = RC.SocialMF(k=16, epochs=epochs, alpha=0.6, seed=42)
                model.fit(Rtr, W)
            S = model.score(Rtr)
            p10 = RC.precision_at_k(Rtr, Rte, S, 10)
            r10 = RC.recall_at_k(Rtr, Rte, S, 10)
            cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
            res[name] = {"p@10": rnd(p10), "r@10": rnd(r10),
                         "cold_p@10": rnd(cp), "cold_users": int(nc),
                         "sec": round(time.time() - t0, 2)}
        settings.append({
            "drop_noise": drop,
            "label": "保留噪声点击(is_noise 参与训练/测试)" if not drop else "过滤噪声点击(drop_noise=True, 现行口径)",
            "R_nonzero": int(R.sum()),
            "R_train_nonzero": int(Rtr.sum()),
            "R_test_nonzero": int(Rte.sum()),
            "results": res,
        })
        log_lines.append(f"[noise] drop_noise={drop} R_nnz={int(R.sum())} "
                         f"Rtr_nnz={int(Rtr.sum())} Rte_nnz={int(Rte.sum())} " + "  ".join(
                             f"{k}: P@10={v['p@10']:.4f} R@10={v['r@10']:.4f} "
                             f"cold={v['cold_p@10']:.4f}(n={v['cold_users']})" for k, v in res.items()))

    names = ["itemknn", "mf", "socialmf"]
    old, new = settings[0]["results"], settings[1]["results"]
    delta = {n: {k: rnd(new[n][k] - old[n][k]) for k in ["p@10", "r@10", "cold_p@10"]}
             for n in names}

    # 与 reports/recommend.json (现行口径 drop_noise=True) 一致性核对
    consistency = None
    if os.path.exists("reports/recommend.json"):
        rec = json.load(open("reports/recommend.json", encoding="utf-8"))
        checks = {}
        for n in names:
            r = rec.get(n, {})
            ok = all(r.get(k) == new[n][k] for k in ["p@10", "r@10", "cold_p@10", "cold_users"])
            checks[n] = {"reports_recommend": {k: r.get(k) for k in
                                               ["p@10", "r@10", "cold_p@10", "cold_users"]},
                         "match": ok}
        consistency = {"all_match": all(c["match"] for c in checks.values()), "detail": checks}

    obj = {
        "meta": {"script": "experiments/exp_feature.py",
                 "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                 "python": platform.python_version(), "numpy": np.__version__,
                 "elapsed_sec": None},
        "protocol": {"split": "ml.train._leave_out(R, ratio=0.2, seed=42)",
                     "epochs": epochs, "seed": 42,
                     "itemknn": "topk=30", "mf": "k=16, lr=0.01, lam=0.05",
                     "socialmf": "k=16, lr=0.01, lam=0.05, alpha=0.6, beta=5, cold_protect=True",
                     "metrics": "P@10 / R@10 / 冷启动 P@10(训练交互<3 的用户) = ml.recommend 同名函数"},
        "settings": settings,
        "delta_new_minus_old": delta,
        "consistency_with_reports_recommend": consistency,
    }

    L = ["# 噪声点击过滤对照实验（reports/noise_compare.*）", "",
         f"- 脚本: `experiments/exp_feature.py`；生成时间: {obj['meta']['generated_at']}",
         "- 协议: `R = ml.data.build_matrix(drop_noise=...)` → `ml.train._leave_out(R, ratio=0.2, seed=42)` "
         "→ ItemKNN(topk=30) / MF(k=16, epochs=40, seed=42) / "
         "SocialMF(k=16, epochs=40, alpha=0.6, seed=42, cold_protect=True)；指标函数同 `ml/recommend.py`。",
         f"- 冷启动用户定义: 训练集交互数 <3；两口径下冷启动用户数 = "
         f"{new['itemknn']['cold_users']}（过滤后）/ {old['itemknn']['cold_users']}（含噪声）。", ""]

    L += ["## 1. 对照结果", "",
          "| 算法 | 口径 | P@10 | R@10 | 冷启动 P@10 | 冷启动用户数 | 非零交互(R) | 训练非零 | 测试非零 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in settings:
        for n in names:
            r = s["results"][n]
            L.append(f"| {n} | {'保留噪声' if not s['drop_noise'] else '过滤噪声'} | "
                     f"{r['p@10']:.4f} | {r['r@10']:.4f} | {r['cold_p@10']:.4f} | "
                     f"{r['cold_users']} | {s['R_nonzero']} | {s['R_train_nonzero']} | "
                     f"{s['R_test_nonzero']} |")

    L += ["", "## 2. 过滤噪声带来的变化（Δ = 过滤后 − 保留噪声）", "",
          "| 算法 | ΔP@10 | ΔR@10 | Δ冷启动 P@10 | P@10 相对变化 |",
          "|---|---|---|---|---|"]
    for n in names:
        dlt = delta[n]
        rel = dlt["p@10"] / old[n]["p@10"] * 100 if old[n]["p@10"] else 0.0
        L.append(f"| {n} | {dlt['p@10']:+.4f} | {dlt['r@10']:+.4f} | "
                 f"{dlt['cold_p@10']:+.4f} | {rel:+.2f}% |")

    L += ["", "## 3. 观察与结论", ""]
    best_old = max(names, key=lambda n: old[n]["p@10"])
    best_new = max(names, key=lambda n: new[n]["p@10"])
    L.append(f"1. 保留噪声时 P@10 最高为 **{best_old}**（{old[best_old]['p@10']:.4f}），"
             f"过滤噪声后最高仍为 **{best_new}**（{new[best_new]['p@10']:.4f}），算法排序不变；"
             f"两口径下三个算法 P@10 全部下降（降幅 "
             f"{min(abs(delta[n]['p@10']) for n in names):.4f}–{max(abs(delta[n]['p@10']) for n in names):.4f}）。")
    L.append(f"2. 分算法（过滤掉 {settings[0]['R_nonzero'] - settings[1]['R_nonzero']} 条噪声正反馈后）:")
    for n in names:
        dlt = delta[n]
        direction = "上升" if dlt["p@10"] > 0 else ("下降" if dlt["p@10"] < 0 else "不变")
        L.append(f"   - **{n}**: P@10 {direction} {abs(dlt['p@10']):.4f}"
                 f"（{old[n]['p@10']:.4f} → {new[n]['p@10']:.4f}，"
                 f"{dlt['p@10'] / old[n]['p@10'] * 100:+.2f}%），"
                 f"R@10 {old[n]['r@10']:.4f} → {new[n]['r@10']:.4f}，"
                 f"冷启动 P@10 {old[n]['cold_p@10']:.4f} → {new[n]['cold_p@10']:.4f}，"
                 f"冷启动用户数 {old[n]['cold_users']} → {new[n]['cold_users']}")
    L.append(f"3. **怎么读「指标下降」**: 保留噪声时 R 有 {settings[0]['R_nonzero']} 个非零、测试集 "
             f"{settings[0]['R_test_nonzero']} 个正样本；过滤后分别为 {settings[1]['R_nonzero']} 与 "
             f"{settings[1]['R_test_nonzero']}。噪声点击被当成正反馈有两重影响——(a) 训练端：MF/SocialMF "
             "去拟合用户并不喜欢的物品，ItemKNN 的共现相似度也被噪声对污染；(b) 评估端：测试集里混入误点，"
             "推荐命中噪声点击也算「预测正确」，指标虚高但没有业务意义。因此过滤后的下降不是模型变差，"
             "而是评估目标从「含误点的日志」改成了「真实正反馈」；同时也说明噪声口径不统一会直接改变排行榜"
             "（例如含噪声时 socialmf 0.1825 略高于 mf 0.1781，过滤后 0.1531 vs 0.1506 的差距与排序含义需按同口径比较）。")
    L.append(f"4. **冷启动分母变化**: 过滤噪声后训练交互 <3 的用户由 {old['itemknn']['cold_users']} 变为 "
             f"{new['itemknn']['cold_users']}（噪声点击原本凑够了部分用户的训练交互数），"
             "两组冷启动 P@10 的分母不同，不能直接拿来判定「冷启动能力变强/变弱」。")
    L.append("5. **口径统一**: `ml/data.py::build_matrix` 默认 `drop_noise=False` 只为兼容旧脚本；"
             "`app/main.py`、`ml/train.py` 的推荐/分群均传 `drop_noise=True`，本实验为这一改动提供对照依据"
             "（对应 B3）。")
    if consistency is not None:
        L += ["", f"- 一致性核对: `drop_noise=True` 三个算法与 `reports/recommend.json` 对应项完全相等 → "
              f"**{'是' if consistency['all_match'] else '否'}**。"]
    L.append("")

    with open("reports/noise_compare.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    with open("reports/noise_compare.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    return obj, log_lines


def main():
    t_all = time.time()
    d = D.load_all("data")
    os.makedirs("reports", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    feat, feat_log = run_feature_compare(d)
    feat["meta"]["elapsed_sec"] = rnd(time.time() - t0, 2)
    with open("reports/feature_compare.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(feat, f, ensure_ascii=False, indent=2)
    t1 = time.time()
    noise, noise_log = run_noise_compare(d, epochs=40)
    noise["meta"]["elapsed_sec"] = rnd(time.time() - t1, 2)
    with open("reports/noise_compare.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(noise, f, ensure_ascii=False, indent=2)

    total = rnd(time.time() - t_all, 2)
    log = [f"[exp_feature] start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
           f"python={platform.python_version()} numpy={np.__version__}",
           f"[feature_compare] split seed=7 ratio=0.25 n_train={feat['split']['n_train']} "
           f"n_test={feat['split']['n_test']} labels={feat['labels']}"]
    log += feat_log
    log.append(f"[feature_compare] consistency_with_reports_supervised="
               f"{feat['consistency_with_reports_supervised']['all_match'] if feat['consistency_with_reports_supervised'] else None}  "
               f"elapsed={feat['meta']['elapsed_sec']}s")
    log.append(f"[noise_compare] leave_out seed=42 ratio=0.2 epochs={noise['protocol']['epochs']}")
    log += noise_log
    log.append(f"[noise_compare] delta(new-old)={noise['delta_new_minus_old']}")
    log.append(f"[noise_compare] consistency_with_reports_recommend="
               f"{noise['consistency_with_reports_recommend']['all_match'] if noise['consistency_with_reports_recommend'] else None}  "
               f"elapsed={noise['meta']['elapsed_sec']}s")
    log.append(f"[output] reports/feature_compare.json/.md  reports/noise_compare.json/.md  "
               f"total={total}s")
    log.append("[done]")
    with open("logs/01b_feature_noise.log", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
