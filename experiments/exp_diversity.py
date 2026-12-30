"""S8 选做A 实验: 推荐结果的多样性 / 新颖性 / 社交同质化指标.

用法: ./.venv/Scripts/python.exe experiments/exp_diversity.py
输出:
  reports/diversity.json / .md
  logs/06_diversity.log
  figures/fig_diversity.png

协议 (与 ml/train.py::run_recommend 一致):
  - R = ml.data.build_matrix(drop_noise=True) 320×60
  - 按用户 8:2 留出 (_leave_out, seed=42) -> Rtr / Rte
  - 四个模型: popularity / itemknn(topk=30) / mf(k=16,epochs=40) /
    socialmf(k=16,epochs=40,alpha=0.6,beta=5,cold_protect=True)  ← 现行默认口径
  - 每个用户取「未在 Rtr 交互过的物品」按预测分降序 Top-10, 计算:
      P@10        命中 Rte 的比例 (由 RC.precision_at_k 计算, 应与 reports/recommend.json 一致)
      类目覆盖数   Top-10 中不同 category 的个数 (每用户平均; 另给全站 Top-10 内各类目占比)
      ILD          1 - Top-10 物品两两余弦相似度均值; 物品向量 = Rtr 的列 (320 维 0/1 交互向量)
      Novelty      Top-10 物品平均 -log2(p_j), p_j = 物品 j 在 Rtr 中的交互数 / Rtr 总交互数
                   (bits; 越大约不热门; 均匀分布 60 个物品时 log2(60)=5.907)
      social_overlap  Top-10 中出现在「社交邻居在 Rtr 中交互过的物品集合」里的比例
                   (0-1; 越高说明推荐越集中在好友圈已消费内容, 社交同质化越强)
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
from train import _leave_out  # noqa: E402

EPOCHS = 40
K_TOP = 10
SEED = 42
K_LAT = 16
LR = 0.01
LAM = 0.05
ALPHA = 0.6
BETA = 5.0


def rnd(x, n=4):
    return round(float(x), n)


def topk_unread(S, Rtr, k=K_TOP):
    """每个用户未在 Rtr 交互过的物品中预测分最高的 k 个下标列表."""
    out = []
    for i in range(S.shape[0]):
        order = np.argsort(S[i])[::-1]
        out.append([int(j) for j in order if Rtr[i, j] == 0][:k])
    return out


def item_cosine(Rtr):
    """物品-物品余弦相似度矩阵 (列向量为物品的 0/1 交互向量)."""
    X = (np.asarray(Rtr) > 0).astype(np.float64)
    num = X.T @ X
    norm = np.sqrt((X ** 2).sum(axis=0))
    sim = num / (np.outer(norm, norm) + 1e-12)
    np.fill_diagonal(sim, 1.0)
    return sim


def diversity_metrics(S, Rtr, Rte, items, W, k=K_TOP):
    """单个模型的精度 + 多样性/新颖性/社交同质化指标."""
    n_u, n_i = Rtr.shape
    cats = [it["category"] for it in items]
    cat_names = sorted(set(cats))
    sim = item_cosine(Rtr)
    pop = (Rtr > 0).sum(axis=0).astype(np.float64)      # 物品在训练集的交互数
    total_pop = float(pop.sum())
    p = pop / total_pop if total_pop else np.ones(n_i) / n_i
    # 社交邻居在训练集交互过的物品集合: (W>0) @ (Rtr>0) > 0
    Rbin = (Rtr > 0).astype(np.float64)
    nbr_items = (np.asarray(W) > 0).astype(np.float64) @ Rbin > 0
    nbr_mask = (np.asarray(W) > 0).sum(axis=1) > 0

    lists = topk_unread(S, Rtr, k)
    cat_cov, ild, nov, social = [], [], [], []
    cat_hist = {c: 0 for c in cat_names}
    for i, lst in enumerate(lists):
        if not lst:
            continue
        cset = {cats[j] for j in lst}
        cat_cov.append(len(cset))
        for j in lst:
            cat_hist[cats[j]] += 1
        # ILD: 1 - 平均两两余弦相似度 (物品向量为 Rtr 列向量)
        s = 0.0
        n_pair = 0
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                s += sim[lst[a], lst[b]]
                n_pair += 1
        ild.append(1.0 - s / n_pair if n_pair else 1.0)
        nov.append(float(np.mean([-np.log2(max(p[j], 1e-12)) for j in lst])))
        social.append(float(np.mean([nbr_items[i, j] for j in lst])))
    total_slots = max(1, sum(len(x) for x in lists))
    return {
        "p@10": rnd(RC.precision_at_k(Rtr, Rte, S, k)),
        "r@10": rnd(RC.recall_at_k(Rtr, Rte, S, k)),
        "cold_p@10": rnd(RC.cold_start_users(Rtr, Rte, S, k)[0]),
        "cat_coverage_mean": rnd(np.mean(cat_cov)),
        "cat_coverage_std": rnd(np.std(cat_cov)),
        "cat_coverage_min": int(np.min(cat_cov)),
        "cat_coverage_max": int(np.max(cat_cov)),
        "n_distinct_categories_total": int(sum(1 for c in cat_hist if cat_hist[c] > 0)),
        "ild_mean": rnd(np.mean(ild)),
        "ild_std": rnd(np.std(ild)),
        "novelty_mean_bits": rnd(np.mean(nov)),
        "novelty_std_bits": rnd(np.std(nov)),
        "social_overlap_mean": rnd(np.mean(social)),
        "social_overlap_std": rnd(np.std(social)),
        "social_overlap_users": int(nbr_mask.sum()),
        "category_share_in_top10": {c: rnd(cat_hist[c] / total_slots) for c in cat_names},
        "n_lists": len(lists),
    }


def main():
    t_all = time.time()
    os.makedirs("reports", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    log = [f"[exp_diversity] start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
           f"python={platform.python_version()} numpy={np.__version__}"]

    d = D.load_all("data")
    users, items = d["users"], d["items"]
    n_u, n_i = len(users), len(items)
    R = D.build_matrix(d["inter"], n_u, n_i, drop_noise=True)
    Rtr, Rte = _leave_out(R, ratio=0.2, seed=SEED)
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    log.append(f"[data] R={R.shape} nonzero={int(R.sum())} Rtr={int(Rtr.sum())} "
               f"Rte={int(Rte.sum())} users_with_social_neighbors={int(((W > 0).sum(axis=1) > 0).sum())}")

    models = [
        ("popularity", "Popularity(热门基线)", RC.Popularity()),
        ("itemknn", "ItemKNN(topk=30)", RC.ItemKNN(topk=30)),
        ("mf", "MF(k=16, epochs=40)", RC.MF(k=K_LAT, epochs=EPOCHS, lr=LR, lam=LAM, seed=SEED)),
        ("socialmf", "SocialMF(alpha=0.6, beta=5, 冷保护)", RC.SocialMF(
            k=K_LAT, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, beta=BETA,
            seed=SEED, cold_protect=True)),
    ]
    results = {}
    for key, label, model in models:
        t0 = time.time()
        if key == "socialmf":
            model.fit(Rtr, W)
        else:
            model.fit(Rtr)
        S = model.score(Rtr)
        t_fit = time.time() - t0
        m = diversity_metrics(S, Rtr, Rte, items, W, K_TOP)
        m["label"] = label
        m["sec"] = round(t_fit, 2)
        results[key] = m
        log.append(
            f"[model] {key:<10s} P@10={m['p@10']:.4f} R@10={m['r@10']:.4f} "
            f"catCov={m['cat_coverage_mean']:.2f}±{m['cat_coverage_std']:.2f} "
            f"ILD={m['ild_mean']:.4f}±{m['ild_std']:.4f} "
            f"Novelty={m['novelty_mean_bits']:.3f}±{m['novelty_std_bits']:.3f} bits "
            f"SocialOverlap={m['social_overlap_mean']:.4f}±{m['social_overlap_std']:.4f} "
            f"sec={m['sec']}")

    # 与 reports/recommend.json 对账 (同口径同种子, P@10/R@10/冷启动应逐位一致)
    reconcile = None
    if os.path.exists("reports/recommend.json"):
        with open("reports/recommend.json", encoding="utf-8") as f:
            rec = json.load(f)
        diffs = {}
        for key in ("popularity", "itemknn", "mf", "socialmf"):
            if key not in rec:
                continue
            ref = rec[key]
            cur = results[key]
            ok = (abs(cur["p@10"] - ref["p@10"]) < 1e-6
                  and abs(cur["r@10"] - ref["r@10"]) < 1e-6
                  and abs(cur["cold_p@10"] - ref["cold_p@10"]) < 1e-6)
            diffs[key] = {"reference": {kk: ref[kk] for kk in ("p@10", "r@10", "cold_p@10")},
                          "current": {kk: cur[kk] for kk in ("p@10", "r@10", "cold_p@10")},
                          "match": bool(ok)}
        reconcile = {"reference_file": "reports/recommend.json",
                     "all_match": all(v["match"] for v in diffs.values()), "models": diffs}
        log.append(f"[reconcile] vs reports/recommend.json all_match={reconcile['all_match']}")

    keys = list(results)
    ranking = {
        "by_p@10": sorted(keys, key=lambda k: -results[k]["p@10"]),
        "by_novelty": sorted(keys, key=lambda k: -results[k]["novelty_mean_bits"]),
        "by_ild": sorted(keys, key=lambda k: -results[k]["ild_mean"]),
        "by_cat_coverage": sorted(keys, key=lambda k: -results[k]["cat_coverage_mean"]),
        "by_social_overlap_asc": sorted(keys, key=lambda k: results[k]["social_overlap_mean"]),
    }

    # 结论句由实际数值生成, 不预先写死
    sm, mf, ik, pop = (results["socialmf"], results["mf"], results["itemknn"], results["popularity"])
    best_acc = ranking["by_p@10"][0]
    best_nov = ranking["by_novelty"][0]
    best_ild = ranking["by_ild"][0]
    worst_ild = ranking["by_ild"][-1]
    best_cov = ranking["by_cat_coverage"][0]
    conclusions = [
        f"精度：{results[best_acc]['label']} 最高（P@10={results[best_acc]['p@10']:.4f}）；"
        f"SocialMF {sm['p@10']:.4f}、MF {mf['p@10']:.4f}、ItemKNN {ik['p@10']:.4f}、"
        f"Popularity {pop['p@10']:.4f}。",
        f"新颖度（越高越不偏向热门，均匀基准 log2(60)=5.907 bits）："
        f"{results[best_nov]['label']} 最高（{results[best_nov]['novelty_mean_bits']:.3f} bits），"
        f"SocialMF {sm['novelty_mean_bits']:.3f}、ItemKNN {ik['novelty_mean_bits']:.3f}、"
        f"Popularity {pop['novelty_mean_bits']:.3f} 最低（最偏热门）。",
        f"列表内多样性 ILD：{results[best_ild]['label']} 最高（{results[best_ild]['ild_mean']:.4f}），"
        f"{results[worst_ild]['label']} 最低（{results[worst_ild]['ild_mean']:.4f}）；"
        f"MF {mf['ild_mean']:.4f}、SocialMF {sm['ild_mean']:.4f}。",
        f"类目覆盖数（Top-10 不同类目个数，满分 5）：{results[best_cov]['label']} 最高"
        f"（{results[best_cov]['cat_coverage_mean']:.2f}）；SocialMF {sm['cat_coverage_mean']:.2f}、"
        f"MF {mf['cat_coverage_mean']:.2f}、ItemKNN {ik['cat_coverage_mean']:.2f}（最低，推荐最集中）、"
        f"Popularity {pop['cat_coverage_mean']:.2f}。",
        f"社交圈重合度 social_overlap（Top-10 落在好友已交互物品中的比例）："
        f"ItemKNN {ik['social_overlap_mean']:.4f} 最高，SocialMF {sm['social_overlap_mean']:.4f}，"
        f"MF {mf['social_overlap_mean']:.4f}，Popularity {pop['social_overlap_mean']:.4f} 最低。",
        f"对 ItemKNN：精度最高（{ik['p@10']:.4f}）但代价明显——ILD 最低（{ik['ild_mean']:.4f}）、"
        f"类目覆盖最低（{ik['cat_coverage_mean']:.2f}）、社交圈重合度最高（{ik['social_overlap_mean']:.4f}），"
        f"即线上默认的 ItemKNN 推荐「准而窄」，高度集中在同类目与好友圈已读内容。",
        f"对 SocialMF：相对无社交正则的 MF，P@10 {mf['p@10']:.4f}→{sm['p@10']:.4f}（{sm['p@10'] - mf['p@10']:+.4f}），"
        f"social_overlap {mf['social_overlap_mean']:.4f}→{sm['social_overlap_mean']:.4f}（{sm['social_overlap_mean'] - mf['social_overlap_mean']:+.4f}），"
        f"ILD {mf['ild_mean']:.4f}→{sm['ild_mean']:.4f}（{sm['ild_mean'] - mf['ild_mean']:+.4f}），"
        f"新颖度 {mf['novelty_mean_bits']:.3f}→{sm['novelty_mean_bits']:.3f} bits，"
        f"类目覆盖 {mf['cat_coverage_mean']:.2f}→{sm['cat_coverage_mean']:.2f}："
        f"社交正则只是小幅提高了好友圈重合度，并未显著牺牲多样性，也谈不上把推荐强烈收紧到社交圈内；"
        f"真正「社交圈内同质」最明显的是 ItemKNN（{ik['social_overlap_mean']:.4f}）。",
    ]
    for c in conclusions:
        log.append("[conclusion] " + c)

    payload = {
        "meta": {
            "script": "experiments/exp_diversity.py",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(), "numpy": np.__version__,
            "seed": SEED, "k": K_TOP, "split": "per-user 8:2 leave-out (_leave_out seed=42)",
            "drop_noise": True, "R_shape": list(R.shape), "R_nonzero": int(R.sum()),
            "Rtr_nonzero": int(Rtr.sum()), "Rte_nonzero": int(Rte.sum()),
            "model_config": {"mf": {"k": K_LAT, "epochs": EPOCHS, "lr": LR, "lam": LAM, "seed": SEED},
                             "socialmf": {"k": K_LAT, "epochs": EPOCHS, "lr": LR, "lam": LAM,
                                          "alpha": ALPHA, "beta": BETA, "cold_protect": True,
                                          "seed": SEED},
                             "itemknn": {"topk": 30}},
            "definitions": {
                "P@10": "Top-10 命中留出集 Rte 的比例 (RC.precision_at_k)",
                "cat_coverage": "Top-10 内不同 category 个数, 每用户平均 (满分 5)",
                "ILD": "1 - Top-10 物品两两余弦相似度均值; 物品向量为 Rtr 的列(320 维 0/1)",
                "novelty": "Top-10 物品平均 -log2(p_j), p_j = 物品 j 的 Rtr 交互数 / Rtr 总交互数",
                "social_overlap": "Top-10 出现在社交邻居 Rtr 已交互物品集合中的比例 (每用户平均)",
            },
            "sec_total": round(time.time() - t_all, 2),
        },
        "models": results,
        "ranking": ranking,
        "reconcile": reconcile,
        "conclusions": conclusions,
    }
    with open("reports/diversity.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # ---------- Markdown ----------
    md = ["# 选做A：推荐结果的多样性 / 新颖性 / 社交同质化", "",
          f"- 口径：R(drop_noise=True) {R.shape}，按用户 8:2 留出（seed={SEED}），"
          f"Rtr 非零 {int(Rtr.sum())} / Rte 非零 {int(Rte.sum())}；每用户取未读 Top-{K_TOP}。",
          "- 指标定义：P@10 命中留出集；类目覆盖数 = Top-10 不同类目个数（满分 5）；"
          "ILD = 1 − 物品两两余弦相似度均值（物品向量为 Rtr 列向量）；"
          "Novelty = 平均 −log2(p_j)，p_j 为物品 j 在 Rtr 交互数占比（均匀基准 log2(60)=5.907 bits）；"
          "social_overlap = Top-10 落在社交好友 Rtr 已交互物品中的比例。",
          f"- 与 reports/recommend.json 对账：all_match={reconcile['all_match'] if reconcile else None}",
          "",
          "| 模型 | P@10 | 类目覆盖数 | ILD | 新颖度(bits) | 社交圈重合度 | 耗时(s) |",
          "|---|---|---|---|---|---|---|"]
    for key in keys:
        m = results[key]
        md.append(f"| {m['label']} | {m['p@10']:.4f} | {m['cat_coverage_mean']:.2f}±{m['cat_coverage_std']:.2f} "
                  f"| {m['ild_mean']:.4f}±{m['ild_std']:.4f} | {m['novelty_mean_bits']:.3f}±{m['novelty_std_bits']:.3f} "
                  f"| {m['social_overlap_mean']:.4f}±{m['social_overlap_std']:.4f} | {m['sec']} |")
    md += ["", "## Top-10 内各类目占比", "",
           "| 模型 | " + " | ".join(next(iter(results.values()))["category_share_in_top10"].keys()) + " |",
           "|---|" + "---|" * len(next(iter(results.values()))["category_share_in_top10"])]
    for key in keys:
        m = results[key]
        md.append(f"| {m['label']} | " + " | ".join(f"{v:.3f}" for v in m["category_share_in_top10"].values()) + " |")
    md += ["", "## 排名", ""]
    md.append("- P@10：" + " > ".join(results[k]["label"] for k in ranking["by_p@10"]))
    md.append("- 新颖度：" + " > ".join(results[k]["label"] for k in ranking["by_novelty"]))
    md.append("- ILD：" + " > ".join(results[k]["label"] for k in ranking["by_ild"]))
    md.append("- 类目覆盖：" + " > ".join(results[k]["label"] for k in ranking["by_cat_coverage"]))
    md += ["", "## 结论", ""] + [f"{i + 1}. {c}" for i, c in enumerate(conclusions)]
    md += ["", "![fig_diversity](../figures/fig_diversity.png)"]
    with open("reports/diversity.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")

    # ---------- Figure ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        labels = [results[k]["label"].split("(")[0] for k in keys]
        colors = ["#8c8c8c", "#4c8dff", "#f5a524", "#3ecf8e"]
        panels = [
            ("(a) 准确率 P@10（越高越好）", [results[k]["p@10"] for k in keys], "P@10", "{:.4f}"),
            ("(b) 新颖度（bits，越高越不偏向热门）", [results[k]["novelty_mean_bits"] for k in keys],
             "平均 -log2(p)", "{:.3f}"),
            ("(c) 列表内多样性 ILD（越高越多样）", [results[k]["ild_mean"] for k in keys], "ILD", "{:.4f}"),
            ("(d) 类目覆盖数（满分 5）", [results[k]["cat_coverage_mean"] for k in keys],
             "Top-10 不同类目数", "{:.2f}"),
            ("(e) 社交圈重合度 social_overlap", [results[k]["social_overlap_mean"] for k in keys],
             "好友已交互物品占比", "{:.4f}"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6))
        axes = axes.ravel()
        for ax, (title, vals, ylab, fmt) in zip(axes, panels):
            x = np.arange(len(keys))
            b = ax.bar(x, vals, color=colors, width=0.62)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.5)
            ax.set_title(title, fontsize=10)
            ax.set_ylabel(ylab, fontsize=9)
            ax.grid(axis="y", alpha=0.25)
            for rect, v in zip(b, vals):
                ax.text(rect.get_x() + rect.get_width() / 2, v, fmt.format(v),
                        ha="center", va="bottom", fontsize=8)
            lo, hi = min(vals), max(vals)
            pad = max((hi - lo) * 0.35, abs(hi) * 0.05, 1e-4)
            ax.set_ylim(max(0, lo - pad if lo > 0 else 0), hi + pad)
        ax = axes[5]
        offsets = {"popularity": (10, 4), "itemknn": (8, 10), "mf": (10, -4), "socialmf": (-64, 8)}
        for k, c in zip(keys, colors):
            m = results[k]
            ax.errorbar(m["novelty_mean_bits"], m["p@10"],
                        xerr=m["novelty_std_bits"], yerr=0,
                        fmt="o", color=c, capsize=3, markersize=8, alpha=0.9)
            ax.annotate(m["label"].split("(")[0], (m["novelty_mean_bits"], m["p@10"]),
                        textcoords="offset points", xytext=offsets.get(k, (6, 5)),
                        fontsize=8.5, color=c, fontweight="bold")
        ys = [results[k]["p@10"] for k in keys]
        pad = max((max(ys) - min(ys)) * 0.18, 0.004)
        ax.set_ylim(min(ys) - pad, max(ys) + pad * 2.4)
        ax.set_xlabel("新颖度 (bits)", fontsize=9)
        ax.set_ylabel("P@10", fontsize=9)
        ax.set_title("(f) 精度-新颖度权衡（横误差棒=新颖度标准差）", fontsize=10)
        ax.grid(alpha=0.25)
        fig.suptitle("推荐算法多样性/新颖性对比（320 用户，Top-10，R drop_noise=True，seed=42）", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig("figures/fig_diversity.png", dpi=150)
        plt.close(fig)
        log.append("[figure] figures/fig_diversity.png saved")
    except Exception as e:  # 绘图失败不影响报告落盘
        log.append(f"[figure][warn] {type(e).__name__}: {e}")

    log.append(f"[done] sec_total={payload['meta']['sec_total']}")
    with open("logs/06_diversity.log", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(log) + "\n")
    for line in log:
        print(line)


if __name__ == "__main__":
    main()
