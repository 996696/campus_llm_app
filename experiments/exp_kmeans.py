"""S4 超参数实验 ②: K-Means 聚类数 k 与随机种子的稳定性网格.

用法: ./.venv/Scripts/python.exe experiments/exp_kmeans.py
输出:
  reports/grid_kmeans.json / .md   9 个 k × 5 个种子的 silhouette / inertia 明细与 mean±std
  logs/02b_kmeans_grid.log         运行日志
  figures/fig_kmeans_silhouette.png  轮廓系数 mean±std 误差棒 + inertia 双轴

协议:
  - 特征与 ml/train.py::run_cluster 一致: R = ml.data.build_matrix(drop_noise=True)
    (320 用户 × 60 物品 0/1), 按行 L2 归一化 X = R / (||R|| + 1e-9)
  - k ∈ {2,3,4,5,6,7,8,9,10}, seed ∈ {0,1,7,42,123}, n_init=5, iters=100
  - 每次 (k, seed) 调 ml.cluster.kmeans(X, k, seed, n_init=5), 取 n_init 中 inertia 最小的一次;
    silhouette 用 ml.cluster.silhouette
  - 另附 seed=42 下各 k 的簇画像(人数/平均交互数/院系纯度)用于解释聚类结构与稳定性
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

import cluster  # noqa: E402
import data as D  # noqa: E402

KS = [2, 3, 4, 5, 6, 7, 8, 9, 10]
SEEDS = [0, 1, 7, 42, 123]
N_INIT = 5


def rnd(x, n=4):
    return round(float(x), n)


def cluster_profiles(X, labels, users, R, cats):
    """seed=42 单次结果的簇画像: 人数、平均交互数、主导院系及其占比、物品类目偏好分布."""
    out = []
    inter_per_user = R.sum(axis=1)
    for c in sorted(set(labels)):
        m = labels == c
        depts = {}
        for u, keep in zip(users, m):
            if keep:
                depts[u["dept"]] = depts.get(u["dept"], 0) + 1
        top = max(depts.items(), key=lambda kv: kv[1])
        pref = {}
        prof = R[m].sum(axis=0)
        for j, cat in enumerate(cats):
            pref[cat] = pref.get(cat, 0.0) + float(prof[j])
        tot = sum(pref.values()) or 1.0
        pref = {k: rnd(v / tot, 3) for k, v in sorted(pref.items(), key=lambda kv: -kv[1])}
        out.append({
            "cluster": int(c),
            "size": int(m.sum()),
            "mean_interactions": rnd(inter_per_user[m].mean(), 2),
            "min_interactions": int(inter_per_user[m].min()),
            "max_interactions": int(inter_per_user[m].max()),
            "top_dept": top[0],
            "top_dept_share": rnd(top[1] / int(m.sum()), 3),
            "depts": dict(sorted(depts.items(), key=lambda kv: -kv[1])),
            "category_pref": pref,
        })
    purity = sum(p["top_dept_share"] * p["size"] for p in out) / len(labels)
    return out, rnd(purity, 4)


def main():
    t_all = time.time()
    d = D.load_all("data")
    users = d["users"]
    R = D.build_matrix(d["inter"], len(users), len(d["items"]), drop_noise=True)
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)

    rows = []
    log_lines = []
    for k in KS:
        for seed in SEEDS:
            t0 = time.time()
            labels, centers, inertia = cluster.kmeans(X, k, seed=seed, n_init=N_INIT)
            sil = cluster.silhouette(X, labels)
            rows.append({"k": k, "seed": seed, "silhouette": rnd(sil),
                         "inertia": rnd(inertia, 3),
                         "n_init": N_INIT, "sec": round(time.time() - t0, 3)})
            log_lines.append(f"[kmeans] k={k:<2d} seed={seed:<3d} silhouette={sil:.4f} "
                             f"inertia={inertia:.3f} ({rows[-1]['sec']}s)")

    summary = []
    for k in KS:
        rs = [r for r in rows if r["k"] == k]
        sils = np.array([r["silhouette"] for r in rs])
        inerts = np.array([r["inertia"] for r in rs])
        best_i = int(np.argmax(sils))
        summary.append({
            "k": k,
            "silhouette_mean": rnd(sils.mean()),
            "silhouette_std": rnd(sils.std()),
            "silhouette_min": rnd(sils.min()),
            "silhouette_max": rnd(sils.max()),
            "best_seed": rs[best_i]["seed"],
            "inertia_mean": rnd(inerts.mean(), 3),
            "inertia_std": rnd(inerts.std(), 3),
            "inertia_min": rnd(inerts.min(), 3),
            "inertia_max": rnd(inerts.max(), 3),
        })
        log_lines.append(
            f"[summary] k={k:<2d} silhouette {summary[-1]['silhouette_mean']:.4f}±"
            f"{summary[-1]['silhouette_std']:.4f} [{summary[-1]['silhouette_min']:.4f}, "
            f"{summary[-1]['silhouette_max']:.4f}]  inertia {summary[-1]['inertia_mean']:.3f}±"
            f"{summary[-1]['inertia_std']:.3f}")

    # seed=42 的簇画像(与 ml/train.py 默认 seed 一致)
    cats = [it["category"] for it in d["items"]]
    overall_dept = {}
    for u in users:
        overall_dept[u["dept"]] = overall_dept.get(u["dept"], 0) + 1
    overall_dept = {k: rnd(v / len(users), 4) for k, v in
                    sorted(overall_dept.items(), key=lambda kv: -kv[1])}
    profiles = {}
    for k in KS:
        labels, _, _ = cluster.kmeans(X, k, seed=42, n_init=N_INIT)
        prof, purity = cluster_profiles(X, labels, users, R, cats)
        profiles[str(k)] = {"dept_purity": purity, "clusters": prof}
        log_lines.append(f"[profile] k={k:<2d} dept_purity={purity:.4f} " +
                         "; ".join(f"c{p['cluster']}:n={p['size']},inter={p['mean_interactions']},"
                                   f"top={p['top_dept']}({p['top_dept_share']}),"
                                   f"cat={list(p['category_pref'].items())[:2]}"
                                   for p in prof))

    best_by_mean = max(summary, key=lambda s: (s["silhouette_mean"], -s["k"]))
    best_single = max(rows, key=lambda r: r["silhouette"])
    k2 = next(s for s in summary if s["k"] == 2)
    k4 = next(s for s in summary if s["k"] == 4)
    negative_rows = [r for r in rows if r["silhouette"] < 0]

    os.makedirs("figures", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # ---------------- 图: 轮廓系数误差棒(左轴) + inertia 均值线(右轴) ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ks = [s["k"] for s in summary]
    sil_mean = [s["silhouette_mean"] for s in summary]
    sil_std = [s["silhouette_std"] for s in summary]
    inert_mean = [s["inertia_mean"] for s in summary]
    fig, ax1 = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    ax1.errorbar(ks, sil_mean, yerr=sil_std, fmt="o-", color="#1f77b4", capsize=4,
                 lw=1.8, ms=6, label="silhouette 均值±标准差")
    ax1.axhline(0, color="gray", lw=0.8, ls=":")
    ax1.set_xlabel("聚类数 k")
    ax1.set_ylabel("轮廓系数 silhouette", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_xticks(ks)
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(ks, inert_mean, "s--", color="#d62728", lw=1.4, ms=5,
             label="inertia 均值 (n_init=5)")
    ax2.set_ylabel("簇内平方和 inertia", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8, frameon=False)
    ax1.set_title(f"K-Means 多种子稳定性 (5 个种子 × {len(KS)} 个 k, n_init={N_INIT}, drop_noise=True)")
    fig.tight_layout()
    fig.savefig("figures/fig_kmeans_silhouette.png")
    plt.close(fig)

    obj = {
        "meta": {
            "script": "experiments/exp_kmeans.py",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(), "numpy": np.__version__,
            "elapsed_sec": None,
        },
        "protocol": {
            "features": "R=ml.data.build_matrix(drop_noise=True) (320×60), "
                        "X=R/(||R||_2+1e-9) 按行 L2 归一化(与 ml/train.py::run_cluster 一致)",
            "ks": KS, "seeds": SEEDS, "n_init": N_INIT, "iters": 100,
            "kmeans_impl": "ml.cluster.kmeans(X, k, seed, n_init=5) → 取 n_init 中 inertia 最小",
            "silhouette_impl": "ml.cluster.silhouette(X, labels), 欧氏距离",
            "n_users": int(len(users)), "R_nonzero": int(R.sum()),
        },
        "rows": rows,
        "summary": summary,
        "best_by_mean_silhouette": best_by_mean,
        "best_single_run": best_single,
        "negative_silhouette_runs": negative_rows,
        "overall_dept_share": overall_dept,
        "profiles_seed42": profiles,
    }

    # ---------------- MD ----------------
    L = ["# K-Means 聚类数 × 随机种子稳定性实验（reports/grid_kmeans.*）", "",
         f"- 脚本: `experiments/exp_kmeans.py`；生成时间: {obj['meta']['generated_at']}",
         f"- 特征: `R=build_matrix(drop_noise=True)`（{len(users)} 用户 × {len(d['items'])} 物品，非零 {int(R.sum())}），"
         "按行 L2 归一化；与 `ml/train.py::run_cluster` 同口径。",
         f"- 网格: k∈{KS} × seed∈{SEEDS}，每个 (k,seed) 用 `n_init={N_INIT}` 次重启取 inertia 最小；"
         "指标为 `ml.cluster.silhouette`（欧氏距离）。", "",
         "## 1. 每个 k 的均值±标准差", "",
         "| k | silhouette 均值 | 标准差 | 最小 | 最大 | 最优种子 | inertia 均值 | inertia 标准差 |",
         "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        L.append(f"| {s['k']} | {s['silhouette_mean']:.4f} | {s['silhouette_std']:.4f} | "
                 f"{s['silhouette_min']:.4f} | {s['silhouette_max']:.4f} | {s['best_seed']} | "
                 f"{s['inertia_mean']:.3f} | {s['inertia_std']:.3f} |")
    L += ["", f"## 2. 明细（共 {len(rows)} 次运行）", "",
          "| k | " + " | ".join(f"seed={s}" for s in SEEDS) + " |",
          "|---|" + "---|" * len(SEEDS)]
    for k in KS:
        cells = []
        for s in SEEDS:
            r = next(x for x in rows if x["k"] == k and x["seed"] == s)
            cells.append(f"{r['silhouette']:.4f} / {r['inertia']:.1f}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "（单元格为 silhouette / inertia）", "",
          f"- 按均值最优 k = **{best_by_mean['k']}**（{best_by_mean['silhouette_mean']:.4f} ± "
          f"{best_by_mean['silhouette_std']:.4f}）；单次最高为 k={best_single['k']}, "
          f"seed={best_single['seed']}（{best_single['silhouette']:.4f}）。",
          f"- 出现负轮廓系数的运行: " + ("无" if not negative_rows else
              ", ".join(f"k={r['k']}/seed={r['seed']}({r['silhouette']:.4f})" for r in negative_rows)),
          "", "## 3. seed=42 簇画像（解释用）", "",
          f"- 全体用户院系占比: " + "、".join(f"{k} {v * 100:.1f}%" for k, v in overall_dept.items()) +
          "（聚类若对应院系，簇内主导院系占比应显著高于该基准）。"]
    for k in KS:
        p = profiles[str(k)]
        L.append(f"- **k={k}** 院系纯度 {p['dept_purity']:.4f}: " + "；".join(
            f"簇{c['cluster']} n={c['size']} 平均交互 {c['mean_interactions']}"
            f"（{c['min_interactions']}–{c['max_interactions']}）主导 {c['top_dept']} {c['top_dept_share'] * 100:.1f}%"
            f"，类目偏好 " + "/".join(f"{a} {b * 100:.1f}%" for a, b in c["category_pref"].items())
            for c in p["clusters"]))
    L.append("")
    with open("reports/grid_kmeans.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    total = round(time.time() - t_all, 2)
    obj["meta"]["elapsed_sec"] = total
    with open("reports/grid_kmeans.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

    log = [f"[exp_kmeans] start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
           f"python={platform.python_version()} numpy={np.__version__}",
           f"[data] R shape={R.shape} nonzero={int(R.sum())} ks={KS} seeds={SEEDS} n_init={N_INIT}"]
    log += log_lines
    log.append(f"[best] by_mean k={best_by_mean['k']} silhouette={best_by_mean['silhouette_mean']:.4f}±"
               f"{best_by_mean['silhouette_std']:.4f}; best_single k={best_single['k']} "
               f"seed={best_single['seed']} silhouette={best_single['silhouette']:.4f}")
    log.append("[output] reports/grid_kmeans.json/.md figures/fig_kmeans_silhouette.png")
    log.append(f"[done] elapsed={total}s")
    with open("logs/02b_kmeans_grid.log", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
