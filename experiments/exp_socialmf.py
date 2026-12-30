"""S5 实验: SocialMF 复现 / 诊断 / alpha 扫描 / 冷启动改进方案对比.

用法: ./.venv/Scripts/python.exe experiments/exp_socialmf.py
输出:
  reports/socialmf_compare.json / .md
  logs/03_socialmf.log
  figures/fig_socialmf_cold.png

协议 (与 ml/train.py::run_recommend 一致, 仅多跑对照):
  - R = ml.data.build_matrix(drop_noise=True) 320×60; 按用户 8:2 留出 (_leave_out, seed=42)
  - W = 社交关系对称加权矩阵 (data.social_edges)
  - epochs=40, k=16, lr=0.01, lam=0.05, seed=42
  - 冷用户 = 训练集交互数 < 3 的用户 (26 人)
  - 邻居向量平均距离 = 对每个冷用户取其社交邻居 j (W_ij>0), 计算 ||p_i - p_j||
    的算术平均, 再对 26 个冷用户取平均 (同时记录按 W_ij 加权的版本)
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
K = 16
LR = 0.01
LAM = 0.05
SEED = 42
MIN_INTER = 3
ALPHAS = [0.2, 0.6, 1.0, 2.0]
GAMMAS = [0.3, 1.0, 3.0, 10.0]


class SocialMFSignBug(RC.SocialMF):
    """复刻修正前(B4)的错误实现: 社交项写成 `+= lr*alpha*diff` 且不除度 D_i.

    仅用于诊断对照(量化「符号写反 + 不归一化」对指标的破坏), 生产代码不再使用。
    """

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        Dg = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if Dg[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff
        return self


def rnd(x, n=4):
    return round(float(x), n)


def metrics_for(S, Rtr, Rte):
    p10 = RC.precision_at_k(Rtr, Rte, S, 10)
    r10 = RC.recall_at_k(Rtr, Rte, S, 10)
    cp, nc = RC.cold_start_users(Rtr, Rte, S, 10, MIN_INTER)
    hits = int(round(cp * nc * 10))
    return {"p@10": rnd(p10), "r@10": rnd(r10), "cold_p@10": rnd(cp),
            "cold_hits": hits, "cold_users": int(nc)}


def neighbor_distance(P, W, cold):
    """冷用户与社交邻居的向量平均欧氏距离 (等权 / 按 W_ij 加权)."""
    Dg = W.sum(axis=1)
    unweighted, weighted = [], []
    for i in cold:
        if Dg[i] <= 0:
            continue
        d = np.linalg.norm(P[i] - P, axis=1)
        nbrs = W[i] > 0
        if nbrs.any():
            unweighted.append(float(d[nbrs].mean()))
        weighted.append(float((W[i] * d).sum() / Dg[i]))
    return (rnd(np.mean(unweighted)) if unweighted else None,
            rnd(np.mean(weighted)) if weighted else None)


def main():
    t_all = time.time()
    os.makedirs("reports", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    log = [f"[exp_socialmf] start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
           f"python={platform.python_version()} numpy={np.__version__}"]

    d = D.load_all("data")
    users, items = d["users"], d["items"]
    n_users, n_items = len(users), len(items)
    R = D.build_matrix(d["inter"], n_users, n_items, drop_noise=True)
    Rtr, Rte = _leave_out(R, ratio=0.2, seed=SEED)
    W = np.zeros((n_users, n_users), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_users):
        W[a, b] = W[b, a] = w
    train_inter = (Rtr > 0).sum(axis=1)
    cold = np.where(train_inter < MIN_INTER)[0]
    n_cold = int(len(cold))
    hist = {}
    for c in train_inter[cold]:
        hist[int(c)] = hist.get(int(c), 0) + 1
    log.append(f"[data] R shape={R.shape} nonzero={int(R.sum())} "
               f"Rtr nonzero={int(Rtr.sum())} Rte nonzero={int(Rte.sum())} "
               f"cold(users with train<{MIN_INTER})={n_cold} hist={dict(sorted(hist.items()))} "
               f"cold_social_deg range=({W.sum(axis=1)[cold].min():.3f}, {W.sum(axis=1)[cold].max():.3f})")

    # ---------------- 模型拟合缓存 ----------------
    fit_cache = {}

    def fit_smf(alpha, cold_protect, buggy=False):
        key = (float(alpha), bool(cold_protect), bool(buggy))
        if key in fit_cache:
            return fit_cache[key]
        t0 = time.time()
        if buggy:
            m = SocialMFSignBug(k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=alpha, seed=SEED)
        else:
            m = RC.SocialMF(k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=alpha,
                            beta=5.0, seed=SEED, cold_protect=cold_protect)
        m.fit(Rtr, W)
        S = m.score(Rtr)
        dist_u, dist_w = neighbor_distance(m.P_, W, cold)
        res = {"S": S, "P": m.P_.copy(), "dist_u": dist_u, "dist_w": dist_w,
               "sec": round(time.time() - t0, 2)}
        fit_cache[key] = res
        log.append(f"[fit] SocialMF alpha={alpha} cold_protect={cold_protect} buggy={buggy} "
                   f"sec={res['sec']} cold_neighbor_dist(equal/weighted)={dist_u}/{dist_w}")
        return res

    # ================= 表 A: 复现与诊断 =================
    t0 = time.time()
    pop = RC.Popularity().fit(Rtr)
    S_pop = pop.score(Rtr)
    m_item = RC.ItemKNN(topk=30).fit(Rtr)
    S_item = m_item.score(Rtr)
    t_item = round(time.time() - t0, 2)
    t0 = time.time()
    m_mf = RC.MF(k=K, epochs=EPOCHS, lr=LR, lam=LAM, seed=SEED).fit(Rtr)
    S_mf = m_mf.score(Rtr)
    t_mf = round(time.time() - t0, 2)
    dist_mf_u, dist_mf_w = neighbor_distance(m_mf.P_, W, cold)

    sm_fixed = fit_smf(0.6, False)
    sm_protect = fit_smf(0.6, True)
    sm_bug = fit_smf(0.6, False, buggy=True)

    table_a = [
        {"key": "popularity", "label": "Popularity(热门基线)", **metrics_for(S_pop, Rtr, Rte),
         "neighbor_dist_mean": None, "neighbor_dist_weighted": None, "sec": t_item,
         "note": "按训练集物品交互数降序推荐, 无个性化"},
        {"key": "itemknn", "label": "ItemKNN(topk=30)", **metrics_for(S_item, Rtr, Rte),
         "neighbor_dist_mean": None, "neighbor_dist_weighted": None, "sec": t_item,
         "note": "物品余弦相似度协同过滤, 强基线"},
        {"key": "mf", "label": "MF(k=16, epochs=40)", **metrics_for(S_mf, Rtr, Rte),
         "neighbor_dist_mean": dist_mf_u, "neighbor_dist_weighted": dist_mf_w, "sec": t_mf,
         "note": "无社交正则, 冷用户向量基本停在随机初始化附近"},
        {"key": "socialmf_fixed", "label": "SocialMF 修正版(alpha=0.6, 无冷保护)",
         **metrics_for(sm_fixed["S"], Rtr, Rte),
         "neighbor_dist_mean": sm_fixed["dist_u"], "neighbor_dist_weighted": sm_fixed["dist_w"],
         "sec": sm_fixed["sec"],
         "note": "B4 修正后: P_i -= lr*alpha_i*diff, diff 按度 D_i 归一化"},
        {"key": "socialmf_fixed_protect", "label": "SocialMF 修正版+冷保护(alpha=0.6, beta=5)",
         **metrics_for(sm_protect["S"], Rtr, Rte),
         "neighbor_dist_mean": sm_protect["dist_u"], "neighbor_dist_weighted": sm_protect["dist_w"],
         "sec": sm_protect["sec"],
         "note": "ml/train.py 现行默认口径, 应与 reports/recommend.json 的 socialmf 一致"},
        {"key": "socialmf_signbug", "label": "SocialMF 符号错误复刻版(108935a, alpha=0.6)",
         **metrics_for(sm_bug["S"], Rtr, Rte),
         "neighbor_dist_mean": sm_bug["dist_u"], "neighbor_dist_weighted": sm_bug["dist_w"],
         "sec": sm_bug["sec"],
         "note": "仅诊断用: P_i += lr*alpha*diff 且 diff 不除度 → 梯度上升, 把好友向量推离"},
    ]
    rec_path = "reports/recommend.json"
    reconcile = None
    if os.path.exists(rec_path):
        with open(rec_path, encoding="utf-8") as f:
            rec = json.load(f)
        cur = next(r for r in table_a if r["key"] == "socialmf_fixed_protect")
        ref = rec.get("socialmf", {})
        reconcile = {
            "reference_file": "reports/recommend.json#socialmf",
            "reference": {k: ref.get(k) for k in ("p@10", "r@10", "cold_p@10", "cold_users")},
            "matches_after_fix": all(abs(cur[k] - ref[k]) < 1e-6
                                     for k in ("p@10", "r@10", "cold_p@10"))
            and cur["cold_users"] == ref["cold_users"],
        }
        log.append(f"[reconcile] socialmf_fixed_protect vs reports/recommend.json: {reconcile}")

    for r in table_a:
        log.append(f"[tableA] {r['key']:<26s} P@10={r['p@10']:.4f} R@10={r['r@10']:.4f} "
                   f"coldP@10={r['cold_p@10']:.4f}({r['cold_hits']}/{r['cold_users'] * 10}) "
                   f"ndist={r['neighbor_dist_mean']} sec={r['sec']}")

    # ================= 表 B: alpha 扫描 =================
    table_b = []
    for alpha in ALPHAS:
        for protect in (False, True):
            res = fit_smf(alpha, protect)
            mt = metrics_for(res["S"], Rtr, Rte)
            row = {"alpha": alpha, "cold_protect": protect, **mt,
                   "neighbor_dist_mean": res["dist_u"], "neighbor_dist_weighted": res["dist_w"],
                   "sec": res["sec"]}
            table_b.append(row)
            log.append(f"[tableB] alpha={alpha:<4} cold_protect={str(protect):<5} "
                       f"P@10={row['p@10']:.4f} R@10={row['r@10']:.4f} "
                       f"coldP@10={row['cold_p@10']:.4f}({row['cold_hits']}/{row['cold_users'] * 10}) "
                       f"ndist={row['neighbor_dist_mean']}")

    # ================= 表 C: 改进方案 =================
    # 基线 1: train.py 现行默认 (alpha=0.6, cold_protect=True)
    base_default_key = (0.6, True, False)
    # 基线 2: 表 B 中整体 P@10 最高者 (并列取 cold P@10 高者, 再取 alpha 小者)
    best_b = max(table_b, key=lambda r: (r["p@10"], r["cold_p@10"], -r["alpha"], not r["cold_protect"]))
    base_best = {"alpha": best_b["alpha"], "cold_protect": best_b["cold_protect"],
                 "p@10": best_b["p@10"], "r@10": best_b["r@10"],
                 "cold_p@10": best_b["cold_p@10"], "cold_hits": best_b["cold_hits"]}

    soc_signal = np.asarray(W, dtype=np.float64) @ np.asarray(Rtr, dtype=np.float64)
    table_c = []
    for base_name, base_key, base_info in [
        ("socialmf_default", base_default_key,
         {"alpha": 0.6, "cold_protect": True}),
        ("socialmf_best_alpha", (best_b["alpha"], best_b["cold_protect"], False),
         {"alpha": best_b["alpha"], "cold_protect": best_b["cold_protect"]}),
    ]:
        base_res = fit_smf(*base_key)
        for gamma in GAMMAS:
            S_bl = RC.blend_cold_start(base_res["S"], Rtr, W, min_inter=MIN_INTER, gamma=gamma)
            mt = metrics_for(S_bl, Rtr, Rte)
            table_c.append({
                "key": f"{base_name}_blend_g{gamma}", "kind": "blend",
                "base": base_name, "gamma": gamma,
                "base_config": base_info,
                **mt,
                "neighbor_dist_mean": base_res["dist_u"],
                "neighbor_dist_weighted": base_res["dist_w"],
                "note": f"冷用户行 = z(S)+{gamma}*z(W@R), 非冷用户不变",
            })
            log.append(f"[tableC] {base_name} blend gamma={gamma:<4} "
                       f"P@10={mt['p@10']:.4f} R@10={mt['r@10']:.4f} "
                       f"coldP@10={mt['cold_p@10']:.4f}({mt['cold_hits']}/{mt['cold_users'] * 10})")

    # 仅好友交互信号 W@R 替换冷用户行 (非冷用户保持 base_best 分数; 冷用户结论与基线无关)
    base_res_best = fit_smf(best_b["alpha"], best_b["cold_protect"], False)
    S_soc = np.array(base_res_best["S"], dtype=np.float64, copy=True)
    S_soc[cold] = soc_signal[cold]
    mt_soc = metrics_for(S_soc, Rtr, Rte)
    table_c.append({
        "key": "soc_only_cold", "kind": "soc_only", "base": "socialmf_best_alpha",
        "gamma": None, "base_config": {"alpha": best_b["alpha"], "cold_protect": best_b["cold_protect"]},
        **mt_soc, "neighbor_dist_mean": base_res_best["dist_u"],
        "neighbor_dist_weighted": base_res_best["dist_w"],
        "note": "冷用户直接按 (W@R)[i] 排序 (无模型分数项), 非冷用户保持 SocialMF 分数",
    })
    log.append(f"[tableC] soc_only_cold P@10={mt_soc['p@10']:.4f} R@10={mt_soc['r@10']:.4f} "
               f"coldP@10={mt_soc['cold_p@10']:.4f}({mt_soc['cold_hits']}/{mt_soc['cold_users'] * 10})")

    # ItemKNN 参照 (与表 A 同一 S_item)
    mt_knn = metrics_for(S_item, Rtr, Rte)
    table_c.append({
        "key": "itemknn_ref", "kind": "reference", "base": None, "gamma": None,
        "base_config": None, **mt_knn,
        "neighbor_dist_mean": None, "neighbor_dist_weighted": None,
        "note": "强基线参照: 仅冷用户改用 ItemKNN 分数即可达到的冷启动水平",
    })
    # 另给: 仅冷用户换成 ItemKNN 整行 (混合: 非冷 SocialMF, 冷 ItemKNN)
    S_hyb = np.array(base_res_best["S"], dtype=np.float64, copy=True)
    S_hyb[cold] = np.asarray(S_item, dtype=np.float64)[cold]
    mt_hyb = metrics_for(S_hyb, Rtr, Rte)
    table_c.append({
        "key": "cold_switch_itemknn", "kind": "hybrid", "base": "socialmf_best_alpha",
        "gamma": None, "base_config": {"alpha": best_b["alpha"], "cold_protect": best_b["cold_protect"]},
        **mt_hyb, "neighbor_dist_mean": None, "neighbor_dist_weighted": None,
        "note": "对照: 非冷用户用 SocialMF, 冷用户整行换成 ItemKNN(说明简单切换基线对冷启动的上限)",
    })
    log.append(f"[tableC] cold_switch_itemknn P@10={mt_hyb['p@10']:.4f} R@10={mt_hyb['r@10']:.4f} "
               f"coldP@10={mt_hyb['cold_p@10']:.4f}({mt_hyb['cold_hits']}/{mt_hyb['cold_users'] * 10})")

    # ================= 图 =================
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    a = {r["key"]: r for r in table_a}
    c = {r["key"]: r for r in table_c}
    default_blend = {r["gamma"]: r for r in table_c
                     if r["kind"] == "blend" and r["base"] == "socialmf_default"}
    best_blend = {r["gamma"]: r for r in table_c
                  if r["kind"] == "blend" and r["base"] == "socialmf_best_alpha"}

    bars = [
        ("Popularity", a["popularity"]["cold_p@10"], a["popularity"]["cold_hits"]),
        ("ItemKNN", a["itemknn"]["cold_p@10"], a["itemknn"]["cold_hits"]),
        ("MF", a["mf"]["cold_p@10"], a["mf"]["cold_hits"]),
        ("SocialMF修正", a["socialmf_fixed"]["cold_p@10"], a["socialmf_fixed"]["cold_hits"]),
        ("SocialMF符号错误", a["socialmf_signbug"]["cold_p@10"], a["socialmf_signbug"]["cold_hits"]),
        ("SocialMF+冷保护", a["socialmf_fixed_protect"]["cold_p@10"],
         a["socialmf_fixed_protect"]["cold_hits"]),
        ("blend γ=0.3", default_blend[0.3]["cold_p@10"], default_blend[0.3]["cold_hits"]),
        ("blend γ=1", default_blend[1.0]["cold_p@10"], default_blend[1.0]["cold_hits"]),
        ("blend γ=3", default_blend[3.0]["cold_p@10"], default_blend[3.0]["cold_hits"]),
        ("blend γ=10", default_blend[10.0]["cold_p@10"], default_blend[10.0]["cold_hits"]),
        ("仅好友信号W@R", c["soc_only_cold"]["cold_p@10"], c["soc_only_cold"]["cold_hits"]),
        ("冷用户换ItemKNN", c["cold_switch_itemknn"]["cold_p@10"],
         c["cold_switch_itemknn"]["cold_hits"]),
    ]
    labels = [b[0] for b in bars]
    vals = [b[1] for b in bars]
    hits = [b[2] for b in bars]
    best_idx = int(np.argmax(vals))
    colors = ["#d62728" if i == best_idx else "#4c78a8" for i in range(len(bars))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150,
                                   gridspec_kw={"width_ratios": [1.65, 1.0]})
    x = np.arange(len(bars))
    ax1.bar(x, vals, color=colors, width=0.68)
    for xi, v, h in zip(x, vals, hits):
        ax1.text(xi, v + 0.0008, f"{v:.4f}\n({h}/260)", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    ax1.set_ylabel("冷启动用户 P@10（26 人 × 10 位）")
    ax1.set_ylim(0, max(vals) * 1.28 + 0.002)
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_title("(a) 冷启动 P@10 对比（drop_noise=True, 留出 seed=42）", fontsize=10)

    dist_rows = [
        ("MF", a["mf"]["neighbor_dist_mean"]),
        ("SocialMF修正", a["socialmf_fixed"]["neighbor_dist_mean"]),
        ("SocialMF符号错误", a["socialmf_signbug"]["neighbor_dist_mean"]),
        ("SocialMF+冷保护", a["socialmf_fixed_protect"]["neighbor_dist_mean"]),
    ]
    dx = np.arange(len(dist_rows))
    dv = [r[1] for r in dist_rows]
    ax2.bar(dx, dv, color=["#4c78a8", "#54a24b", "#d62728", "#f58518"], width=0.6)
    for xi, v in zip(dx, dv):
        ax2.text(xi, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(dx)
    ax2.set_xticklabels([r[0] for r in dist_rows], rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("冷用户与社交邻居向量的平均欧氏距离")
    ax2.set_ylim(0, max(dv) * 1.22)
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_title("(b) 冷用户 P_i 与邻居向量平均距离（等权）", fontsize=10)
    fig.tight_layout()
    fig.savefig("figures/fig_socialmf_cold.png")
    plt.close(fig)

    # ================= 汇总结论 (由实测数字生成) =================
    impl_rows = [r for r in table_c if r["kind"] != "reference"]
    best_c_impl = max(impl_rows, key=lambda r: (r["p@10"], r["cold_p@10"]))
    best_cold_impl = max(impl_rows, key=lambda r: (r["cold_p@10"], r["p@10"]))
    best_cold_overall = max(table_c, key=lambda r: (r["cold_p@10"], r["p@10"]))
    best_cold_blend = max([r for r in table_c if r["kind"] == "blend"],
                          key=lambda r: (r["cold_p@10"], r["p@10"]))
    conclusions = {
        "sign_bug_effect": {
            "fixed_no_protect_p@10": a["socialmf_fixed"]["p@10"],
            "buggy_p@10": a["socialmf_signbug"]["p@10"],
            "mf_p@10": a["mf"]["p@10"],
            "fixed_dist": a["socialmf_fixed"]["neighbor_dist_mean"],
            "buggy_dist": a["socialmf_signbug"]["neighbor_dist_mean"],
            "mf_dist": a["mf"]["neighbor_dist_mean"],
        },
        "cold_protect_effect": {
            "no_protect_cold_p@10": a["socialmf_fixed"]["cold_p@10"],
            "protect_cold_p@10": a["socialmf_fixed_protect"]["cold_p@10"],
            "no_protect_dist": a["socialmf_fixed"]["neighbor_dist_mean"],
            "protect_dist": a["socialmf_fixed_protect"]["neighbor_dist_mean"],
        },
        "best_alpha_overall": base_best,
        "best_cold_impl_in_c": best_cold_impl,
        "best_cold_overall_incl_ref": best_cold_overall,
        "best_cold_blend": best_cold_blend,
        "best_overall_impl_in_c": best_c_impl,
        "soc_only_cold": mt_soc,
        "cold_switch_itemknn": mt_hyb,
    }

    obj = {
        "meta": {
            "script": "experiments/exp_socialmf.py",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(), "numpy": np.__version__,
            "elapsed_sec": None,
        },
        "protocol": {
            "data": "data/*.csv, R=ml.data.build_matrix(drop_noise=True) 320×60",
            "split": "_leave_out(R, ratio=0.2, seed=42) (ml/train.py)",
            "epochs": EPOCHS, "k": K, "lr": LR, "lam": LAM, "seed": SEED,
            "social_protect_beta": 5.0,
            "cold_definition": f"训练集交互数 < {MIN_INTER} 的用户",
            "cold_users": n_cold,
            "cold_train_inter_hist": {str(k): v for k, v in sorted(hist.items())},
            "neighbor_distance": "对每个冷用户取其社交邻居 j(W_ij>0), 计算 ||p_i-p_j|| 的算术平均, "
                                 "再对冷用户取平均; weighted 版本按 W_ij 加权",
            "blend_cold_start": "ml.recommend.blend_cold_start: 冷用户行 = z(S[i]) + gamma*z((W@Rtr)[i]), "
                                "非冷用户行不变",
            "alpha_scan": {"alphas": ALPHAS, "cold_protect": [False, True]},
            "gammas": GAMMAS,
        },
        "reconcile_recommend_json": reconcile,
        "table_a_reproduce": table_a,
        "table_b_alpha_scan": table_b,
        "table_c_improve": {
            "base_default": {"alpha": 0.6, "cold_protect": True},
            "base_best": base_best,
            "rows": table_c,
        },
        "conclusions": conclusions,
    }

    # ---------------- MD ----------------
    L = ["# SocialMF 复现 / 诊断 / alpha 扫描 / 冷启动改进对比（reports/socialmf_compare.*）", "",
         f"- 脚本: `experiments/exp_socialmf.py`；生成时间: {obj['meta']['generated_at']}",
         f"- 口径: `R=build_matrix(drop_noise=True)`（{n_users} 用户 × {n_items} 物品，非零 {int(R.sum())}）；"
         f"`_leave_out(ratio=0.2, seed={SEED})`；epochs={EPOCHS}, k={K}, lr={LR}, lam={LAM}, seed={SEED}；"
         f"与 `ml/train.py::run_recommend` 一致。",
         f"- 冷用户定义: 训练集交互数 < {MIN_INTER} 共 **{n_cold}** 人"
         f"（训练交互数分布 {dict(sorted(hist.items()))}）。冷启动 P@10 分母 = {n_cold}×10 = {n_cold * 10} 个位置。",
         "- 邻居向量平均距离: 对每个冷用户取其社交邻居（W_ij>0），计算 ‖p_i−p_j‖ 的算术平均，再对 26 人平均；"
         "括号内为按 W_ij 加权版本。", ""]
    if reconcile:
        rf = reconcile["reference"]
        L += [f"- 与 `reports/recommend.json#socialmf` 对账: 修正版+冷保护（alpha=0.6, beta=5）实测 "
              f"P@10={a['socialmf_fixed_protect']['p@10']} / R@10={a['socialmf_fixed_protect']['r@10']} / "
              f"cold P@10={a['socialmf_fixed_protect']['cold_p@10']}（冷用户 {a['socialmf_fixed_protect']['cold_users']} 人），"
              f"与 `reports/recommend.json` 记录的 P@10={rf['p@10']} / R@10={rf['r@10']} / "
              f"cold P@10={rf['cold_p@10']}（冷用户 {rf['cold_users']} 人）逐项一致: "
              f"**{'是' if reconcile['matches_after_fix'] else '否'}**。", ""]

    L += ["## 表 A · 复现与诊断（alpha=0.6 固定，除 MF 外均含社交项）", "",
          "| 模型 | 配置/说明 | P@10 | R@10 | 冷启动 P@10（命中/260） | 冷用户邻居距离（等权 / 加权） | 耗时(s) |",
          "|---|---|---|---|---|---|---|"]
    for r in table_a:
        dist = "—" if r["neighbor_dist_mean"] is None else \
            f"{r['neighbor_dist_mean']:.4f} / {r['neighbor_dist_weighted']:.4f}"
        L.append(f"| {r['label']} | {r['note']} | {r['p@10']:.4f} | {r['r@10']:.4f} | "
                 f"{r['cold_p@10']:.4f}（{r['cold_hits']}/{r['cold_users'] * 10}） | {dist} | {r['sec']} |")

    L += ["", "## 表 B · alpha 扫描（cold_protect ∈ {False, True}）", "",
          "| alpha | cold_protect | P@10 | R@10 | 冷启动 P@10（命中/260） | 冷用户邻居距离（等权 / 加权） | 耗时(s) |",
          "|---|---|---|---|---|---|---|"]
    for r in table_b:
        L.append(f"| {r['alpha']} | {str(r['cold_protect'])} | {r['p@10']:.4f} | {r['r@10']:.4f} | "
                 f"{r['cold_p@10']:.4f}（{r['cold_hits']}/{r['cold_users'] * 10}） | "
                 f"{r['neighbor_dist_mean']:.4f} / {r['neighbor_dist_weighted']:.4f} | {r['sec']} |")

    bb = base_best
    L += ["", "## 表 C · 冷启动改进方案（`blend_cold_start`，仅改冷用户行）", "",
          f"- 基线 1 `socialmf_default`: SocialMF(alpha=0.6, cold_protect=True)，即 `ml/train.py` 现行默认"
          f"（P@10={a['socialmf_fixed_protect']['p@10']:.4f}，冷启动 P@10={a['socialmf_fixed_protect']['cold_p@10']:.4f}）。",
          f"- 基线 2 `socialmf_best_alpha`: 表 B 中整体 P@10 最高的一组 = SocialMF(alpha={bb['alpha']}, "
          f"cold_protect={bb['cold_protect']})（P@10={bb['p@10']:.4f}，R@10={bb['r@10']:.4f}，"
          f"冷启动 P@10={bb['cold_p@10']:.4f}）。", "",
          "| 方案 | 基线 | gamma | P@10 | R@10 | 冷启动 P@10（命中/260） | 说明 |",
          "|---|---|---|---|---|---|---|"]
    for r in table_c:
        g = "—" if r["gamma"] is None else str(r["gamma"])
        L.append(f"| {r['key']} | {r['base'] or '—'} | {g} | {r['p@10']:.4f} | {r['r@10']:.4f} | "
                 f"{r['cold_p@10']:.4f}（{r['cold_hits']}/{r['cold_users'] * 10}） | {r['note']} |")

    L += ["", "## 结论摘要（数字均由本脚本实测）", "",
          f"1. **符号错误复刻版的破坏**：修正版（无保护）P@10={a['socialmf_fixed']['p@10']:.4f}，"
          f"符号错误版仅 {a['socialmf_signbug']['p@10']:.4f}（MF={a['mf']['p@10']:.4f}）；"
          f"冷用户邻居距离：MF {a['mf']['neighbor_dist_mean']:.4f}，修正版 {a['socialmf_fixed']['neighbor_dist_mean']:.4f}，"
          f"符号错误版 {a['socialmf_signbug']['neighbor_dist_mean']:.4f}。符号写反 + 不除度把好友向量推离而不是拉近，"
          f"社交正则从「约束」变成「噪声」。",
          f"2. **冷保护的效果**：alpha=0.6 时无保护冷用户距离 {a['socialmf_fixed']['neighbor_dist_mean']:.4f}、"
          f"冷启动 P@10={a['socialmf_fixed']['cold_p@10']:.4f}；加冷保护后距离 {a['socialmf_fixed_protect']['neighbor_dist_mean']:.4f}、"
          f"冷启动 P@10={a['socialmf_fixed_protect']['cold_p@10']:.4f}。保护让冷用户不被好友向量过度拉走，但对其排序质量帮助有限。",
          f"3. **alpha 扫描**：整体 P@10 最高为 alpha={bb['alpha']}, cold_protect={bb['cold_protect']} "
          f"→ P@10={bb['p@10']:.4f}（相对 alpha=0.6 无保护的 {a['socialmf_fixed']['p@10']:.4f}）。",
          f"4. **改进方案**：表 C 的改进方案（不含 ItemKNN 参照行）中，冷启动 P@10 最高的是 `{best_cold_impl['key']}`"
          f"（{best_cold_impl['cold_p@10']:.4f}，{best_cold_impl['cold_hits']}/260，整体 P@10={best_cold_impl['p@10']:.4f}）；"
          f"blend 方案中冷启动 P@10 最高为 `{best_cold_blend['key']}`（{best_cold_blend['cold_p@10']:.4f}，"
          f"{best_cold_blend['cold_hits']}/260，整体 P@10={best_cold_blend['p@10']:.4f}）；"
          f"仅好友信号 W@R 的冷启动 P@10={mt_soc['cold_p@10']:.4f}（{mt_soc['cold_hits']}/260）；"
          f"冷用户整行换 ItemKNN 为 {mt_hyb['cold_p@10']:.4f}（{mt_hyb['cold_hits']}/260）；"
          f"ItemKNN 全量参照 {mt_knn['cold_p@10']:.4f}（{mt_knn['cold_hits']}/260）。"
          f"含参照行时冷启动最高为 `{best_cold_overall['key']}`（{best_cold_overall['cold_p@10']:.4f}）。",
          f"5. **整体最优**：表 C 改进方案（不含参照行）中整体 P@10 最高为 `{best_c_impl['key']}`"
          f"（P@10={best_c_impl['p@10']:.4f}，R@10={best_c_impl['r@10']:.4f}，冷启动 P@10={best_c_impl['cold_p@10']:.4f}）。"
          f"说明冷用户还有较大提升空间，但样本只有 {n_cold} 人×10 位，1 条命中即差 0.0038，结论需谨慎看待。", ""]
    with open("reports/socialmf_compare.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    total = round(time.time() - t_all, 2)
    obj["meta"]["elapsed_sec"] = total
    with open("reports/socialmf_compare.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

    log.append(f"[best] alpha_overall={bb['alpha']}/{bb['cold_protect']} P@10={bb['p@10']:.4f}; "
               f"best_cold_impl_in_C={best_cold_impl['key']} coldP@10={best_cold_impl['cold_p@10']:.4f}; "
               f"best_blend={best_cold_blend['key']} coldP@10={best_cold_blend['cold_p@10']:.4f}")
    log.append("[output] reports/socialmf_compare.json/.md figures/fig_socialmf_cold.png")
    log.append(f"[done] elapsed={total}s")
    with open("logs/03_socialmf.log", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
