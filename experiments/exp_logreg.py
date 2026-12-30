"""S4 超参数实验 ①: 逻辑回归 (lr × l2) 网格搜索 + 验证集收敛曲线.

用法: ./.venv/Scripts/python.exe experiments/exp_logreg.py
输出:
  reports/grid_logreg.json / .md   25 组 (lr × l2) 的 val/test 指标、最终 loss 与训练历史
  logs/02_logreg_grid.log          表格文本日志
  figures/fig_logreg_convergence.png  固定最优 lr、按 l2 分组的 val loss 收敛曲线
  figures/fig_logreg_grid.png         val macro-F1 热力图 (lr × l2)

协议:
  - 分层切分 train/val/test = 60/20/20 (np.random.default_rng(42), 按标签分层)
  - 特征: ml.data.build_text_matrix 仅在训练集上建词表(单字+bigram), val/test 只做变换
  - 网格: lr ∈ {0.05,0.1,0.2,0.5,1.0} × l2 ∈ {0.001,0.01,0.05,0.1,0.3}, epochs=400
  - 选参只看验证集 val macro-F1 (测试集仅作最终报告, 不参与选参)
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
import supervised as SV  # noqa: E402
from train import metrics  # noqa: E402

LRS = [0.05, 0.1, 0.2, 0.5, 1.0]
L2S = [0.001, 0.01, 0.05, 0.1, 0.3]
EPOCHS = 400
SEED = 42


def rnd(x, n=4):
    return round(float(x), n)


def stratified_split(texts, ratios=(0.6, 0.2, 0.2), seed=42):
    """按标签分层切分, 返回 (train_idx, val_idx, test_idx), 各类别比例 60/20/20."""
    rng = np.random.default_rng(seed)
    by_label = {}
    for i, t in enumerate(texts):
        by_label.setdefault(t["label"], []).append(i)
    tr, va, te = [], [], []
    for lab in sorted(by_label):
        pool = np.array(by_label[lab])
        pool = pool[rng.permutation(len(pool))]
        n = len(pool)
        n_tr = int(round(n * ratios[0]))
        n_va = int(round(n * ratios[1]))
        tr += [int(i) for i in pool[:n_tr]]
        va += [int(i) for i in pool[n_tr:n_tr + n_va]]
        te += [int(i) for i in pool[n_tr + n_va:]]
    return tr, va, te


def _onehot(y, n_cls):
    Y = np.zeros((len(y), n_cls))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def _loss(model, X, y, l2):
    """与 LogisticRegression.fit 内一致的损失: 交叉熵 + 0.5*l2*||w||^2."""
    P = model.predict_proba(X)
    Y = _onehot(y, model.n_cls_)
    ce = float(-(Y * np.log(P + 1e-12)).sum(axis=1).mean())
    return ce + 0.5 * l2 * float((model.w_ ** 2).sum())


class LogRegValTracker(SV.LogisticRegression):
    """在 ml.supervised.LogisticRegression 的训练循环上, 每 10 epoch 额外记录 val loss/acc.

    优化步骤/损失定义与基类完全一致, 只增加验证集观测, 便于画收敛曲线。
    """

    def fit(self, X, y, X_val=None, y_val=None):
        self.n_cls_ = int(y.max()) + 1
        n, d = X.shape
        self.w_ = np.zeros((d, self.n_cls_))
        self.b_ = np.zeros(self.n_cls_)
        Y = _onehot(y, self.n_cls_)
        Yv = _onehot(y_val, self.n_cls_) if X_val is not None else None
        self.history_ = []
        for ep in range(1, self.epochs + 1):
            Z = X @ self.w_ + self.b_
            P = SV._softmax(Z)
            err = P - Y
            self.w_ -= self.lr * (X.T @ err / n + self.l2 * self.w_)
            self.b_ -= self.lr * err.mean(axis=0)
            if ep == 1 or ep % 10 == 0 or ep == self.epochs:
                ce = float(-(Y * np.log(P + 1e-12)).sum(axis=1).mean())
                loss = ce + 0.5 * self.l2 * float((self.w_ ** 2).sum())
                acc = float((P.argmax(axis=1) == y).mean())
                rec = {"epoch": ep, "loss": round(loss, 6), "train_acc": round(acc, 4)}
                if X_val is not None:
                    Pv = SV._softmax(X_val @ self.w_ + self.b_)
                    vce = float(-(Yv * np.log(Pv + 1e-12)).sum(axis=1).mean())
                    rec["val_loss"] = round(vce + 0.5 * self.l2 * float((self.w_ ** 2).sum()), 6)
                    rec["val_acc"] = round(float((Pv.argmax(axis=1) == y_val).mean()), 4)
                self.history_.append(rec)
        return self


def plot_convergence(best, results, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    rows = [r for r in results if r["lr"] == best["lr"]]
    rows.sort(key=lambda r: r["l2"])
    cmap = plt.get_cmap("viridis")
    for i, r in enumerate(rows):
        ep = [h["epoch"] for h in r["history"]]
        vl = [h["val_loss"] for h in r["history"]]
        is_best = (r["l2"] == best["l2"])
        ax.plot(ep, vl, marker="o", ms=2.5, lw=2.4 if is_best else 1.2,
                color="#d62728" if is_best else cmap(i / max(1, len(rows) - 1)),
                label=f"l2={r['l2']} (val F1={r['val_macro_f1']:.4f})"
                      + (" ★" if is_best else ""))
    ax.set_xlabel("epoch")
    ax.set_ylabel("验证集损失 (交叉熵 + 0.5·l2·||w||²)")
    ax.set_title(f"逻辑回归验证集损失收敛曲线 (lr={best['lr']}, epochs={EPOCHS}, 分层 60/20/20)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_heatmap(results, best, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    M = np.zeros((len(L2S), len(LRS)))
    for r in results:
        M[L2S.index(r["l2"]), LRS.index(r["lr"])] = r["val_macro_f1"]
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=150)
    im = ax.imshow(M, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(LRS)))
    ax.set_xticklabels([str(v) for v in LRS])
    ax.set_yticks(range(len(L2S)))
    ax.set_yticklabels([str(v) for v in L2S])
    ax.set_xlabel("学习率 lr")
    ax.set_ylabel("L2 正则系数 l2")
    ax.set_title("验证集 Macro-F1 网格热力图 (lr × l2, epochs=400)")
    for i in range(len(L2S)):
        for j in range(len(LRS)):
            is_best = (LRS[j] == best["lr"] and L2S[i] == best["l2"])
            ax.text(j, i, f"{M[i, j]:.4f}", ha="center", va="center", fontsize=9,
                    color="white" if im.norm(M[i, j]) > 0.55 else "black",
                    fontweight="bold" if is_best else "normal")
            if is_best:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                           edgecolor="#d62728", lw=2.2))
    fig.colorbar(im, ax=ax, label="val macro-F1")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    t_all = time.time()
    d = D.load_all("data")
    texts = d["texts"]
    tr_idx, va_idx, te_idx = stratified_split(texts, seed=SEED)
    tr_texts = [texts[i] for i in tr_idx]
    va_texts = [texts[i] for i in va_idx]
    te_texts = [texts[i] for i in te_idx]
    labels = sorted({t["label"] for t in tr_texts})
    Xtr, ytr, vocab, labels = D.build_text_matrix(tr_texts)
    Xva, yva, _, _ = D.build_text_matrix(va_texts, vocab=vocab, labels=labels)
    Xte, yte, _, _ = D.build_text_matrix(te_texts, vocab=vocab, labels=labels)
    assert labels == sorted({t["label"] for t in texts})
    assert (yva >= 0).all() and (yte >= 0).all()

    per_class = {}
    for lab in labels:
        per_class[lab] = {
            "train": sum(1 for t in tr_texts if t["label"] == lab),
            "val": sum(1 for t in va_texts if t["label"] == lab),
            "test": sum(1 for t in te_texts if t["label"] == lab),
        }
    # 第二标注组 groupB 为已知错标噪声(data_profile.json 实测真实错标 76/900), 记录其在各切分的数量
    src_counts = {
        name: {s: sum(1 for t in part if t.get("label_source", "") == s)
               for s in ("groupA", "groupB")}
        for name, part in (("train", tr_texts), ("val", va_texts), ("test", te_texts))
    }

    results = []
    log_lines = []
    for lr in LRS:
        for l2 in L2S:
            t0 = time.time()
            m = LogRegValTracker(lr=lr, epochs=EPOCHS, l2=l2).fit(
                Xtr, ytr, X_val=Xva, y_val=yva)
            mt_val = metrics(yva, m.predict(Xva), range(len(labels)))
            mt_te = metrics(yte, m.predict(Xte), range(len(labels)))
            tr_acc = float((m.predict(Xtr) == ytr).mean())
            row = {
                "lr": lr, "l2": l2, "epochs": EPOCHS,
                "val_acc": mt_val["accuracy"], "val_macro_f1": mt_val["macro_f1"],
                "test_acc": mt_te["accuracy"], "test_macro_f1": mt_te["macro_f1"],
                "train_acc": rnd(tr_acc),
                "train_loss_final": rnd(_loss(m, Xtr, ytr, l2), 6),
                "val_loss_final": rnd(_loss(m, Xva, yva, l2), 6),
                "test_loss_final": rnd(_loss(m, Xte, yte, l2), 6),
                "sec": round(time.time() - t0, 3),
                "history": m.history_,
            }
            results.append(row)
            log_lines.append(
                f"[grid] lr={lr:<4} l2={l2:<5} | val acc={row['val_acc']:.4f} "
                f"f1={row['val_macro_f1']:.4f} loss={row['val_loss_final']:.4f} | "
                f"test acc={row['test_acc']:.4f} f1={row['test_macro_f1']:.4f} "
                f"loss={row['test_loss_final']:.4f} | train acc={row['train_acc']:.4f} "
                f"({row['sec']}s)")

    # 选参: 只按 val macro-F1 降序, 平手取 val_acc 高者, 再取 l2 小者、lr 居中者
    ranked = sorted(results, key=lambda r: (-r["val_macro_f1"], -r["val_acc"], r["l2"], r["lr"]))
    best = ranked[0]
    best_by_test = max(results, key=lambda r: (r["test_macro_f1"], r["test_acc"]))
    best_mtf1 = best["val_macro_f1"]
    near_best = [r for r in results if best_mtf1 - r["val_macro_f1"] <= 1e-9]
    # 推荐档: 验证集 macro-F1 并列最高的所有组合中, 取 l2 的中间档 (稳健正则, 不取最弱的 0.001)
    # 若并列组中 l2 档位 >=3 个, 取中位数档; 否则取 l2 最大者 (正则更强、更保守)
    l2_levels = sorted({r["l2"] for r in near_best})
    rec_l2 = l2_levels[len(l2_levels) // 2] if len(l2_levels) >= 3 else l2_levels[-1]
    rec_candidates = [r for r in near_best if r["l2"] == rec_l2]
    recommended = min(rec_candidates, key=lambda r: (abs(r["lr"] - 0.2), -r["val_macro_f1"]))

    # 稳定性辅助统计: 每个 l2 档的 val macro-F1 均值/标准差(跨 lr), 每 lr 档跨 l2
    # (只作论述用, 不做选参)
    per_l2 = []
    for l2 in L2S:
        vals = [r["val_macro_f1"] for r in results if r["l2"] == l2]
        per_l2.append({"l2": l2, "mean_val_macro_f1": rnd(np.mean(vals)),
                       "std_val_macro_f1": rnd(np.std(vals)),
                       "min": rnd(min(vals)), "max": rnd(max(vals))})
    per_lr = []
    for lr in LRS:
        vals = [r["val_macro_f1"] for r in results if r["lr"] == lr]
        per_lr.append({"lr": lr, "mean_val_macro_f1": rnd(np.mean(vals)),
                       "std_val_macro_f1": rnd(np.std(vals)),
                       "min": rnd(min(vals)), "max": rnd(max(vals))})

    os.makedirs("figures", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    plot_convergence(best, results, "figures/fig_logreg_convergence.png")
    plot_heatmap(results, best, "figures/fig_logreg_grid.png")

    obj = {
        "meta": {
            "script": "experiments/exp_logreg.py",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(), "numpy": np.__version__,
            "elapsed_sec": None,
        },
        "protocol": {
            "split": f"按标签分层 60/20/20, np.random.default_rng({SEED})",
            "seed": SEED, "ratios": [0.6, 0.2, 0.2],
            "n_train": len(tr_texts), "n_val": len(va_texts), "n_test": len(te_texts),
            "per_class": per_class,
            "label_source_counts": src_counts,
            "note_label_noise": "label_source=groupB 为已知错标样本(见 reports/data_profile.json); "
                                "各切分噪声上限 = 1 - groupB占比",
            "features": "ml.data.build_text_matrix(训练集建词表: 单字+bigram), val/test 仅变换",
            "dims": len(vocab),
            "grid": {"lr": LRS, "l2": L2S, "epochs": EPOCHS, "n_combos": len(results)},
            "loss": "交叉熵 + 0.5 * l2 * ||w||^2 (与 ml.supervised.LogisticRegression 一致)",
            "metrics": "ml.train.metrics: accuracy 与 4 类 macro-F1",
            "selection": "只按验证集 val_macro_f1 降序; 平手取 val_acc 高者, 再取 l2 小者",
        },
        "labels": labels,
        "results": results,
        "ranking_by_val": [{"rank": i + 1, "lr": r["lr"], "l2": r["l2"],
                            "val_macro_f1": r["val_macro_f1"], "val_acc": r["val_acc"],
                            "test_macro_f1": r["test_macro_f1"], "test_acc": r["test_acc"]}
                           for i, r in enumerate(ranked[:10])],
        "best": {k: v for k, v in best.items() if k != "history"},
        "best_history": best["history"],
        "best_by_test_only": {k: v for k, v in best_by_test.items() if k != "history"},
        "best_val_ties": [{"lr": r["lr"], "l2": r["l2"], "val_macro_f1": r["val_macro_f1"],
                           "val_acc": r["val_acc"], "test_macro_f1": r["test_macro_f1"]}
                          for r in near_best],
        "recommended_params": {"lr": recommended["lr"], "l2": recommended["l2"],
                              "rule": "在 val_macro_f1 并列最高的组合中取 l2 较大档(正则更强的一档), "
                                      "再取 lr 最接近 0.2(居中)者",
                              "val_macro_f1": recommended["val_macro_f1"],
                              "val_acc": recommended["val_acc"],
                              "test_macro_f1": recommended["test_macro_f1"],
                              "test_acc": recommended["test_acc"]},
        "per_l2_summary": per_l2,
        "per_lr_summary": per_lr,
    }

    # ---------------- MD ----------------
    L = ["# 逻辑回归超参网格搜索（reports/grid_logreg.*）", "",
         f"- 脚本: `experiments/exp_logreg.py`；生成时间: {obj['meta']['generated_at']}",
         f"- 切分: 按标签分层 60/20/20（`np.random.default_rng({SEED})`）→ 训练 {len(tr_texts)} / "
         f"验证 {len(va_texts)} / 测试 {len(te_texts)}；特征: 训练集建词表（单字+bigram, {len(vocab)} 维）",
         f"- 已知错标样本(label_source=groupB)分布: 训练 {src_counts['train']['groupB']} / "
         f"验证 {src_counts['val']['groupB']} / 测试 {src_counts['test']['groupB']}；"
         f"对应精度上限约 {1 - src_counts['train']['groupB'] / len(tr_texts):.4f} / "
         f"{1 - src_counts['val']['groupB'] / len(va_texts):.4f} / "
         f"{1 - src_counts['test']['groupB'] / len(te_texts):.4f}（切分随机导致验证集噪声偏多、测试集偏少）",
         f"- 网格: lr∈{LRS} × l2∈{L2S}，epochs={EPOCHS}，共 {len(results)} 组；"
         "损失 = 交叉熵 + 0.5·l2·‖w‖²；选参只看验证集 macro-F1。", ""]
    L += ["## 1. 全部 25 组结果（按验证集 Macro-F1 降序）", "",
          "| 排名 | lr | l2 | val Acc | val Macro-F1 | val Loss | test Acc | test Macro-F1 | test Loss | train Acc |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ranked):
        L.append(f"| {i + 1} | {r['lr']} | {r['l2']} | {r['val_acc']:.4f} | {r['val_macro_f1']:.4f} | "
                 f"{r['val_loss_final']:.4f} | {r['test_acc']:.4f} | {r['test_macro_f1']:.4f} | "
                 f"{r['test_loss_final']:.4f} | {r['train_acc']:.4f} |")
    L += ["", f"- 验证集最优: lr={best['lr']}, l2={best['l2']}（val macro-F1 {best['val_macro_f1']:.4f}，"
              f"test macro-F1 {best['test_macro_f1']:.4f}）",
          f"- 仅按测试集挑最高: lr={best_by_test['lr']}, l2={best_by_test['l2']}"
          f"（test macro-F1 {best_by_test['test_macro_f1']:.4f}，仅作对照，不用于选参）",
          f"- 推荐稳健档: lr={recommended['lr']}, l2={recommended['l2']}"
          f"（val macro-F1 {recommended['val_macro_f1']:.4f} / test {recommended['test_macro_f1']:.4f}）", "",
          "## 2. 按 l2 / lr 档汇总（跨另一维的均值±标准差）", "",
          "| l2 | val Macro-F1 均值 | 标准差 | min | max |", "|---|---|---|---|---|"]
    for x in per_l2:
        L.append(f"| {x['l2']} | {x['mean_val_macro_f1']:.4f} | {x['std_val_macro_f1']:.4f} | "
                 f"{x['min']:.4f} | {x['max']:.4f} |")
    L += ["", "| lr | val Macro-F1 均值 | 标准差 | min | max |", "|---|---|---|---|---|"]
    for x in per_lr:
        L.append(f"| {x['lr']} | {x['mean_val_macro_f1']:.4f} | {x['std_val_macro_f1']:.4f} | "
                 f"{x['min']:.4f} | {x['max']:.4f} |")
    L.append("")
    with open("reports/grid_logreg.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    with open("reports/grid_logreg.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    total = round(time.time() - t_all, 2)
    obj["meta"]["elapsed_sec"] = total
    with open("reports/grid_logreg.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

    log = [f"[exp_logreg] start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
           f"python={platform.python_version()} numpy={np.__version__}",
           f"[split] stratified 60/20/20 seed={SEED} n_train={len(tr_texts)} "
           f"n_val={len(va_texts)} n_test={len(te_texts)} per_class={per_class}",
           f"[features] build_text_matrix(train only) dims={len(vocab)} labels={labels}",
           f"[grid] lr={LRS} l2={L2S} epochs={EPOCHS} combos={len(results)}"]
    log += log_lines
    log.append(f"[best_by_val] lr={best['lr']} l2={best['l2']} val_acc={best['val_acc']} "
               f"val_macro_f1={best['val_macro_f1']} val_loss={best['val_loss_final']} "
               f"test_acc={best['test_acc']} test_macro_f1={best['test_macro_f1']}")
    log.append(f"[best_by_test_only] lr={best_by_test['lr']} l2={best_by_test['l2']} "
               f"test_macro_f1={best_by_test['test_macro_f1']}")
    log.append(f"[recommended] lr={recommended['lr']} l2={recommended['l2']} "
               f"val_macro_f1={recommended['val_macro_f1']} test_macro_f1={recommended['test_macro_f1']}")
    log.append("[output] reports/grid_logreg.json/.md figures/fig_logreg_convergence.png "
               "figures/fig_logreg_grid.png")
    log.append(f"[done] elapsed={total}s")
    with open("logs/02_logreg_grid.log", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
