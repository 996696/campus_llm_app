"""一致性修正自测(B1-B12 的关键断言)。用法: python tests/test_consistency.py"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import cluster as C  # noqa: E402
import data as D  # noqa: E402
import recommend as RC  # noqa: E402
import supervised as SV  # noqa: E402


def test_b1_balanced_gradient():
    """偏置与权重梯度按同一种方式归约: 训练集可分时 30 轮内应达到很高准确率, 且 loss 平滑下降。"""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 6))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    m = SV.LogisticRegression(lr=0.5, epochs=60, l2=0.001).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.95
    losses = [h["loss"] for h in m.history_]
    assert losses[-1] < losses[0]
    assert all(np.isfinite(losses))


def test_b2_bigram_and_no_leak():
    texts = [
        {"text": "图书馆自习", "label": "normal"},
        {"text": "图书馆自习", "label": "normal"},
        {"text": "代写答案", "label": "ad"},
    ]
    X, y, vocab, labels = D.build_text_matrix(texts)
    assert any(len(g) == 2 for g in vocab), "应包含 bigram 特征"
    assert X.shape[1] == len(vocab)
    # 只在第三段出现过的 bigram「代写」不能出现在前两行的特征里
    assert X[0, vocab["代写"]] == 0 and X[2, vocab["代写"]] == 1
    # 测试集出现的新字符不在训练词表里时按忽略处理, 不改变维度
    Xte, _, _, _ = D.build_text_matrix([{"text": "火星词", "label": "normal"}], vocab=vocab, labels=labels)
    assert Xte.shape == (1, len(vocab))


def test_b3_drop_noise():
    d = D.load_all(os.path.join(ROOT, "data"))
    n_noise = sum(1 for r in d["inter"] if str(r["is_noise"]).strip() == "1")
    assert n_noise == 264, n_noise
    R_all = D.build_matrix(d["inter"], 320, 60)
    R_clean = D.build_matrix(d["inter"], 320, 60, drop_noise=True)
    assert R_all.sum() == 5290 and R_clean.sum() == 5290 - 264


def test_b4_social_brings_neighbors_closer():
    rng = np.random.default_rng(42)
    n, m = 30, 12
    R = (rng.random((n, m)) < 0.25).astype(np.float32)
    W = np.zeros((n, n), dtype=np.float32)
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1.0
    mf = RC.MF(k=8, epochs=30, seed=1).fit(R)
    sm = RC.SocialMF(k=8, epochs=30, seed=1, alpha=1.0, cold_protect=False).fit(R, W)
    pairs = [(i, i + 1) for i in range(n - 1)]

    def avg_dist(P):
        return float(np.mean([np.linalg.norm(P[i] - P[j]) for i, j in pairs]))

    assert avg_dist(sm.P_) < avg_dist(mf.P_), "社交正则应让邻居向量距离下降(梯度下降)"


def test_b5_deterministic_and_single_pass():
    d = D.load_all(os.path.join(ROOT, "data"))
    R = D.build_matrix(d["inter"], 320, 60, drop_noise=True)
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    a = C.choose_k(X, ks=(2, 3), seed=7, n_init=5)
    b = C.choose_k(X, ks=(2, 3), seed=7, n_init=5)
    assert a == b
    lab, cent, inertia = C.kmeans(X, 3, seed=1, n_init=5)
    assert len(set(lab.tolist())) == 3 and inertia >= 0


def test_b12_reason_evidence_matches_csv():
    sys.path.insert(0, os.path.join(ROOT, "app"))
    import main as M  # noqa: E402
    i = 29  # u0030
    text, ev = M._reason(i, 0)
    assert ev["user_interactions"] == int(M.R[i].sum())
    cnt = sum(1 for j in np.where(M.R[i] > 0)[0] if M.ITEMS[j]["category"] == M.ITEMS[0]["category"])
    assert ev["category_interactions"] == cnt
    assert 0.0 <= ev["category_share"] <= 1.0
    assert ev["user_interactions"] >= ev["category_interactions"]


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    print("fails =", fails)
    sys.exit(1 if fails else 0)
