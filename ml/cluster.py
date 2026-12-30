"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def _kmeans_once(X, k, seed, iters, plusplus=True):
    """单次 K-Means: k-means++ 初始化 + 最近质心分配 + 质心更新 + 空簇重置。"""
    rng = np.random.default_rng(seed)
    n = len(X)
    if plusplus:
        # k-means++: 第一个质心随机, 之后按到最近质心距离的平方成正比抽样
        centers = [X[rng.integers(n)]]
        for _ in range(1, k):
            d2 = ((X[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(axis=2).min(axis=1)
            total = d2.sum()
            if total <= 0:
                centers.append(X[rng.integers(n)])
            else:
                centers.append(X[rng.choice(n, p=d2 / total)])
        C = np.array(centers)
    else:
        C = X[rng.choice(n, k, replace=False)].copy()
    labels = np.full(n, -1)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        for j in range(k):                      # 空簇处理: 重新随机指定一个样本
            if not (new == j).any():
                new[rng.integers(n)] = j
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            C[j] = X[labels == j].mean(axis=0)
    inertia = float(((X - C[labels]) ** 2).sum())
    return labels, C, inertia


def kmeans(X, k, seed=42, iters=100, n_init=5, plusplus=True):
    """多次重启(n_init), 取 inertia 最小的一次, 降低对初始化的敏感。"""
    X = np.asarray(X, dtype=np.float64)
    best = None
    for r in range(n_init):
        res = _kmeans_once(X, k, seed + r, iters, plusplus=plusplus)
        if best is None or res[2] < best[2]:
            best = res
    return best


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    labels = np.asarray(labels)
    if len(set(labels)) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42, n_init=5):
    """遍历候选 k, 每个 k 只聚一次, 返回 [(k, silhouette, inertia), ...]。"""
    out = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed, n_init=n_init)   # 只算一次
        out.append((k, silhouette(X, labels), inertia))
    return out
