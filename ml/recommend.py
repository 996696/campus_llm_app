"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def score(self, R):
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return R @ S


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为社交关系矩阵, alpha 控制社交正则强度。

    对 p_i 求导: dL/dp_i 中的社交项为 +2*alpha*sum_j W_ij(p_i - p_j),
    因此梯度下降是 p_i -= lr * alpha * sum_j W_ij(p_i - p_j) / D_i
    (除以度 D_i 做归一化, 避免社交度高的用户一步被推飞)。
    冷用户保护: alpha_i = alpha * n_i / (n_i + beta), n_i 为训练交互数,
    交互越少的用户越依赖社交项把向量拉向好友。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6,
                 beta=5.0, seed=42, cold_protect=True):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.beta = lam, alpha, beta
        self.seed, self.cold_protect = seed, cold_protect

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D = W.sum(axis=1)
        n_inter = (R > 0).sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                alpha_i = self.alpha
                if self.cold_protect:
                    alpha_i *= n_inter[i] / (n_inter[i] + self.beta)
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    old_pi = self.P_[i].copy()
                    self.Q_[j] += self.lr * (err * old_pi - self.lam * self.Q_[j])
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                # 社交正则: 让关系紧密的用户向量彼此靠近（梯度下降, 原实现误写成 += 梯度上升）
                if D[i] > 0 and alpha_i > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0) / D[i]
                    self.P_[i] -= self.lr * alpha_i * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


def blend_cold_start(S, Rtr, W, min_inter=3, gamma=1.0):
    """冷启动混合打分(选做B): 用好友交互信号重排冷用户.

    对训练交互数 < min_inter 的冷用户 i:
        soc[i] = (W @ Rtr)[i]                     # 好友交互加权信号
        S_new[i] = z(S[i]) + gamma * z(soc[i])    # 各自在物品维 z-score 后融合
    非冷用户的行原样保留。返回新矩阵, 不修改入参 S。
    """
    out = np.array(S, dtype=np.float64, copy=True)
    n_inter = (np.asarray(Rtr) > 0).sum(axis=1)
    cold = np.where(n_inter < min_inter)[0]
    if len(cold) == 0:
        return out
    soc = np.asarray(W) @ np.asarray(Rtr)
    for i in cold:
        a = out[i]
        b = np.asarray(soc[i], dtype=np.float64)
        sa, sb = a.std(), b.std()
        if sa > 1e-12:
            a = (a - a.mean()) / sa
        if sb > 1e-12:
            b = (b - b.mean()) / sb
        out[i] = a + gamma * b
    return out


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))