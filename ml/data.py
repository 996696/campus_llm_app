"""数据加载与切分。所有算法只依赖 numpy，便于学生逐行读懂。"""
import csv
import os
from collections import defaultdict

import numpy as np


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all(data_dir="data"):
    return {
        "users": _read(os.path.join(data_dir, "users.csv")),
        "items": _read(os.path.join(data_dir, "items.csv")),
        "social": _read(os.path.join(data_dir, "social.csv")),
        "inter": _read(os.path.join(data_dir, "interactions.csv")),
        "texts": _read(os.path.join(data_dir, "texts.csv")),
        "context": _read(os.path.join(data_dir, "context.csv")),
    }


def build_matrix(inter, n_users, n_items, drop_noise=False):
    """返回 0/1 隐式反馈矩阵 R (n_users x n_items)。

    D1 交互日志含约 5% 的误点噪声(is_noise=1), 默认保留以兼容旧口径;
    推荐/分群等把交互当作正反馈的实验应传 drop_noise=True 过滤噪声点击。
    """
    R = np.zeros((n_users, n_items), dtype=np.float32)
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    iid = {f"i{j + 1:04d}": j for j in range(n_items)}
    for r in inter:
        if drop_noise and str(r.get("is_noise", "0")).strip() == "1":
            continue
        R[uid[r["user_id"]], iid[r["item_id"]]] = 1.0
    return R


def train_test_split(rows, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def _char_ngrams(text):
    """单字(unigram) + 相邻两字(bigram) 特征, 忽略空白字符。"""
    chars = [c for c in text if not c.isspace()]
    return chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def build_text_matrix(texts, vocab=None, labels=None):
    """词袋(单字) + 二元特征(相邻字 bigram), 返回 X, y, vocab, labels。

    vocab / labels 为 None 时只在传入的 texts 上建立(应传训练集);
    变换测试集时传入训练集返回的 vocab / labels, 避免词表泄漏。
    """
    if vocab is None:
        vocab = {g: i for i, g in enumerate(
            sorted({g for t in texts for g in _char_ngrams(t["text"])}))}
    if labels is None:
        labels = sorted({t["label"] for t in texts})
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        for g in _char_ngrams(t["text"]):
            j = vocab.get(g)
            if j is not None:
                X[i, j] += 1.0
    y = np.array([labels.index(t["label"]) if t["label"] in labels else -1
                  for t in texts])
    return X, y, vocab, labels


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


def jaccard_matrix(R):
    """由交互矩阵估计用户相似度(社交关系的补充信号)。"""
    inter = R > 0
    n = R.shape[0]
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = inter[i], inter[j]
            denom = u.sum() + v.sum() - (u & v).sum()
            S[i, j] = S[j, i] = (u & v).sum() / denom if denom else 0.0
    return S


def group_users_by_dept(users):
    g = defaultdict(list)
    for u in users:
        g[u["dept"]].append(u["user_id"])
    return dict(g)