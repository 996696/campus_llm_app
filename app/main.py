"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import os
import sys
import threading
import time
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
# 隐式反馈矩阵: 过滤掉 5% 误点噪声(B3), 与推荐实验口径保持一致
R = D.build_matrix(DATA["inter"], N_U, N_I, drop_noise=True)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
USERS = DATA["users"]
ITEMS = DATA["items"]
USER_IDS = {u["user_id"] for u in USERS}
CACHE_MAX = 512          # LRU 缓存容量上限(B11)
AUDIT_MAX = 2000         # 审核记录内存上限
K_MIN, K_MAX = 1, 50     # k 的取值范围
COLD_MIN_INTER = 3       # 选做B: 历史交互 < 3 条视为冷启动用户(与 ml/recommend.py 口径一致)
CATEGORIES = sorted({it["category"] for it in ITEMS})


def _profiles():
    """B12: 预计算每个用户的历史交互数与分类分布, 供「可核验理由」使用。"""
    prof = []
    for i in range(N_U):
        hist = np.where(R[i] > 0)[0]
        cats = {}
        for j in hist:
            c = ITEMS[j]["category"]
            cats[c] = cats.get(c, 0) + 1
        prof.append({"n": int(len(hist)), "cats": cats,
                     "recent": {c: [ITEMS[j]["item_id"] for j in hist
                                    if ITEMS[j]["category"] == c][:3] for c in cats}})
    return prof


def _reason(i, j):
    """用用户真实历史行为生成可核验的推荐理由, 返回 (文本, 数字证据)。"""
    it = ITEMS[j]
    p = PROFILES[i]
    c = it["category"]
    n, cnt = p["n"], p["cats"].get(c, 0)
    share = cnt / n if n else 0.0
    based = p["recent"].get(c, [])
    if cnt > 0:
        text = (f"你已交互 {n} 条内容，其中 {cnt} 条属于「{c}」（占 {share:.0%}），"
                f"如 {'、'.join(based)}；本条同属该方向，且你尚未读过。")
    else:
        text = (f"你已交互 {n} 条内容，暂未读过「{c}」类内容；"
                f"本条是该方向的新内容，属于探索性推荐。")
    ev = {"category": c, "user_interactions": n, "category_interactions": cnt,
          "category_share": round(share, 3), "based_on": based}
    return text, ev


PROFILES = _profiles()
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": OrderedDict(),
          "audit": [], "S": None, "cand": None, "lock": threading.Lock(),
          "explain_cache": {}, "warm_sec": None, "pool": []}


def _cache_get(key):
    with ENGINE["lock"]:
        v = ENGINE["cache"].get(key)
        if v is not None:
            ENGINE["cache"].move_to_end(key)
        return v


def _cache_put(key, val):
    with ENGINE["lock"]:
        ENGINE["cache"][key] = val
        ENGINE["cache"].move_to_end(key)
        while len(ENGINE["cache"]) > CACHE_MAX:
            ENGINE["cache"].popitem(last=False)


@app.on_event("startup")
def _warm():
    """启动时预计算: ItemKNN 拟合 + 全量得分 + 每用户未读候选排序表(B11)。

    之后每个推荐请求只做 O(k) 的切片与理由拼装, 不再重算 320x60 的得分矩阵。
    """
    t0 = time.time()
    rec = RC.ItemKNN(topk=30).fit(R)
    S = rec.score(R)
    cand = []
    for i in range(N_U):
        order = np.argsort(S[i])[::-1]
        cand.append([int(j) for j in order if R[i, j] == 0])
    ENGINE["rec"], ENGINE["S"], ENGINE["cand"] = rec, S, cand
    ENGINE["warm_sec"] = round(time.time() - t0, 3)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in USER_IDS:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    if len(text) > 500:
        raise HTTPException(400, "text too long")
    res = ENGINE["llm"].moderate(text)
    rec = {"text": text, **res, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    with ENGINE["lock"]:
        ENGINE["audit"].append(rec)
        if len(ENGINE["audit"]) > AUDIT_MAX:
            del ENGINE["audit"][:len(ENGINE["audit"]) - AUDIT_MAX]
    if res["label"] != "normal":
        return {"audit": res, "published": False, "item_id": None}
    # B13: 审核通过的内容真正进入推荐池(带 p 前缀的新内容编号)
    with ENGINE["lock"]:
        pid = f"p{len(ENGINE['pool']) + 1:04d}"
        ENGINE["pool"].append({"item_id": pid, "title": text[:24],
                               "category": "用户发布", "text": text})
        ENGINE["cache"].clear()          # 池子变了, 让旧的推荐结果缓存失效
    return {"audit": res, "published": True, "item_id": pid}


def _rec_for(i, user_id, k):
    """按预计算的候选表取前 k 个未读物品, 组装可核验理由。"""
    out = []
    S = ENGINE["S"]
    # B13: 审核通过的新发布内容优先进入推荐流(最多 3 条, 最新在前)
    with ENGINE["lock"]:
        pool = list(ENGINE["pool"])[-3:][::-1]
    for p in pool:
        out.append({"item_id": p["item_id"], "title": p["title"], "category": p["category"],
                    "score": None, "reason": "平台新发布且通过审核的内容，优先展示。",
                    "reason_evidence": {"pool": True, "published": True},
                    "llm_explain": "这是刚通过审核的新内容，推荐给你看看。"})
    for j in ENGINE["cand"][i][:k]:
        it = ITEMS[j]
        reason, rev = _reason(i, j)
        ekey = (user_id, it["item_id"])
        explain = ENGINE["explain_cache"].get(ekey)
        if explain is None:
            explain = ENGINE["llm"].explain(user_id, it["title"], reason)
            with ENGINE["lock"]:
                ENGINE["explain_cache"][ekey] = explain
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": reason, "reason_evidence": rev,
                    "llm_explain": explain})
    return out[:k]


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。

    选做B: 响应头 X-Cold-Start 标注该用户是否冷启动(历史交互 < 3 条)。
    """
    if user_id not in USER_IDS:
        raise HTTPException(404, "user not found")
    if not (K_MIN <= k <= K_MAX):
        raise HTTPException(422, f"k must be in [{K_MIN}, {K_MAX}]")
    i = int(user_id[1:]) - 1
    cold = PROFILES[i]["n"] < COLD_MIN_INTER
    headers = {"X-Cold-Start": "true" if cold else "false"}
    hit = _cache_get((user_id, k))
    if hit is not None:
        return JSONResponse(hit, headers=headers)
    out = _rec_for(i, user_id, k)
    _cache_put((user_id, k), out)
    return JSONResponse(out, headers=headers)


@app.get("/api/profile")
def profile(user_id: str, category: str = ""):
    """选做B: 用户画像摘要 + 冷启动标记 + 引导用的全站热门内容。

    - history_count / cold_start: 基于过滤噪声后的真实交互数(R, drop_noise=True)
    - hot_items: 未读物品按全站交互数(Popularity)降序 Top5, 可按 category 过滤;
      线上推荐引擎本身是 ItemKNN(S5 实测冷启动 P@10 最优), 故冷启动只切换展示引导,
      不改推荐排序, 避免把 S5 已证明效果有限的 blend 强加给线上接口。
    """
    if user_id not in USER_IDS:
        raise HTTPException(404, "user not found")
    if category and category not in CATEGORIES:
        raise HTTPException(422, f"category must be one of {CATEGORIES}")
    i = int(user_id[1:]) - 1
    n = PROFILES[i]["n"]
    pop = R.sum(axis=0)
    order = np.argsort(pop)[::-1]
    hot = []
    for j in order:
        if R[i, j] > 0:
            continue                       # 已读过的全站热门不再推给本人
        it = ITEMS[j]
        if category and it["category"] != category:
            continue
        hot.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "popularity": int(pop[j]),
                    "reason": f"全站 {int(pop[j])} 次交互的热门内容，适合作为新用户的探索起点。"})
        if len(hot) >= 5:
            break
    return {"user_id": user_id, "history_count": n,
            "cold_start": n < COLD_MIN_INTER, "cold_threshold": COLD_MIN_INTER,
            "categories": CATEGORIES, "category_counts": PROFILES[i]["cats"],
            "hot_category": category or None, "hot_items": hot}


@app.post("/api/recommend/batch")
def recommend_batch(body: dict):
    """批处理接口(B11): 一次请求返回多个用户的推荐, 复用预计算得分与 LRU 缓存。

    请求体 {"user_ids": ["u0001", ...], "k": 10}; 未知用户对应 null。
    """
    uids = body.get("user_ids")
    try:
        k = int(body.get("k", 10))
    except (TypeError, ValueError):
        raise HTTPException(422, "k must be int")
    if not isinstance(uids, list) or not (1 <= len(uids) <= 50):
        raise HTTPException(422, "user_ids must be a list of 1..50 ids")
    if not (K_MIN <= k <= K_MAX):
        raise HTTPException(422, f"k must be in [{K_MIN}, {K_MAX}]")
    res = {}
    for uid in uids:
        if uid not in USER_IDS:
            res[uid] = None
            continue
        hit = _cache_get((uid, k))
        if hit is None:
            out = _rec_for(int(uid[1:]) - 1, uid, k)
            _cache_put((uid, k), out)
            hit = out
        res[uid] = hit
    return {"k": k, "n": len(uids), "results": res}


@app.get("/api/audit")
def audit(limit: int = 20):
    limit = max(1, min(int(limit), AUDIT_MAX))
    with ENGINE["lock"]:
        return list(ENGINE["audit"][-limit:])


@app.get("/api/stats")
def stats():
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"]),
            "audit_size": len(ENGINE["audit"]),
            "cold_users": sum(1 for p in PROFILES if p["n"] < COLD_MIN_INTER),
            "cold_threshold": COLD_MIN_INTER}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
