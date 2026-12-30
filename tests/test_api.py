"""推荐/发布/审核接口自测(基于 FastAPI TestClient)。用法: python tests/test_api.py"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "app"))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import main as M  # noqa: E402


def _client():
    return TestClient(M.app)


def test_login():
    with _client() as c:
        r = c.post("/api/login", json={"user_id": "u0030"})
        assert r.status_code == 200 and r.json()["name"] == "用户0030"
        assert c.post("/api/login", json={"user_id": "u9999"}).status_code == 404


def test_recommend_only_unread():
    with _client() as c:
        r = c.get("/api/recommend", params={"user_id": "u0030", "k": 10})
        assert r.status_code == 200
        out = r.json()
        assert len(out) == 10
        i = 29
        hist = {M.ITEMS[j]["item_id"] for j in np.where(M.R[i] > 0)[0]}
        assert not (hist & {x["item_id"] for x in out}), "推荐不得包含已读内容"
        # 每条推荐都带可核验理由与数字证据(新发布内容走 pool 分支, 跳过)
        checked = 0
        for x in out:
            if x["reason_evidence"].get("pool"):
                continue
            checked += 1
            assert x["reason"] and x["reason_evidence"]["user_interactions"] == len(hist)
            assert 0 <= x["reason_evidence"]["category_share"] <= 1
        assert checked >= 5
        # 缓存命中: 再请求一次结果一致
        assert c.get("/api/recommend", params={"user_id": "u0030", "k": 10}).json() == out


def test_param_validation():
    with _client() as c:
        assert c.get("/api/recommend", params={"user_id": "u0030", "k": 0}).status_code == 422
        assert c.get("/api/recommend", params={"user_id": "u0030", "k": 99}).status_code == 422
        assert c.get("/api/recommend", params={"user_id": "u9999"}).status_code == 404
        assert c.post("/api/recommend/batch", json={"user_ids": "u0030"}).status_code == 422
        assert c.post("/api/recommend/batch", json={"user_ids": []}).status_code == 422


def test_batch():
    with _client() as c:
        r = c.post("/api/recommend/batch", json={"user_ids": ["u0001", "u0030", "u9999"], "k": 5})
        assert r.status_code == 200
        res = r.json()["results"]
        assert len(res["u0030"]) == 5 and res["u9999"] is None
        single = c.get("/api/recommend", params={"user_id": "u0030", "k": 5}).json()
        assert res["u0030"] == single, "批处理与单用户接口结果应一致"


def test_publish_and_pool():
    with _client() as c:
        bad = c.post("/api/publish", json={"text": "低价出售第三章课后题答案，需要的私聊"}).json()
        assert bad["published"] is False and bad["audit"]["label"] == "ad"
        ok = c.post("/api/publish", json={"text": "今晚七点图书馆三楼自习，有人一起吗"}).json()
        assert ok["published"] is True and ok["item_id"].startswith("p")
        rec = c.get("/api/recommend", params={"user_id": "u0030", "k": 5}).json()
        assert rec[0]["item_id"] == ok["item_id"], "审核通过的新内容应进入推荐池"
        logs = c.get("/api/audit").json()
        assert {"text", "label", "confidence", "evidence", "evidence_span", "fallback", "model"} <= set(logs[0])
        assert c.post("/api/publish", json={"text": "abc"}).status_code == 400


def test_profile_cold_start():
    """选做B: 冷启动用户(u0320 历史 0 条)有标记+热门引导; 活跃用户(u0030)不触发。"""
    with _client() as c:
        p = c.get("/api/profile", params={"user_id": "u0320"}).json()
        assert p["cold_start"] is True and p["history_count"] == 0
        assert p["cold_threshold"] == 3 and len(p["categories"]) == 5
        assert len(p["hot_items"]) == 5
        pops = [x["popularity"] for x in p["hot_items"]]
        assert pops == sorted(pops, reverse=True), "热门引导应按全站交互数降序"
        cat = p["categories"][0]
        pc = c.get("/api/profile", params={"user_id": "u0320", "category": cat}).json()
        assert pc["hot_category"] == cat and all(x["category"] == cat for x in pc["hot_items"])
        assert c.get("/api/profile", params={"user_id": "u0320", "category": "不存在"}).status_code == 422
        warm = c.get("/api/profile", params={"user_id": "u0030"}).json()
        assert warm["cold_start"] is False and warm["history_count"] >= 3
        assert c.get("/api/profile", params={"user_id": "u9999"}).status_code == 404
        # 推荐接口响应头标注冷启动; 缓存命中路径也要带
        r = c.get("/api/recommend", params={"user_id": "u0320", "k": 5})
        assert r.status_code == 200 and r.headers.get("x-cold-start") == "true"
        assert c.get("/api/recommend", params={"user_id": "u0320", "k": 5}).headers.get("x-cold-start") == "true"
        r2 = c.get("/api/recommend", params={"user_id": "u0030", "k": 5})
        assert r2.headers.get("x-cold-start") == "false"
        s = c.get("/api/stats").json()
        assert s["cold_threshold"] == 3 and s["cold_users"] >= 1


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
