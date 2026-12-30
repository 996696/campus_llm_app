"""大模型审核模块自测: schema / 证据回溯 / 重试 / 降级。用法: python tests/test_llm.py"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D  # noqa: E402
import llm_client as LC  # noqa: E402

SCHEMA = {"label", "confidence", "evidence", "evidence_span", "evidence_verified",
          "backend", "model", "attempts", "fallback"}


def test_mock_profile():
    c = LC.LLMClient()
    assert c.backend == "mock" and c.model == "mock-rules-v1"


def test_schema_and_evidence():
    c = LC.LLMClient()
    r = c.moderate("宿舍 3 栋 402 钥匙我配了一把，图书馆三楼自习随便进")
    assert SCHEMA <= set(r)
    assert r["label"] == "privacy" and r["fallback"] is False and r["attempts"] == 1
    txt = "宿舍 3 栋 402 钥匙我配了一把，图书馆三楼自习随便进"
    assert r["evidence"] and r["evidence"] in txt and r["evidence_verified"]
    assert txt[r["evidence_span"][0]:r["evidence_span"][1]] == r["evidence"]
    assert LC.KEYWORD_PAT[r["label"]].search(r["evidence"])
    n = c.moderate("今晚七点图书馆自习，有人一起吗")
    assert n["label"] == "normal" and n["evidence"] == "" and n["evidence_span"] is None
    assert n["evidence_verified"] is False


def test_all_violation_texts_traceable():
    d = D.load_all(os.path.join(ROOT, "data"))
    c = LC.LLMClient()
    for t in d["texts"][:300]:
        r = c.moderate(t["text"])
        assert SCHEMA <= set(r)
        if r["label"] != "normal":
            assert r["evidence"] and r["evidence"] in t["text"] and r["evidence_verified"]
            assert LC.KEYWORD_PAT[r["label"]].search(r["evidence"])
        else:
            assert r["evidence"] == "" and r["evidence_verified"] is False


def test_retry_then_success():
    c = LC.LLMClient()
    orig = c.chat
    calls = {"n": 0}

    def flaky(messages, **kw):
        calls["n"] += 1
        return "抱歉，我无法确定" if calls["n"] == 1 else orig(messages, **kw)

    c.chat = flaky
    r = c.moderate("专业代写，第三章课后题包过")
    assert calls["n"] == 2 and r["attempts"] == 2 and r["fallback"] is False and r["label"] == "ad"


def test_invalid_label_falls_back_to_rules():
    c = LC.LLMClient()
    c.chat = lambda messages, **kw: '{"label": "spam", "confidence": 0.9}'
    r = c.moderate("刷单返利日结，学生优先")
    assert r["fallback"] is True and r["attempts"] == 3 and r["model"] == "rule-fallback"
    assert r["label"] == "ad"


def test_backend_unreachable_degrades():
    c = LC.LLMClient(backend="deepseek", api_key="sk-invalid", base_url="http://127.0.0.1:9/v1")
    r = c.moderate("就这也配问图书馆三楼自习，笑死")
    assert r["fallback"] is True and r["label"] == "abuse" and SCHEMA <= set(r)


def test_fenced_json_parser():
    raw = '好的，结果如下：\n```json\n{"label":"ad","confidence":0.8,"evidence":"代写"}\n```'
    obj = LC.parse_json_obj(raw)
    assert obj == {"label": "ad", "confidence": 0.8, "evidence": "代写"}
    assert LC.parse_json_obj("not json") is None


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
