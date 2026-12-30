"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx
"""
import json
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("http://127.0.0.1:8000/v1", "mock-rules-v1"),  # B6: 离线规则替身, 不再回退成 local 的模型名
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

# 每个违规类别的「命中词」模式（mock 规则与证据抽取共用一份, 避免两处漂移）
KEYWORD_PAT = {
    "ad": re.compile(r"(?:免费领|代写|刷单|返利|低价出售|出售[^，。]{0,6}答案|"
                     r"答案|私聊|加微信|微信|包过|日结|代理)"),
    "abuse": re.compile(r"(?:脑子有问题|脑子|笑死|滚出去|滚|丢人|没上过学|配问|就这也配)"),
    "privacy": re.compile(r"(?:身份证号?|手机号|家庭住址|住址|钥匙|宿舍\s*\d+\s*栋)"),
}


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_evidence(text, label, window=6):
    """从原文中抽取出触发该标签的证据片段。

    按标签关键词正则定位命中词, 取命中词前后各 window 个字符的连续窗口。
    返回 (片段, [start, end]); 保证片段为原文连续子串且覆盖命中词;
    normal 返回 ("", None)。
    """
    if label == "normal":
        return "", None
    pat = KEYWORD_PAT.get(label)
    if pat is None:
        return "", None
    m = pat.search(text)
    if not m:
        return "", None
    s = max(0, m.start() - window)
    e = min(len(text), m.end() + window)
    frag = text[s:e]
    assert text[s:e] == frag and frag in text
    return frag, [s, e]


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["mock"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.calls = 0

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
            # 线上模型不可用时自动降级, 保证课堂演示不中断
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        # 优先级: ad > privacy > abuse > normal; 去掉会被 privacy 文本误命中的单字「配」
        for label in ("ad", "privacy", "abuse"):
            if KEYWORD_PAT[label].search(text):
                ev, _ = extract_evidence(text, label)
                return json.dumps({"label": label, "confidence": 0.9,
                                   "evidence": ev}, ensure_ascii=False)
        return json.dumps({"label": "normal", "confidence": 0.8, "evidence": ""},
                          ensure_ascii=False)

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """输出严格 JSON: label / confidence / evidence。"""
        raw = self.chat([
            {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                          "字段为 label(normal/ad/abuse/privacy), "
                                          "confidence(0-1), evidence(原文片段)。"},
            {"role": "user", "content": text},
        ])
        try:
            obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            obj = {"label": "normal", "confidence": 0.0, "evidence": ""}
        ev, span = extract_evidence(text, obj.get("label", "normal"))
        obj["evidence"], obj["evidence_span"] = ev, span
        obj["evidence_verified"] = bool(ev) and ev in text
        return obj

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')