"""OpenAI-compatible LLM client with disk cache and usage accounting."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ROOT, load_config


class LLMClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        cache_path: str | Path | None = None,
        usage_path: str | Path | None = None,
    ):
        cfg = load_config()["llm"]
        self.model = model or os.environ.get("TRIAGE_LLM_MODEL") or cfg["model"]
        self.base_url = (base_url or os.environ.get("TRIAGE_LLM_BASE_URL") or cfg["base_url"]).rstrip("/")
        self.api_key = (api_key or os.environ.get("TRIAGE_LLM_API_KEY")
                        or os.environ.get("OPENAI_API_KEY") or "")
        self.max_tokens = cfg["max_tokens"]
        self.temperature = cfg["temperature"]
        self.cache_path = Path(cache_path or ROOT / "data" / "llm_cache.jsonl")
        self.usage_path = Path(usage_path or ROOT / "data" / "llm_usage.jsonl")
        self.cache: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.calls = 0
        self.cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path.is_file():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec
                except json.JSONDecodeError:
                    continue

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> tuple[str, dict]:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature,
        }
        key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        with self._lock:
            if key in self.cache:
                self.cache_hits += 1
                rec = self.cache[key]
                return rec["content"], rec.get("usage", {})
        if not self.api_key or not self.model:
            raise RuntimeError("未配置免费 API：请设置 TRIAGE_LLM_API_KEY 与 TRIAGE_LLM_MODEL（见 README）")

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err: Exception | None = None
        base_tokens = max_tokens or self.max_tokens
        for attempt, tokens in enumerate((base_tokens, max(base_tokens, 4000))):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body if attempt == 0 else json.dumps({**payload, "max_tokens": tokens}).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                content = (data["choices"][0]["message"].get("content") or "").strip()
                usage = data.get("usage", {})
                rec = {"key": key, "model": self.model, "content": content, "usage": usage}
                with self._lock:
                    self.calls += 1
                    self.prompt_tokens += usage.get("prompt_tokens", 0)
                    self.completion_tokens += usage.get("completion_tokens", 0)
                    self.cache[key] = rec
                    self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.cache_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    with self.usage_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "model": self.model, **usage}, ensure_ascii=False) + "\n")
                if content:
                    return content, usage
                last_err = RuntimeError("模型返回空 content（可能 reasoning 用尽 max_tokens）")
            except Exception as exc:
                last_err = exc
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM 调用失败: {last_err}")


def extract_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"响应中没有 JSON 对象: {text[:200]}")
    return json.loads(cleaned[start : end + 1])
