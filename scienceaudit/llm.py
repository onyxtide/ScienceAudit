"""Unified LLM JSON caller supporting vLLM (Nebius/Colab), OpenAI-compatible APIs, and Gemini."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class LLMRoute:
    provider: str  # "vllm" | "openai" | "gemini"
    model: str
    api_key: str = ""
    api_base: Optional[str] = None
    enable_thinking: bool = False
    max_tokens: int = 4096
    temperature: float = 0.0


def parse_json_lenient(raw_text: str) -> Any:
    """Strip thinking tags/markdown fences and extract the final valid JSON object."""
    text = (raw_text or "").strip()
    # Strip Qwen3 <think>...</think> and Gemma 4 <|channel>thought...<channel|>
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.DOTALL).strip()

    if "<think>" in text or "<|channel>thought" in text:
        raise ValueError("Model output truncated inside thinking block before emitting JSON; raise --max-tokens or disable thinking.")

    # Strip ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass

    # Try full parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Scan for last complete JSON object
    decoder = json.JSONDecoder()
    best_obj = None
    for idx, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                if isinstance(obj, dict):
                    best_obj = obj
            except json.JSONDecodeError:
                continue
    if best_obj is not None:
        return best_obj
    raise ValueError(f"Could not parse JSON object from LLM response: {text[-400:]}")


def call_llm_json(route: LLMRoute, system_prompt: str, user_prompt: str, timeout: int = 180) -> Dict[str, Any]:
    """Call an LLM route and return a parsed JSON dictionary."""
    provider = route.provider.lower().strip()

    if provider == "gemini":
        api_key = route.api_key or os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY for provider='gemini'")
        model_path = route.model if route.model.startswith("models/") else f"models/{route.model}"
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent?key={api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": route.temperature,
                "maxOutputTokens": route.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
        raw = "".join(p.get("text", "") for p in parts)
        parsed = parse_json_lenient(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object from Gemini")
        return parsed

    # OpenAI-compatible or local/Nebius vLLM endpoint
    base = (route.api_base or ("http://127.0.0.1:8000/v1" if provider == "vllm" else "https://api.openai.com/v1")).rstrip("/")
    url = f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if route.api_key:
        headers["Authorization"] = f"Bearer {route.api_key}"

    payload: Dict[str, Any] = {
        "model": route.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": route.temperature,
        "max_tokens": route.max_tokens,
    }

    # For vLLM running Qwen3 / Gemma 4, explicitly control thinking mode to prevent TRUNCATED_THOUGHT
    low_m = route.model.lower()
    if provider == "vllm" or "127.0.0.1" in base or "localhost" in base or "nebius" in base:
        if "qwen3" in low_m or "gemma-4" in low_m:
            payload["chat_template_kwargs"] = {"enable_thinking": route.enable_thinking}
        if not route.enable_thinking:
            payload["response_format"] = {"type": "json_object"}
    else:
        payload["response_format"] = {"type": "json_object"}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        # Fallback retry without response_format / chat_template_kwargs if endpoint rejects them
        if exc.code == 400 and ("response_format" in body or "chat_template_kwargs" in body):
            payload.pop("response_format", None)
            payload.pop("chat_template_kwargs", None)
            req2 = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                data = json.loads(resp2.read().decode("utf-8"))
        else:
            raise RuntimeError(f"LLM HTTP {exc.code} at {url}: {body[:400]}") from exc

    msg = ((data.get("choices") or [{}])[0].get("message")) or {}
    raw = str(msg.get("content") or "")
    parsed = parse_json_lenient(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from LLM")
    return parsed
