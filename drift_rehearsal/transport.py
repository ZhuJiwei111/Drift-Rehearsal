"""Configurable OpenAI-compatible Judge transport and explicit capability profiles."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from urllib.parse import urlsplit
import requests

PROFILES = {
    "qwen": set(),
    "openai": {"top_k", "chat_template_kwargs", "seed"},
    "gemini": {"top_k", "chat_template_kwargs", "seed"},
}
CONFIG_FIELDS = {"profile", "response_mode", "parameters", "omit_parameters",
                 "timeout", "max_retries", "api_key_env"}

def add_judge_options(parser):
    parser.add_argument("--judge-profile", choices=tuple(PROFILES),
                        help="Request capability preset (default: qwen, or config profile)")
    parser.add_argument("--judge-config", type=Path,
                        help="JSON request configuration; credentials stay in environment variables")

class LLMClient:
    def __init__(self, channel, model, *, api_url, api_key=None, timeout=600,
                 profile=None, config=None):
        if channel != "openai":
            raise ValueError("Use an OpenAI-compatible chat/completions endpoint")
        settings = json.loads(Path(config).read_text()) if isinstance(config, (str, Path)) else copy.deepcopy(config or {})
        if not isinstance(settings, dict) or set(settings) - CONFIG_FIELDS:
            raise ValueError("Unknown or invalid Judge configuration fields")
        self.profile = profile or settings.get("profile", "qwen")
        if self.profile not in PROFILES:
            raise ValueError("Unknown Judge profile: " + str(self.profile))
        self.response_mode = settings.get("response_mode", "json_schema")
        if self.response_mode not in ("json_schema", "json_object", "prompt"):
            raise ValueError("response_mode must be json_schema, json_object or prompt")
        self.parameters = settings.get("parameters", {})
        if not isinstance(self.parameters, dict):
            raise ValueError("Judge parameters must be an object")
        reserved = {"model", "messages", "response_format", "stream", "api_key", "authorization", "headers"}
        if set(self.parameters) & reserved:
            raise ValueError("Use dedicated Judge settings for model, format and credentials")
        omitted = settings.get("omit_parameters", [])
        if not isinstance(omitted, list) or any(not isinstance(k, str) or k in reserved for k in omitted):
            raise ValueError("omit_parameters must list request parameter names")
        self.omitted = PROFILES[self.profile] | set(omitted)
        self.timeout = settings.get("timeout", timeout)
        self.max_retries = settings.get("max_retries", 0)
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)) or self.timeout <= 0:
            raise ValueError("Judge timeout must be positive")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        self.model = model
        base = api_url.rstrip("/")
        self.url = base if base.endswith("/chat/completions") else base + "/chat/completions"
        if urlsplit(self.url).scheme not in ("http", "https"):
            raise ValueError("Expected an http(s) Judge URL")
        key_env = settings.get("api_key_env", "JUDGE_API_KEY")
        if not isinstance(key_env, str) or not key_env:
            raise ValueError("api_key_env must be an environment variable name")
        self.key = api_key if api_key is not None else os.environ.get(key_env)
        self.last_request_settings = {}

    def describe(self):
        """Return the nonsecret settings that define a resumable evaluation."""
        return {"model": self.model, "api_url": self.url, "profile": self.profile,
                "response_mode": self.response_mode, "parameters": self.parameters,
                "omit_parameters": sorted(self.omitted), "timeout": self.timeout,
                "max_retries": self.max_retries}

    def prepare(self, payload):
        """Adapt request capabilities explicitly; never silently retry another protocol."""
        payload = copy.deepcopy(payload)
        schema = payload.get("response_format", {}).get("json_schema")
        for key in self.omitted:
            payload.pop(key, None)
        for key, value in self.parameters.items():
            if value is None:
                payload.pop(key, None)
            else:
                payload[key] = value
        if schema and self.response_mode != "json_schema":
            contract = "Return one JSON object satisfying this response schema: " + json.dumps(schema["schema"])
            for message in reversed(payload["messages"]):
                if message["role"] == "user":
                    if isinstance(message["content"], str):
                        message["content"] += "\n" + contract
                    else:
                        message["content"].append({"type": "text", "text": contract})
                    break
            if self.response_mode == "json_object":
                payload["response_format"] = {"type": "json_object"}
            else:
                payload.pop("response_format", None)
        self.last_request_settings = {key: value for key, value in payload.items()
                                      if key not in ("messages", "model", "response_format")}
        self.last_request_settings["response_mode"] = self.response_mode if schema else "text"
        if schema:
            self.last_request_settings["schema"] = schema["name"]
        return payload

    def complete(self, payload):
        payload = self.prepare(payload)
        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(self.url, json=payload, headers=headers, timeout=(10, self.timeout))
                response.raise_for_status()
                break
            except requests.RequestException as exc:
                status = exc.response.status_code if exc.response is not None else None
                retryable = isinstance(exc, (requests.Timeout, requests.ConnectionError)) or status == 429 or (status is not None and 500 <= status < 600)
                if not retryable or attempt == self.max_retries:
                    raise
                time.sleep(min(2 ** attempt, 30))
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise RuntimeError("Incomplete Judge response: " + str(choice.get("finish_reason")))
        content = choice["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty Judge response")
        return SimpleNamespace(content=content)

    def chat(self, messages, *, images=None, temperature=0, top_p=1, max_tokens=2048, extra_payload=None):
        messages = copy.deepcopy(messages)
        if images:
            for message in reversed(messages):
                if message["role"] == "user":
                    content = message["content"]
                    parts = [{"type": "image_url", "image_url": {"url": "data:" + mime + ";base64," + data}}
                             for data, mime in images]
                    message["content"] = parts + ([{"type": "text", "text": content}] if isinstance(content, str) else content)
                    break
            else:
                raise ValueError("No user message for images")
        payload = dict(model=self.model, messages=messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        payload.update(extra_payload or {})
        return self.complete(payload)
