"""Optional Anthropic Claude integration (the sole generative AI provider).

The core NARRAFORGE engine runs 100% offline without Claude or any AI provider.
Users who opt in must supply their own ANTHROPIC_API_KEY and are subject to
their Anthropic account rate limits and billing quotas.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-20250514"


@dataclass(frozen=True)
class ClaudeResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int


class ClaudeSceneAssistant:
    """Strictly optional helper that asks Anthropic Claude to draft scene YAML or motion keyframes."""

    provider_name = "anthropic_claude"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_CLAUDE_MODEL,
        max_tokens: int = 1500,
    ) -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model
        self.max_tokens = max_tokens

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate_scene_yaml(self, creative_brief: str, timeout: int = 30) -> ClaudeResponse:
        if not self.api_key:
            raise RuntimeError(
                "Anthropic Claude is optional and not configured. "
                "Set ANTHROPIC_API_KEY to use ai-assist, or author scene YAML directly offline."
            )

        system_prompt = (
            "You are a NARRAFORGE scene architect. Return ONLY valid NARRAFORGE scene YAML "
            "using layers (background, parallax, mesh3d, character, chart, shape, text, particles), "
            "keyframes [{t, v, easing}], camera, lights, and post_effects. No markdown fences."
        )
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": creative_brief}],
        }
        req = urllib.request.Request(
            ANTHROPIC_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Anthropic API error ({exc.code}): {err_body}") from exc

        blocks = body.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = body.get("usage", {})
        return ClaudeResponse(
            text=text.strip(),
            model=body.get("model", self.model),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
        )
