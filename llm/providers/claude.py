"""
Claude (Anthropic) Provider
"""
import logging

from llm.base import BaseLLM
from config import get_api_key, get_config

logger = logging.getLogger(__name__)


class ClaudeLLM(BaseLLM):

    def __init__(self):
        import anthropic
        cfg = get_config()["llm"]["claude"]
        self.model = cfg.get("model", "claude-sonnet-4-6")
        self.client = anthropic.Anthropic(api_key=get_api_key("claude"))

    def chat(self, messages: list[dict], **kwargs) -> str:
        # 拆分 system 和 user 消息（Anthropic API 独立传 system）
        system_msgs = [m["content"] for m in messages if m["role"] == "system"]
        user_msgs = [m for m in messages if m["role"] != "system"]

        params = {
            "model": self.model,
            "max_tokens": kwargs.get("max_tokens", 2048),
            "messages": user_msgs,
        }
        if system_msgs:
            params["system"] = "\n\n".join(system_msgs)

        response = self.client.messages.create(**params)
        return response.content[0].text

    def name(self) -> str:
        return "claude"
