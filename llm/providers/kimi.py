"""
Kimi (Moonshot AI) Provider — 兼容 OpenAI 接口
"""
import logging

from llm.base import BaseLLM
from config import get_api_key, get_config

logger = logging.getLogger(__name__)


class KimiLLM(BaseLLM):

    def __init__(self):
        from openai import OpenAI
        cfg = get_config()["llm"]["kimi"]
        self.model = cfg.get("model", "moonshot-v1-8k")
        self.client = OpenAI(
            api_key=get_api_key("kimi"),
            base_url=cfg.get("base_url", "https://api.moonshot.cn/v1"),
        )

    def chat(self, messages: list[dict], **kwargs) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=kwargs.get("max_tokens", 2048),
            temperature=kwargs.get("temperature", 0.3),
        )
        return response.choices[0].message.content

    def name(self) -> str:
        return "kimi"
