"""
GLM (智谱 AI) Provider — 兼容 OpenAI 接口
"""
import logging

from llm.base import BaseLLM
from config import get_api_key, get_config

logger = logging.getLogger(__name__)


class GLMLLM(BaseLLM):

    def __init__(self):
        from openai import OpenAI
        cfg = get_config()["llm"]["glm"]
        self.model = cfg.get("model", "glm-4-flash")
        self.client = OpenAI(
            api_key=get_api_key("glm"),
            base_url=cfg.get("base_url", "https://open.bigmodel.cn/api/paas/v4"),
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
        return "glm"
