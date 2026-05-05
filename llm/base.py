"""
LLM 抽象接口

所有 LLM Provider 必须实现此接口。
messages 格式统一遵循 OpenAI Chat Completions 标准。
"""
from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """LLM 抽象基类"""

    @abstractmethod
    def chat(self, messages: list[dict], **kwargs) -> str:
        """
        发送对话请求，返回模型回复文本。

        参数:
            messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
            **kwargs: 透传给具体 provider（temperature, max_tokens 等）
        """

    @abstractmethod
    def name(self) -> str:
        """返回 provider 标识，如 'claude', 'kimi'"""

    def simple_chat(self, user_prompt: str, system_prompt: str = "") -> str:
        """快捷方法：单轮对话"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.chat(messages)
