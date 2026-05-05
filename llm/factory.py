"""
LLM 工厂类

根据 config.yaml 中的 llm.provider 创建对应的 LLM 实例。
"""
import logging

from llm.base import BaseLLM
from config import get_config

logger = logging.getLogger(__name__)

_PROVIDER_MAP = {
    "claude": "llm.providers.claude.ClaudeLLM",
    "kimi": "llm.providers.kimi.KimiLLM",
    "glm": "llm.providers.glm.GLMLLM",
    "deepseek": "llm.providers.deepseek.DeepSeekLLM",
}


class LLMFactory:
    """LLM 工厂：按需实例化，支持延迟加载"""

    _instance: BaseLLM = None
    _provider: str = None

    @classmethod
    def create(cls, provider: str = None) -> BaseLLM:
        """
        创建 LLM 实例。

        参数:
            provider: 指定 provider，None 则读取配置文件
        """
        if provider is None:
            provider = get_config()["llm"]["provider"]

        if provider not in _PROVIDER_MAP:
            raise ValueError(
                f"Unknown LLM provider: '{provider}'. "
                f"Available: {list(_PROVIDER_MAP.keys())}"
            )

        # 动态导入，避免未安装的包报错
        module_path, class_name = _PROVIDER_MAP[provider].rsplit(".", 1)
        try:
            import importlib
            module = importlib.import_module(module_path)
            klass = getattr(module, class_name)
            instance = klass()
            logger.info(f"LLM provider: {provider} ({klass.__name__})")
            return instance
        except ImportError as e:
            raise ImportError(
                f"Failed to import provider '{provider}': {e}. "
                f"Make sure the required package is installed."
            )
        except Exception as e:
            raise RuntimeError(f"Failed to create LLM provider '{provider}': {e}")

    @classmethod
    def get_default(cls) -> BaseLLM:
        """获取默认 LLM（单例，避免重复初始化）"""
        cfg_provider = get_config()["llm"]["provider"]
        if cls._instance is None or cls._provider != cfg_provider:
            cls._instance = cls.create(cfg_provider)
            cls._provider = cfg_provider
        return cls._instance
