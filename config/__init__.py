"""全局配置加载器"""
import os
from pathlib import Path
import yaml
from dotenv import load_dotenv

load_dotenv()

_ROOT = Path(__file__).parent.parent
_CONFIG_PATH = _ROOT / "config" / "config.yaml"


def load_config() -> dict:
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# 全局单例
_cfg = None


def get_config() -> dict:
    global _cfg
    if _cfg is None:
        _cfg = load_config()
    return _cfg


def get_api_key(provider: str) -> str:
    mapping = {
        "claude": "ANTHROPIC_API_KEY",
        "kimi": "KIMI_API_KEY",
        "glm": "GLM_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
    }
    env_key = mapping.get(provider)
    if not env_key:
        raise ValueError(f"Unknown provider: {provider}")
    val = os.getenv(env_key, "")
    if not val:
        raise EnvironmentError(f"Missing env var: {env_key}")
    return val
