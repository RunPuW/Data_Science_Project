"""
Unified LLM factory across Azure AI Foundry (DeepSeek/Kimi/Grok)
and Azure OpenAI Service (o4-mini, gpt-*).

All models live under the same Azure resource but use different SDKs.
"""
import os, warnings

from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, ChatOpenAI

load_dotenv()

# max_completion_tokens must be passed via model_kwargs for Azure OpenAI reasoning models
warnings.filterwarnings("ignore", message=r".*max_completion_tokens.*should be specified explicitly.*")

# Azure AI Foundry endpoint (DeepSeek, Kimi, Grok)
FOUNDRY_ENDPOINT = "https://jiaxi-mcsi3q1s-eastus2.services.ai.azure.com/openai/v1/"

# Azure OpenAI Service endpoint (o4-mini, gpt-4o-mini)
AZURE_OPENAI_ENDPOINT = "https://jiaxi-mcsi3q1s-eastus2.cognitiveservices.azure.com/"
AZURE_OPENAI_API_VER = "2024-12-01-preview"

# Model registry
LLM_REGISTRY = {
    # Azure AI Foundry (OpenAI-compatible /v1 endpoint)
    "deepseek-v3.2": {
        "kind": "foundry",
        "deployment": "DeepSeek-V3.2",
        "is_reasoning": False,
    },
    "kimi-k2.5": {
        "kind": "foundry",
        "deployment": "Kimi-K2.5",
        "is_reasoning": True,  # uses hidden reasoning tokens
    },
    "grok-4-fast-reasoning": {
        "kind": "foundry",
        "deployment": "grok-4-fast-reasoning",
        "is_reasoning": True,
    },
    # Azure OpenAI Service (classic endpoint)
    "o4-mini": {
        "kind": "azure_openai",
        "deployment": "o4-mini",
        "is_reasoning": True,
    },
    "gpt-4o-mini": {
        "kind": "azure_openai",
        "deployment": "gpt-4o-mini",
        "is_reasoning": False,
    },
    "gpt-5.2": {
        "kind": "azure_openai",
        "deployment": os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2-chat"),
        "is_reasoning": False,
        "no_temperature": True,  # only default (1) supported
        "use_completion_tokens": True,  # hidden reasoning tokens, needs max_completion_tokens
        "min_completion_tokens": 16384,  # hidden reasoning tokens consume budget
    },
}


def make_llm(model_key: str, max_tokens: int = 64, temperature: float = 0.0):
    """Returns a LangChain LLM client.

    Reasoning models (o4-mini, grok-4-fast-reasoning):
      - use max_completion_tokens (auto-handled by LangChain via model_kwargs)
      - do not support temperature; silently dropped
      - max_tokens bumped up because reasoning consumes hidden tokens
    """
    if model_key not in LLM_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_key}. Available: {list(LLM_REGISTRY.keys())}"
        )

    cfg = LLM_REGISTRY[model_key]
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("AZURE_OPENAI_API_KEY not set in env")

    is_reasoning = cfg["is_reasoning"]
    use_completion = cfg.get("use_completion_tokens", False)
    min_completion = cfg.get("min_completion_tokens", 0)

    if is_reasoning:
        effective_max = 16000
    elif use_completion:
        effective_max = max(max_tokens, min_completion)
    else:
        effective_max = max_tokens

    no_temp = cfg.get("no_temperature", False)

    if cfg["kind"] == "foundry":
        kwargs = {
            "model": cfg["deployment"],
            "base_url": FOUNDRY_ENDPOINT,
            "api_key": api_key,
            "max_tokens": effective_max,
            "max_retries": 6,
        }
        if not is_reasoning and not no_temp:
            kwargs["temperature"] = temperature
            kwargs["seed"] = 42
        return ChatOpenAI(**kwargs)

    elif cfg["kind"] == "azure_openai":
        kwargs = {
            "azure_endpoint": AZURE_OPENAI_ENDPOINT,
            "azure_deployment": cfg["deployment"],
            "api_version": AZURE_OPENAI_API_VER,
            "api_key": api_key,
            "max_retries": 6,
        }
        if is_reasoning or use_completion:
            kwargs["model_kwargs"] = {"max_completion_tokens": effective_max}
        else:
            kwargs["max_tokens"] = effective_max
            if not no_temp:
                kwargs["temperature"] = temperature
                kwargs["seed"] = 42
        return AzureChatOpenAI(**kwargs)

    else:
        raise RuntimeError(f"Unknown kind: {cfg['kind']}")
