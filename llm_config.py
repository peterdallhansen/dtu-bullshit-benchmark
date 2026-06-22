import os
from pathlib import Path

from langchain_openai import ChatOpenAI

DEFAULT_AZURE_OPENAI_BASE_URL = "https://zaif.cognitiveservices.azure.com/openai/v1"
DEFAULT_AZURE_OPENAI_MODEL = "gpt-5.1"
ENV_FILE_PATH = Path(__file__).resolve().parent / ".env"


def create_default_llm(temperature=0.0):
    config = _load_project_env()
    api_key = _get_config_value(
        config, "AZURE_OPENAI_API_KEY", "VITE_AZURE_OPENAI_API_KEY"
    )
    base_url = _normalize_base_url(
        _get_config_value(config, "AZURE_OPENAI_BASE_URL", "VITE_AZURE_OPENAI_BASE_URL")
        or DEFAULT_AZURE_OPENAI_BASE_URL
    )
    model = (
        _get_config_value(config, "AZURE_OPENAI_MODEL", "VITE_AZURE_OPENAI_MODEL")
        or DEFAULT_AZURE_OPENAI_MODEL
    )

    if not api_key:
        raise ValueError("Missing Azure OpenAI API key in environment or .env file.")

    return _create_llm(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
    )


def load_benchmark_models(temperature=0.0):
    config = _load_project_env()
    benchmark_config = _load_project_env_file()
    models = []

    for index in range(1, 10):
        name = benchmark_config.get(f"BENCHMARK_MODEL_{index}_NAME")
        if not name or "#" in name:
            continue

        base_url = _normalize_base_url(
            benchmark_config.get(f"BENCHMARK_MODEL_{index}_BASE_URL")
            or DEFAULT_AZURE_OPENAI_BASE_URL
        )
        api_key = benchmark_config.get(
            f"BENCHMARK_MODEL_{index}_API_KEY"
        ) or _get_config_value(
            config, "AZURE_OPENAI_API_KEY", "VITE_AZURE_OPENAI_API_KEY"
        )

        if not api_key:
            raise ValueError(f"Missing API key for BENCHMARK_MODEL_{index}.")

        models.append(
            _create_llm(
                api_key=api_key,
                base_url=base_url,
                model=name,
                temperature=temperature,
            )
        )

    if models:
        return models

    return [create_default_llm(temperature=temperature)]


def _create_llm(api_key, base_url, model, temperature):
    return ChatOpenAI(
        api_key=api_key,
        model=model,
        temperature=temperature,
        base_url=base_url,
        default_headers={"api-key": api_key},
    )


def _load_project_env():
    config = dict(os.environ)
    for key, value in _load_project_env_file().items():
        if key not in config:
            config[key] = value

    return config


def _load_project_env_file():
    config = {}

    if ENV_FILE_PATH.exists():
        for line in ENV_FILE_PATH.read_text(encoding="utf-8").splitlines():
            stripped_line = line.strip()
            if (
                not stripped_line
                or stripped_line.startswith("#")
                or "=" not in stripped_line
            ):
                continue

            key, value = stripped_line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if key:
                config[key] = value

    return config


def _get_config_value(config, *names):
    for name in names:
        value = config.get(name)
        if value:
            return value
    return None


def _normalize_base_url(base_url):
    normalized = base_url.rstrip("/")
    for suffix in ("/chat/completions", "/responses"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
            break
    return normalized
