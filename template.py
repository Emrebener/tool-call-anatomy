"""Qwen4's own chat template, which turns messages and tools into the text that the model gets."""
import json
from pathlib import Path

import httpx
import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

COMMIT = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
URL = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/{COMMIT}/tokenizer-compat/chat_template.jinja"
CACHE = Path(__file__).parent / "cache" / "qwen4.jinja"


def source() -> str:
    if not CACHE.exists():
        text = httpx.get(URL, follow_redirects=True).raise_for_status().text
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(text)
    # These two tags mark text for training. They print nothing, and only Hugging Face's Jinja knows them.
    return CACHE.read_text().replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")


def fail(message: str):
    raise jinja2.TemplateError(message)


def render(messages: list[dict], tools: list[dict]) -> str:
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    environment.globals["raise_exception"] = fail
    return environment.from_string(source()).render(
        messages=messages, tools=tools, add_generation_prompt=True, enable_thinking=False)
