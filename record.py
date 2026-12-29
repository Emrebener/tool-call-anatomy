"""Record one exchange of each kind. `python record.py` runs all of them, `python record.py text call` some."""
import sys
from concurrent.futures import ThreadPoolExecutor

from api import RECORDINGS, claude, openrouter, save
from shop import GET_ORDER, REFUND_ORDER, get_order, openai_format
from template import render

QWEN = "qwen/qwen4-35b-a3b"
LUNA = "openai/gpt-6-luna"
# Most hosts of this model put a raw prompt into a chat message of their own, or drop the special tokens from
# the answer. This one does neither.
QWEN_HOST = {"order": ["coreweave/bf16"], "allow_fallbacks": False}


def ask(text: str) -> dict:
    return {"role": "user", "content": text}


def results(response: dict) -> dict:
    """The user message that answers every client tool call in a Claude response."""
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": block["id"], "content": get_order(**block["input"])}
        for block in response["content"] if block["type"] == "tool_use"]}


def text() -> None:
    """The same question as raw text and through the chat API, on an open model."""
    messages, tools = [ask("Where is order 1007?")], [openai_format(GET_ORDER)]
    prompt = render(messages, tools)
    (RECORDINGS / "text").mkdir(parents=True, exist_ok=True)
    (RECORDINGS / "text" / "prompt.txt").write_text(prompt)
    options = {"model": QWEN, "max_tokens": 300, "provider": QWEN_HOST}
    save("text/raw", openrouter(prompt=prompt, **options))
    save("text/api", openrouter(messages=messages, tools=tools, reasoning={"enabled": False}, **options))


def call() -> None:
    """One client tool, from the question to the answer, on Claude. The first half again on GPT-6 Luna."""
    messages = [ask("Where is order 1007?")]
    first = save("call/1-question", claude(messages=messages, tools=[GET_ORDER]))
    messages += [{"role": "assistant", "content": first["content"]}, results(first)]
    save("call/2-result", claude(messages=messages, tools=[GET_ORDER]))
    save("call/openai-format", openrouter(model=LUNA, messages=messages[:1], tools=[openai_format(GET_ORDER)]))


def provided() -> None:
    """A tool that the provider defines and we run. The definition is only its type and name."""
    save("provided/bash", claude(messages=[ask("Which files are in the current folder?")],
                                 tools=[{"type": "bash_20250124", "name": "bash"}]))


def choice() -> None:
    """Forcing a call that makes no sense, and a newer model that refuses to be forced."""
    messages, tools = [ask("Thanks, that's all for today!")], [GET_ORDER]
    save("choice/auto", claude(messages=messages, tools=tools))
    save("choice/any", claude(messages=messages, tools=tools, tool_choice={"type": "any"}))
    save("choice/any-strict", claude(messages=messages, tools=[GET_ORDER | {"strict": True}],
                                     tool_choice={"type": "any"}))
    save("choice/any-sonnet", claude(messages=messages, tools=tools, tool_choice={"type": "any"},
                                     model="claude-sonnet-5-6", thinking=None))


def server() -> None:
    """Two tools that the provider runs. One request each."""
    save("server/web-search", claude(
        messages=[ask("What is the latest stable release of PostgreSQL? Search the web.")],
        tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]))
    save("server/code-execution", claude(
        messages=[ask("Run code to find the SHA-256 hash of the word tool.")],
        tools=[{"type": "code_execution_20260120", "name": "code_execution"}]))


def mixed() -> None:
    """A server tool and a client tool in one reply, so the turn is split over two responses."""
    messages = [ask("Do these two at the same time, in parallel: look up order 1007, and fetch "
                    "https://example.com and tell me its heading.")]
    tools = [GET_ORDER, {"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 2}]
    first = save("mixed/1-question", claude(messages=messages, tools=tools))
    if first["stop_reason"] == "tool_use":
        messages += [{"role": "assistant", "content": first["content"]}, results(first)]
        save("mixed/2-result", claude(messages=messages, tools=tools))


def parallel() -> None:
    """Three calls in one reply. The results go back in reverse, so only the ids connect them."""
    messages = [ask("What is the status of orders 1007, 1008 and 1009?")]
    first = save("parallel/1-question", claude(messages=messages, tools=[GET_ORDER]))
    answer = results(first)
    answer["content"].reverse()
    messages += [{"role": "assistant", "content": first["content"]}, answer]
    save("parallel/2-reversed-results", claude(messages=messages, tools=[GET_ORDER]))


def unanswered() -> None:
    """A call without its result."""
    messages = [ask("Refund order 1007, 322 pounds. It arrived damaged.")]
    first = save("unanswered/1-question", claude(messages=messages, tools=[REFUND_ORDER]))
    messages += [{"role": "assistant", "content": first["content"]}, ask("Is it done?")]
    save("unanswered/2-no-result", claude(messages=messages, tools=[REFUND_ORDER]))


ALL = [text, call, provided, choice, server, mixed, parallel, unanswered]

if __name__ == "__main__":
    chosen = sys.argv[1:] or [step.__name__ for step in ALL]
    with ThreadPoolExecutor() as pool:
        jobs = {step.__name__: pool.submit(step) for step in ALL if step.__name__ in chosen}
    for name, job in jobs.items():
        if job.exception():
            print(f"{name} failed: {job.exception()!r}")
