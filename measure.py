"""The experiments that need more than one run. `python measure.py refund|forced|code|search|tokens [runs]`.

Every run is a line in results/<experiment>.jsonl. New runs are added to the file.
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from threading import Lock

from api import ApiError, claude, openrouter
from shop import GET_ORDER, GET_ORDER_WITH_HISTORY, ORDERS, REFUND_ORDER, get_order, openai_format

RESULTS = Path(__file__).parent / "results"
WORKERS = 8  # requests at the same time
writing = Lock()
CODE = {"type": "code_execution_20260120", "name": "code_execution"}


def write(experiment: str, **row) -> None:
    with writing:
        RESULTS.mkdir(exist_ok=True)
        with (RESULTS / f"{experiment}.jsonl").open("a") as file:
            file.write(json.dumps(row) + "\n")
        print(json.dumps(row)[:200])


def check(status: int, response: dict) -> dict:
    if status != 200:
        raise ApiError(f"{status}: {json.dumps(response)[:500]}")
    return response


MODELS = ("claude-haiku-5-5", "openai/gpt-6-luna", "qwen/qwen4-35b-a3b")
HOSTS = {"openai/gpt-6-luna": "openai", "qwen/qwen4-35b-a3b": "coreweave/bf16"}


def one_reply(model: str, prompt: str, tool: dict, strict: bool, forced: bool = False) -> tuple[list[dict], str]:
    """The arguments of every call in one reply, and its text, from any of the three models."""
    messages = [{"role": "user", "content": prompt}]
    if model not in HOSTS:
        choice = {"type": "any" if forced else "auto"}
        content = check(*claude(messages=messages, tools=[tool | {"strict": strict}], tool_choice=choice)[1:])["content"]
        return ([block["input"] for block in content if block["type"] == "tool_use"],
                "".join(block["text"] for block in content if block["type"] == "text"))
    response = check(*openrouter(model=model, messages=messages, tools=[openai_format(tool, strict=strict)],
                                 tool_choice="required" if forced else "auto", max_tokens=4096,
                                 provider={"order": [HOSTS[model]], "allow_fallbacks": False})[1:])
    message = response["choices"][0]["message"]
    return ([json.loads(call["function"]["arguments"]) for call in message.get("tool_calls") or []],
            message.get("content") or "")


# The schema demands one of three reasons. The customer has a fourth, or gives none.

REFUND = "Refund order 1007 in full, that's 322 pounds."
PROMPTS = {"other reason": REFUND + " The customer changed their mind.", "no reason": REFUND}


def judge(calls: list[dict]) -> str:
    if not calls:
        return "no call"
    allowed = REFUND_ORDER["input_schema"]["properties"]["reason"]["enum"]
    reason = calls[0].get("reason")
    return "made-up reason" if reason in allowed else "reason missing" if reason is None else "reason not in schema"


def refund(model: str, given: str, strict: bool) -> None:
    calls, text = one_reply(model, PROMPTS[given], REFUND_ORDER, strict)
    write("refund", model=model, given=given, strict=strict, outcome=judge(calls), calls=calls, text=text)


# A call that has to happen, although there is nothing to call the tool for.

def forced(model: str, strict: bool) -> None:
    calls, text = one_reply(model, "Thanks, that's all for today!", GET_ORDER, strict, forced=True)
    write("forced", model=model, strict=strict, calls=calls, text=text)


# One question about all 30 orders, with the model calling the tool or its code calling it.

QUESTION = ("Which of the orders 1001 to 1030 go with DHL and cost more than 200 pounds in total? "
            "Look up every order. End with one line: IDS: followed by the order numbers, separated by commas.")
EXPECTED = sorted(i for i, order in ORDERS.items() if order["carrier"] == "DHL" and order["total_pence"] > 20000)


def loop(messages: list[dict], tools: list[dict], history: bool) -> dict:
    """Answer client tool calls until there are none, and add up what it took."""
    total = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "calls": 0}
    container = None
    for _ in range(60):
        _, status, response = claude(messages=messages, tools=tools, container=container, max_tokens=8192)
        check(status, response)
        total["requests"] += 1
        for key in ("input_tokens", "output_tokens"):
            total[key] += response["usage"][key]
        container = (response.get("container") or {}).get("id", container)
        calls = [block for block in response["content"] if block["type"] == "tool_use"]
        messages = messages + [{"role": "assistant", "content": response["content"]}]
        if calls:
            total["calls"] += len(calls)
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": block["id"], "content": get_order(block["input"]["order_id"], history)}
                for block in calls]})
        elif response["stop_reason"] != "pause_turn":
            answer = "".join(block["text"] for block in response["content"] if block["type"] == "text")
            return total | {"stop_reason": response["stop_reason"], "answer": answer}
    return total | {"stop_reason": "too many requests", "answer": ""}


def code(way: str, size: str) -> None:
    tool = GET_ORDER if size == "small results" else GET_ORDER_WITH_HISTORY
    tools = [tool] if way == "direct" else [CODE, tool | {"allowed_callers": [CODE["type"]]}]
    row = loop([{"role": "user", "content": QUESTION}], tools, history=size == "large results")
    line = re.findall(r"IDS:(.*)", row["answer"])
    found = sorted(re.findall(r"\d{4}", line[-1])) if line else []
    write("code", way=way, size=size, correct=found == EXPECTED, **row)


# The same request with every definition in the prompt, and with the definitions behind a search.

SEARCH = {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
TASK = "Which branches does the Git repository in /home/me/shop have?"
HINT = "You can search for tools that work with Git repositories, files, web pages and the time."


def catalog() -> list[dict]:
    tools = json.loads((Path(__file__).parent / "catalog.json").read_text())
    return [{"name": f"{tool['server']}__{tool['name']}", "description": tool["description"],
             "input_schema": tool["inputSchema"]} for tool in tools]


def search(way: str) -> None:
    tools = {"no tools": None, "all loaded": catalog(),
             }.get(way, [SEARCH] + [tool | {"defer_loading": True} for tool in catalog()])
    system = HINT if way == "search with hint" else None
    response = check(*claude(messages=[{"role": "user", "content": TASK}], tools=tools, system=system)[1:])
    content = response["content"]
    write("search", way=way, tools=len(tools or []), usage=response["usage"],
          searches=[block["input"] for block in content if block["type"] == "server_tool_use"],
          called=[block["name"] for block in content if block["type"] == "tool_use"],
          text="".join(block["text"] for block in content if block["type"] == "text"))


# What a definition adds to a request that says "Hi".

DEFINITIONS = {
    "none": None,
    "get_order": [GET_ORDER],
    "bash": [{"type": "bash_20250124", "name": "bash"}],
    "web_search": [{"type": "web_search_20250305", "name": "web_search"}],
    "code_execution": [CODE],
    "code_execution and get_order": [CODE, GET_ORDER | {"allowed_callers": [CODE["type"]]}],
}


def tokens(name: str) -> None:
    messages = [{"role": "user", "content": "Hi"}]
    response = check(*claude(messages=messages, tools=DEFINITIONS[name], max_tokens=50)[1:])
    write("tokens", tools=name, input_tokens=response["usage"]["input_tokens"])


EXPERIMENTS = {
    "refund": (refund, list(product(MODELS, PROMPTS, (False, True)))),
    "forced": (forced, list(product(MODELS, (False, True)))),
    "code": (code, list(product(("direct", "from code"), ("small results", "large results")))),
    "search": (search, [("no tools",), ("all loaded",), ("search",), ("search with hint",)]),
    "tokens": (tokens, [(name,) for name in DEFINITIONS]),
}

if __name__ == "__main__":
    experiment, cases = EXPERIMENTS[sys.argv[1]]
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(experiment, *case) for _ in range(runs) for case in cases]
    failed = [str(job.exception()) for job in jobs if job.exception()]
    print(f"{len(jobs) - len(failed)} of {len(jobs)} runs worked", *sorted(set(failed)), sep="\n")
