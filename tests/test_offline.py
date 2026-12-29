"""What can be checked without an API key."""
import json

from measure import EXPECTED, catalog, judge
from shop import GET_ORDER, ORDERS, openai_format
from template import render


def test_the_definition_is_text_in_the_prompt():
    prompt = render([{"role": "user", "content": "Hi"}], [openai_format(GET_ORDER)])
    assert GET_ORDER["description"] in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")


def test_the_model_gets_results_in_call_order_and_no_ids():
    calls = [{"id": f"call-{i}", "function": {"name": "get_order", "arguments": {"order_id": i}}} for i in "ab"]
    prompt = render([
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "call-b", "content": "second"},
        {"role": "tool", "tool_call_id": "call-a", "content": "first"},
    ], [])
    assert prompt.index("first") < prompt.index("second")
    assert "call-a" not in prompt


def test_judge():
    assert judge([]) == "no call"
    assert judge([{"reason": "damaged"}]) == "made-up reason"
    assert judge([{"reason": "changed_mind"}]) == "reason not in schema"
    assert judge([{}]) == "reason missing"


def test_orders():
    assert len(ORDERS) == 30
    assert EXPECTED == ["1011", "1012", "1019"]


def test_catalog_names_are_unique_and_valid():
    names = [tool["name"] for tool in catalog()]
    assert len(set(names)) == len(names)
    assert all(len(name) <= 128 for name in names)
    assert json.dumps(catalog())
