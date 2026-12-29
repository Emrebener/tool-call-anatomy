"""One POST per request, without an SDK, so that nothing between the code and the API is hidden."""
import json
import os
import time
from pathlib import Path

import httpx

RECORDINGS = Path(__file__).parent / "recordings"
HAIKU = "claude-haiku-5-5"
client = httpx.Client(timeout=300)


class ApiError(Exception):
    pass


def post(url: str, headers: dict, body: dict) -> tuple[int, dict]:
    """A busy provider gets more tries. Any other refusal is returned, because some are the point."""
    for attempt in range(5):
        time.sleep(4 * attempt)
        try:
            response = client.post(url, json=body, headers=headers)
            data = response.json()
        except (httpx.HTTPError, ValueError) as error:
            problem = f"{type(error).__name__}: {error}"
            continue
        # OpenRouter can report a provider's failure inside a response with status 200.
        failed = data.get("error") or (data.get("choices") or [{}])[0].get("error")
        if response.status_code in (408, 429, 500, 502, 503, 504, 529) or (failed and response.status_code == 200):
            problem = f"{response.status_code}: {failed}"
            continue
        return response.status_code, data
    raise ApiError(problem[:300])


def claude(**body) -> tuple[dict, int, dict]:
    """Request, status and response. Thinking is off, to keep the recordings short."""
    body = {"model": HAIKU, "max_tokens": 4096, "thinking": {"type": "disabled"}} | body
    body = {key: value for key, value in body.items() if value is not None}
    headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    return body, *post("https://api.anthropic.com/v1/messages", headers, body)


def openrouter(**body) -> tuple[dict, int, dict]:
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    return body, *post("https://openrouter.ai/api/v1/chat/completions", headers, body)


def without_sealed(value):
    """Search results come with text that only Anthropic can read. It would only be noise here."""
    if isinstance(value, list):
        return [without_sealed(item) for item in value]
    if isinstance(value, dict):
        return {key: "(removed)" if key.startswith("encrypted_") else without_sealed(item)
                for key, item in value.items()}
    return value


def save(name: str, exchange: tuple[dict, int, dict]) -> dict:
    """Write both sides of an exchange to recordings/<name>.json and return the response."""
    request, status, response = exchange
    file = RECORDINGS / f"{name}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    content = without_sealed({"request": request, "status": status, "response": response})
    file.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n")
    print(f"{status}  {file.relative_to(RECORDINGS.parent)}")
    return response
