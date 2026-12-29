"""Print the tables behind the post, from the files in results/."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def rows(name: str, *keys: str) -> dict:
    groups = defaultdict(list)
    for line in (Path(__file__).parent / "results" / f"{name}.jsonl").read_text().splitlines():
        row = json.loads(line)
        groups[tuple(row[key] for key in keys)].append(row)
    return dict(sorted(groups.items(), key=str))


print("refund: what happened to the reason")
for key, runs in rows("refund", "given", "model", "strict").items():
    print(" ", key, dict(Counter(run["outcome"] for run in runs)))

print("forced: the arguments of the first call, and how many calls")
for key, runs in rows("forced", "model", "strict").items():
    print(" ", key, dict(Counter(json.dumps(run["calls"][0]) if run["calls"] else "no call" for run in runs)),
          "calls:", dict(Counter(len(run["calls"]) for run in runs)))

print("code: means per run")
for key, runs in rows("code", "size", "way").items():
    print(" ", key, f"{sum(run['correct'] for run in runs)}/{len(runs)} correct",
          {name: round(mean(run[name] for run in runs)) for name in ("requests", "calls", "input_tokens", "output_tokens")})

print("search: the first reply")
for key, runs in rows("search", "way").items():
    tokens = [run["usage"]["input_tokens"] for run in runs]
    print(" ", key, f"{min(tokens)}-{max(tokens)} input tokens, mean {mean(tokens):.0f},",
          sum(bool(run["searches"]) for run in runs), "searched,", dict(Counter(str(run["called"]) for run in runs)))

print("tokens: a request that says Hi")
for key, runs in rows("tokens", "tools").items():
    print(" ", key, runs[0]["input_tokens"])
