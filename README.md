# tool-call-anatomy

Recorded tool calls, from the text that a model writes to the tools that a provider runs. They are
explained in [The Anatomy of Agentic Tool Calling](https://emrebener.com/blogs/data-and-ai/ai-and-ml/the-anatomy-of-agentic-tool-calling).

The tools belong to a made-up shop with 30 orders. Nothing is hidden behind an SDK: every request is one
POST, and both sides of it are saved.

## What is recorded

One exchange of each kind is in `recordings/`, made on 2026-12-29:

| Folder | What it shows |
| --- | --- |
| `text` | The same question to Qwen4 35B as raw text and through the chat API |
| `call` | One tool call on Claude Haiku 5.5, from the question to the answer. The call again on GPT-6 Luna |
| `provided` | A tool that Anthropic defines and your code runs |
| `choice` | Forcing a call that makes no sense, with and without `strict` |
| `server` | A web search and a code execution that the provider runs inside one request |
| `mixed` | A server tool and a client tool in one reply |
| `parallel` | Three calls in one reply |
| `unanswered` | What the API says when a call gets no result |

Fields that start with `encrypted_` are removed from the web search recording.

## What is measured

`results/` has a line for every run of the experiments that need more than one. `uv run python summary.py`
prints the totals:

| Experiment | Question | Runs |
| --- | --- | --- |
| `refund` | What do models do when the schema doesn't have the right reason, or the user gives none? | 240 |
| `forced` | Which arguments do models write for a call that they have to make for no reason? | 120 |
| `code` | 30 lookups, called by the model or by code that the model writes: which takes fewer tokens? | 24 |
| `search` | 61 real tools, loaded or behind a search: what does it cost, and is the right one found? | 80 |
| `tokens` | How many tokens does a definition add? | 6 |

They cover three cheap models and one easy job each, so they show what can happen and not how good a
model is.

## Run it

You need [uv](https://docs.astral.sh/uv/), a [Claude API key](https://platform.claude.com/settings/keys) and an
[OpenRouter key](https://openrouter.ai/keys).

```bash
git clone https://github.com/Emrebener/tool-call-anatomy && cd tool-call-anatomy
cp .env.example .env    # and paste your keys into it

uv run --env-file .env python record.py             # every recording again
uv run --env-file .env python measure.py forced 20  # 20 more runs of each case
uv run python summary.py
uv run pytest                                       # needs no key
```

`catalog.json` holds the tool lists of four public MCP servers: `mcp-server-time`, `mcp-server-git`,
`@modelcontextprotocol/server-filesystem` and `@playwright/mcp`. The chat template is downloaded from
[Qwen's repository](https://huggingface.co/Qwen/Qwen4-35B-A3B) at a fixed commit.
