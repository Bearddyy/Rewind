![Rewind. splash screen](docs/images/rewind-splash.gif)

# Rewind.

A typed Python agent harness for Linux coding, built around one idea: **the agent's
context is editable, and the harness keeps it clean.** Failed tool calls, fumbled
edits, bulky output and finished detours are rewound out of the context and
replaced with what the agent should have seen, while the full log keeps everything.

Rewind. talks to any OpenAI-compatible endpoint (llama.cpp, llama-swap, vLLM, …), and to
[GitHub Copilot](#github-copilot).

## Install

```sh
pip install rewind-harness        # or: uv tool install rewind-harness
rewind                            # new session in the current directory (full-screen TUI)
rewind "fix the failing test"     # one-shot, plain text (good for scripts and other agents)
rewind --plain                    # the line-based REPL instead of the TUI
rewind --resume                   # continue the latest session (or --resume ID)
rewind --sessions                 # list sessions
rewind web                        # web app on http://127.0.0.1:8765
```

## GitHub Copilot

```sh
rewind login copilot              # GitHub's device login; Copilot models appear as copilot/<id>
```

Each Copilot model is used through the API it speaks best: Claude through Anthropic's
Messages API, models that speak only OpenAI's Responses API through that, and the rest
through Chat Completions. Signed thinking and encrypted reasoning go back to the model
while a reply is unchanged; once a rewind changes the history under them, they are
dropped rather than sent stale. Only requests that answer you count as premium requests.

Until GitHub approves Rewind.'s own OAuth app, Copilot offers it just a few older
models. `rewind login copilot --client-id <ID>` logs in as another OAuth app you're
entitled to use instead, and is remembered (`--client-id rewind` switches back);
`--token` takes a token you already have.

An enterprise on its own GitHub logs in with `--host`, e.g.
`rewind login copilot --host <company>.ghe.com` (or a GitHub Enterprise Server's host
name; `--host github.com` switches back). Rewind. asks Copilot where that account's API
is and sends its requests there. OAuth apps belong to one GitHub, so on another host
use an app registered there (`--client-id`) or `--token`.

## Terminal UI

In a terminal, `rewind` opens a full-screen UI in the same look as the web app:
the chat on top and, while sub-agents run, a column for each one underneath
(tabs when the terminal is too narrow). A pane glitches out once its result is
handed to the agent that started it.

- Enter sends; Ctrl+J or Alt+Enter starts a new line; ↑/↓ recall earlier messages.
- Enter while the agent is working queues the message instead of interrupting:
  it goes in, as written, when the current model reply or tool call returns
  (several go in one after another). Queued messages wait above the composer;
  click ✕ to take one back. Interrupting hands all queued messages back to the
  composer.
- `@image.png`, or dropping an image file on the terminal, attaches it. The chat
  shows a dithered ASCII preview; the model gets the real image.
- Click a pane's **■ stop**, or Tab (or Ctrl+N) to the pane and press `s`. The
  parent is told you stopped it and asks before starting it again.
- Click `⟲ Rewound.`, a tool call or `░ thinking` to open it; Ctrl+O opens the
  last rewind.
- Esc or Ctrl+C interrupts a turn; Ctrl+C twice (when idle), Ctrl+Q or Ctrl+D on an
  empty message quits.
- The status bar's model, thinking, check, memory and skills settings are
  clickable. It also shows context size, tokens per second, prompt speed and the
  cache hit rate.
- `/help` lists the commands: `/model`, `/think`, `/check`, `/memory`, `/skills`,
  `/agents`, `/stop <id>`, `/rewound`, `/exit`.

Piped input or output always gets the plain line-based REPL.

## Web app

`rewind web` serves a multi-chat web app (installable as a PWA on a phone). Each
chat has its own working folder, engine and log. Images can be attached from the
camera, the gallery, paste or drag and drop. Chats are shared with the CLI: a
session started in the terminal can be continued in the browser (a lock stops
two processes driving one chat at once).

While the agent is working the send button reads **QUEUE**: the message joins
the conversation at the next step without stopping the turn, and ✕ takes it
back. **Stop** returns queued messages to the input box.

There is no authentication. Bind it to a private address only, for example your
Tailscale IP: `rewind web --host $(tailscale ip -4)`.

Configuration is by environment variable:

| variable | default |
| --- | --- |
| `REWIND_BASE_URL` | `http://localhost:8080/v1` |
| `REWIND_MODEL` | the first model the endpoint lists (else, logged in, the first Copilot one) |
| `REWIND_API_KEY` | none |
| `REWIND_EDITOR_MODEL`, `REWIND_SELECTOR_MODEL` | same as `REWIND_MODEL` |
| `REWIND_PYTHON` | a venv in the data directory, used by the `python` tool |
| `REWIND_BROWSER_PROXY` | none; an HTTP(S) or SOCKS proxy URL for browser and fetch traffic |
| `REWIND_BROWSER_HEADLESS` | automatic: visible when a desktop display is available |
| `REWIND_BROWSER_TIMEOUT` | 30 seconds; between 1 and 300 |
| `REWIND_BROWSER_ALLOW_PRIVATE` | 0; set to 1 to permit loopback, private, and link-local URLs |
| `REWIND_DATA_DIR` | `$XDG_DATA_HOME/rewind` |

### Web browsing

The `browser` tool keeps one Chromium profile per chat, including cookies and login state.
Use `browser(action="open", url="...")` for a real browser render, `fetch` for an HTTP-first
request with browser fallback, or `search` for DuckDuckGo results. `pause` ends the current
turn while leaving the page open; after solving a CAPTCHA in the visible browser window, ask
for the next step and use `browser(action="resume")`. `status` and `close` inspect and stop
the session without deleting its profile. The AI can also change routing without restarting
Rewind: `browser(action="disable")`, `browser(action="enable")`, and
`browser(action="configure", proxy="http://127.0.0.1:7890")`. Use an empty proxy string for
direct/VPN routing. These per-chat settings are saved in the browser profile and restored when
the chat is reopened.

Set `REWIND_BROWSER_PROXY` to route both browser and HTTP fallback traffic through a proxy,
for example `http://127.0.0.1:7890` or `socks5://127.0.0.1:1080`. Credentials can be included
in the URL. A VPN needs no special setting: it routes the browser through the system network
like other local processes. Non-public destinations are refused by default; set
`REWIND_BROWSER_ALLOW_PRIVATE=1` when browsing a local network or test server. The first browser
use requires Chromium, installed with `playwright install chromium`.

In the web UI, **Chat options → restart Rewind** recreates the chat's engine to load newly
installed tools or plugins. The conversation and browser settings are preserved. Restart is
available when the chat is idle.

In the plain REPL, `@image.png` attaches an image and Ctrl+C interrupts a turn.

## Task board

`rewind board` runs several agents on one project. An orchestrator plans the work as tasks, workers
take them, and anything that goes wrong is escalated to the orchestrator, and only then to you.

```
rewind board "Build a markdown-to-HTML converter"   # quiet: the orchestrator plans and decides
rewind board                                         # chat with the orchestrator while it runs
rewind board status | watch | answer 3 "use sqlite"  # what's on the board / follow the agents / reply
```

The web app has the same thing: the **CHAT | BOARD** switch in the top bar shows the tasks in
columns (proposed, blocked, queued, active, done), the orchestrator's chat, and a live pane for
each working agent. **⚙ SETUP** holds:

- **Project folder**: point the board at another folder (each keeps its own tasks).
- **Orchestrator**: its model. The dropdowns offer every model the chat can use: your endpoint's,
  the ones in `board.toml`, and GitHub Copilot's if you are logged in.
- **Workers**: a list of models and how many seats each gets (the **+** adds another), so you can
  mix endpoints, for example four seats on one machine and four on another. A ready task goes to a
  free worker on the endpoint with the fewest busy, and runs on that worker's model. Picking a
  model on a task pins it instead.

Each worker gets its own git branch and checkout, runs your tests (`test_cmd`) and merges only
when they pass. A repo with no commits gets a first commit automatically. State is kept in
`<project>/.rewind/`, which is kept out of git.

Endpoints and limits go in `~/.config/rewind/board.toml` (or `<project>/.rewind/board.toml`).
Credentials stay in this file or in an environment variable, never in the web page:

```toml
[board]
test_cmd = "pytest -q"

[models.other-pc]
base_url = "http://other-pc.example:8080/v1"
model = "some-model"
api_key_env = "OTHER_PC_KEY"   # optional
max_seats = 4                  # how many agents that endpoint serves at once

[board.main_seat_caps]         # per-model caps on your main endpoint
"some-local-model" = 6
```

## How the context stays clean

The session is an append-only JSONL log. What the model sees is a *view* of it.
The view only ever changes by appending, or by a **cut**: remove everything from
one entry to the end and append replacements. Cuts only touch the tail, so the
prefix stays byte-identical and prompt caches keep working.

![Context before and after a rewind](docs/images/rewind-context.gif)

*Before is on the left; the rewound context is on the right. The original stays in
the session log, while the model receives the smaller view.*

Cuts made by the harness itself:

- **Failed calls.** A step whose tool calls all failed validation (bad JSON, wrong
  arguments, unknown tool) is removed when the very next step retries the same
  tool validly. If another tool is called in between, the failure stays.
- **Edit episodes.** A run of `read`/`edit`/`write` calls on one file collapses,
  once the agent moves on, into one canonical edit computed from the file's
  before/after diff, plus a read of the final file if it read it. Failed edits
  and stale reads disappear; the agent's memory of the file is correct.

![Failed tool calls and edit episodes](docs/images/rewind-tools.gif)

Tool calls and edits are folded by default in the interface. The examples here are
collapsed too; open them to inspect the original calls and results.

<details>
<summary>Failed tool call — folded by default</summary>

```text
before
  assistant → bash {"cmd": "pytest"}
  tool      → error: unexpected argument "cmd"
  assistant → bash {"command": "pytest"}

after
  ▸ bash {"command": "pytest"}  # retry + result
```

</details>

<details>
<summary>Edit episode — folded by default</summary>

```text
before
  read app.py
  edit app.py
  edit app.py
  read app.py

after
  ▸ edit app.py   # canonical diff
  ▸ read app.py   # final file
```

</details>

Cuts made by the agent, with the `rewind` tool:

- `rewind_points()` lists points with the context each frees;
  `rewind(to=ID, summary=...)` keeps that point and removes everything after
  it. `drop_work` and `drop_last` are shortcuts. Both arguments are always
  required, so the call has one shape everywhere.
- At the end of a turn the engine asks whether to rewind it, listing the points.
  The answer is `rewind_turn(to, keep_reply, summary)`, again all required;
  `keep_reply` keeps the reply's text after the summary. A call it can't use (a
  missing argument, a bad point) gets one more go, with the reason.
- `trim_last` keeps the previous call but replaces its output with a short
  summary ("succeeded"). It can be sent alongside the next tool call, so it
  costs no extra round trip.
- The rewind note is written by code, not the model: files edited, commands run.
  Python cells in the removed part become one combined `python` call, since the
  interpreter keeps their state. Rewinds never undo files, packages or processes.

## Memory and skills

Rewind. keeps notes and procedures per machine, in its data folder
(`~/.local/share/rewind`):

- `memory/{user,feedback,environment}.md`, plus `memory/projects/<folder>.md`
  for each working folder. Short bulleted entries, capped per file.
- `skills/<name>/SKILL.md` (name and description in front matter), with
  optional `references/`, `templates/` and `scripts/`.

Each chat has a mode for each: **learn** (in the system prompt, plus the
`memory` / `skill_manage` tools and a background review), **use** (in the
prompt, read only) or **off**. Toggle them at the top of the web app, with
`--memory` / `--skills` or `/memory` / `/skills` in the CLI.

The system prompt holds a snapshot taken when the chat opens, so saving
mid-chat doesn't break the prompt cache. Every 10 user messages (memory) or 15
tool calls (skills), a review forks the chat in the background, with the same
prompt and tool schema (so the cache holds) but only the memory and skill tools
allowed, and saves what's worth keeping. Nothing waits for it.

## Tools

Subclassing `Tool` registers a tool. Parameters are a pydantic model taken from
the generic argument:

```python
from pydantic import Field
from rewind import Tool, ToolContext, ToolParams, ToolResult


class WordCountParams(ToolParams):
    path: str = Field(description="File to count.")


class WordCount(Tool[WordCountParams]):
    name = "word_count"
    description = "Count words in a file."

    async def run(self, args: WordCountParams, ctx: ToolContext) -> ToolResult:
        text = ctx.resolve(args.path).read_text()
        return ToolResult.text(str(len(text.split())))
```

Tools get a `ToolContext`: the session (and so the context itself), the tool
set, `sh()` for commands, `spawn_agent()` for sub-agents, and `after_step()` to
rewrite the context once their step is complete. Optional hooks: `touches()`
(join edit episodes) and `rewind_note()` (add a line to rewind notes).

Plugins are loaded from `~/.config/rewind/tools/*.py`, `.rewind/tools/*.py` and
the `rewind.tools` entry-point group.

Built-ins: `bash`, `read`, `edit`, `write`, `browser` (persistent, proxy-aware web browsing),
`python` (persistent notebook-style interpreter in its own environment), `agent` (offloads a task to a sub-agent,
which gets only the prompt and, with `rewind`, a short Rewind brief), `agents`,
`rewind` (picking it by name brings `rewind_points` and `rewind_turn`), `memory`,
`skill_view`, `skill_manage`.

## Development

```sh
uv venv && uv pip install -e '.[dev]'
.venv/bin/pytest && .venv/bin/pyright && .venv/bin/ruff check
```

## Status

Early. `evals/` holds an eval harness (`python -m evals.run`) comparing a plain
harness with Rewind.'s features on real edit tasks. Planned: harder eval tasks,
streaming replies, intent `read`/`edit` via sub-agents, deferred tools behind
`find_tool`, and computer use.
