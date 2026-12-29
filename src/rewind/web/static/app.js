// Rewind. web client: chats list, live transcript over SSE, composer with images.

const $ = (selector) => document.querySelector(selector);
const DITHER = " ░▒▓█";
const MAX_EDGE = 1600;
const coarse = matchMedia("(pointer: coarse)").matches;

const state = {
  sessions: [],
  current: null, // session id
  info: null,
  items: [], // the context, with what rewinds removed folded in place
  saved: 0, // estimated tokens rewinds have taken out of the context
  context: 0, // roughly how big the context is now
  unsent: 0, // prompt tokens never sent: each request since a cut, what it removed
  freshFold: null, // id of the fold the latest live rewind made (it glitches)
  openFolds: new Set(),
  running: false,
  queued: [], // messages sent during a turn, waiting for its next step
  error: null,
  activeTool: null,
  live: null, // reply being streamed: {content, reasoning, tools: []}
  reflecting: false, // the engine is asking whether to rewind the last turn
  reviewing: false, // a background memory/skills review is running
  agents: new Map(), // live sub-agents: id -> {info, items, saved, live, leaving}
  models: [], // what the endpoint offers: {id, name, loaded, vision}
  modelsError: null,
  defaultModel: "",
  source: null,
  pending: [], // images waiting to be sent: {media_type, data, url}
  files: [], // non-image File objects, uploaded when the message is sent
  uploading: false,
  defaultCwd: "",
  editing: null, // {id, text}: a message being edited (kept across redraws)
};

// ------------------------------------------------------------------ helpers

async function api(method, path, body) {
  const response = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children) if (child != null) node.append(child);
  return node;
}

function ditherBar(width) {
  let out = "";
  for (let i = 0; i < width; i++) {
    const level = 1 - i / Math.max(width - 1, 1) + (Math.random() - 0.5) * 0.36;
    out += DITHER[Math.round(Math.max(0, Math.min(1, level)) * (DITHER.length - 1))];
  }
  return out;
}

function paintDither() {
  for (const node of document.querySelectorAll(".dither")) {
    node.textContent = ditherBar(Math.ceil(node.clientWidth / 7) + 2);
  }
}

const esc = (s) =>
  s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function inline(text) {
  // Code spans first so their contents are left alone.
  return text
    .split(/(`[^`\n]+`)/g)
    .map((part, i) => {
      if (i % 2) return `<code>${esc(part.slice(1, -1))}</code>`;
      return esc(part)
        .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
        .replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, "$1<i>$2</i>")
        .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    })
    .join("");
}

function markdown(source) {
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let para = [];
  let list = null; // "ul" | "ol"
  const flushPara = () => {
    if (para.length) out.push(`<p>${inline(para.join("\n")).replace(/\n/g, "<br>")}</p>`);
    para = [];
  };
  const closeList = () => {
    if (list) out.push(`</${list}>`);
    list = null;
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = line.match(/^\s*```(\S*)/);
    if (fence) {
      flushPara();
      closeList();
      const code = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]);
      out.push(`<pre><code>${esc(code.join("\n"))}</code></pre>`);
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      flushPara();
      closeList();
      const level = Math.min(heading[1].length, 3);
      out.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      continue;
    }
    const item = line.match(/^\s*([-*+]|\d+[.)])\s+(.*)$/);
    if (item) {
      flushPara();
      const kind = /\d/.test(item[1]) ? "ol" : "ul";
      if (list !== kind) {
        closeList();
        out.push(`<${kind}>`);
        list = kind;
      }
      out.push(`<li>${inline(item[2])}</li>`);
      continue;
    }
    if (!line.trim()) {
      flushPara();
      closeList();
      continue;
    }
    closeList();
    para.push(line);
  }
  flushPara();
  closeList();
  return out.join("");
}

function markdownNode(source) {
  const node = el("div", { class: "md" });
  node.innerHTML = markdown(source);
  return node;
}

function textOf(parts) {
  return parts.filter((p) => p.type === "text").map((p) => p.text).join("\n");
}

function images(parts) {
  return parts
    .filter((p) => p.type === "image")
    .map((p) => el("img", { class: "shot", src: `data:${p.media_type};base64,${p.data}`, alt: "image" }));
}

function parseArgs(raw) {
  try {
    const value = JSON.parse(raw || "{}");
    return value && typeof value === "object" ? value : {};
  } catch {
    return null;
  }
}

function shortArgs(args) {
  if (!args) return "(invalid arguments)";
  const first = Object.values(args).find((v) => typeof v === "string" && v);
  const text = first ?? JSON.stringify(args);
  return text.replace(/\s+/g, " ").slice(0, 140);
}

// ------------------------------------------------------------------ rendering

function renderSidebar() {
  const nav = $("#chats");
  nav.replaceChildren(
    ...state.sessions.map((s) => {
      const active = s.id === state.current;
      return el(
        "a",
        {
          href: `#${s.id}`,
          class: active ? "active" : "",
          title: `${s.title || "untitled"}\n${s.cwd}`,
          onclick: (event) => {
            event.preventDefault();
            openSession(s.id);
          },
        },
        `${active ? "##" : "//"} ${s.title || "untitled"} `,
        s.running ? el("span", { class: "run", text: "▓" }) : null
      );
    })
  );
}

function tokens(n) {
  return Math.abs(n) >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`;
}

function renderHeader() {
  $("#title").textContent = state.info?.title || (state.current ? "untitled" : "Rewind.");
  $("#cwd").textContent = state.info?.cwd || "";
  $("#chat-menu").hidden = !state.current;
  if (!state.current) $("#chat-actions").hidden = true;
  renderSaved();
  renderSettings();
}

// How full the context is, a pie that fills like VS Code's (empty below 1/8).
const PIE = ["○", "◔", "◑", "◕", "●"];

function short(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  return n >= 10000 ? `${Math.round(n / 1000)}k` : tokens(n); // fits a phone header
}

function renderSaved() {
  const saved = $("#saved");
  saved.hidden = !state.current;
  const model = state.models.find((m) => m.id === settings().model);
  const limit = model?.context;
  const full = limit ? Math.min(1, state.context / limit) : null;
  const pie = full === null ? "" : `${PIE[Math.min(4, Math.round(full * 4))]} `;
  // Local: the context is your VRAM, so what rewinds took out of it. Hosted: input is
  // what costs, and each request since a cut would have resent what it removed.
  const kept = model?.hosted
    ? `${short(Math.max(0, state.unsent))} unsent`
    : `${short(Math.max(0, state.saved))} saved`;
  const text = `${pie}${short(state.context)} ctx · ⟲ ${kept}`;
  saved.textContent = text;
  saved.dataset.text = text;
  saved.classList.toggle("full", full !== null && full >= 0.9);
  saved.title = [
    "ctx: how big the context is now (the last request's prompt tokens plus an estimate since)" +
      (limit ? `, ${Math.round(full * 100)}% of the model's ${short(limit)}.` : "."),
    `saved: tokens rewinds have taken out of the context, net of their summaries (${short(Math.max(0, state.saved))}).`,
    `unsent: prompt tokens not sent because of them, over every request since (${short(Math.max(0, state.unsent))}).`,
    "Estimates are scaled to the model's real token counts as they come in.",
  ].join("\n");
}

// Per-chat settings: model, thinking, memory and skills. Without a chat open,
// they are what the next new chat starts with (kept in the browser).
const MODES = ["learn", "use", "off"];
const MODE_HELP = {
  learn: "in the prompt, and updated as it learns",
  use: "in the prompt, read only",
  off: "not used",
};
const MODE_BARS = { learn: "▓▓", use: "▒", off: "░" };
const THINKING = ["auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"];
const SCHEME_COLOURS = { dos: "#0000aa", arcade: "#e84a1c" };

function applyScheme(value) {
  const scheme = value === "arcade" ? "arcade" : "dos";
  document.documentElement.dataset.scheme = scheme;
  document.querySelector('meta[name="theme-color"]').content = SCHEME_COLOURS[scheme];
  for (const button of document.querySelectorAll("[data-scheme]")) {
    button.setAttribute("aria-checked", String(button.dataset.scheme === scheme));
  }
}

function setScheme(value) {
  const scheme = value === "arcade" ? "arcade" : "dos";
  localStorage.setItem("rewind.scheme", scheme);
  applyScheme(scheme);
}

function prefs() {
  return {
    memory: localStorage.getItem("rewind.memory") || "learn",
    skills: localStorage.getItem("rewind.skills") || "learn",
    model: localStorage.getItem("rewind.model") || null,
    thinking: localStorage.getItem("rewind.thinking") || "auto",
    check: localStorage.getItem("rewind.check") !== "false",
  };
}

function settings() {
  const info = state.current ? state.info : null;
  const base = info
    ? { memory: info.memory, skills: info.skills, model: info.model, thinking: info.thinking, check: info.check }
    : prefs();
  return {
    memory: base.memory || "learn",
    skills: base.skills || "learn",
    model: base.model || state.defaultModel,
    thinking: base.thinking || "auto",
    check: base.check !== false,
  };
}

// The engine's own prompts in the transcript (rewind hints, the end-of-turn question):
// a display preference for this browser, not a chat setting.
const ENGINE = [
  [false, "hide", "hide the engine's rewind prompts (hints, the end-of-turn question)"],
  [true, "show", "show the engine's rewind prompts in the chat"],
];

function showEngine() {
  return localStorage.getItem("rewind.engine") === "true";
}

// The end-of-turn check: one background request after each turn.
const CHECK = [
  [true, "on", "after each turn, ask whether to rewind it (one background request)"],
  [false, "off", "no end-of-turn check"],
];

function renderSettings() {
  const now = settings();
  const chip = $("#settings-chip");
  chip.replaceChildren(
    el("span", { class: "bars", text: "▓▒░ " }),
    `${now.model || "model"} · think ${now.thinking} · mem `,
    el("span", { class: "bars", text: MODE_BARS[now.memory] }),
    " · skl ",
    el("span", { class: "bars", text: MODE_BARS[now.skills] }),
    now.check ? "" : " · check off",
    " ▾",
  );
  if ($("#settings").hidden) return;
  const select = $("#set-model");
  const ids = state.models.map((m) => m.id);
  if (now.model && !ids.includes(now.model)) ids.unshift(now.model);
  select.replaceChildren(
    ...ids.map((id) => {
      const model = state.models.find((m) => m.id === id);
      const marks = `${model?.loaded ? " ●" : ""}${id === state.defaultModel ? " (default)" : ""}`;
      return el("option", { value: id, text: id + marks });
    }),
  );
  select.value = now.model;
  const model = state.models.find((m) => m.id === now.model);
  $("#model-desc").textContent = state.modelsError
    ? `[error] ${state.modelsError}`
    : [model?.name, model?.loaded ? "● loaded" : model?.loaded === false ? "not loaded: first reply waits for it" : ""]
        .filter(Boolean)
        .join(" · ");
  const thinking = $("#set-thinking");
  thinking.replaceChildren(
    ...THINKING.map((t) => el("option", { value: t, text: t === "auto" ? "auto (server default)" : t })),
  );
  thinking.value = now.thinking;
  for (const seg of document.querySelectorAll("#settings .seg")) {
    const key = seg.dataset.key;
    if (key === "engine") {
      seg.replaceChildren(
        ...ENGINE.map(([value, label, help]) =>
          el("button", {
            type: "button",
            class: value === showEngine() ? "on" : "",
            title: help,
            text: label,
            onclick: () => {
              localStorage.setItem("rewind.engine", String(value));
              renderSettings();
              renderTranscript();
            },
          }),
        ),
      );
      continue;
    }
    if (key === "check") {
      seg.replaceChildren(
        ...CHECK.map(([value, label, help]) =>
          el("button", {
            type: "button",
            class: value === now.check ? "on" : "",
            title: help,
            text: label,
            onclick: () => setSetting("check", value),
          }),
        ),
      );
      continue;
    }
    seg.replaceChildren(
      ...MODES.map((mode) =>
        el("button", {
          type: "button",
          class: mode === now[key] ? "on" : "",
          title: `${key} ${mode}: ${MODE_HELP[mode]}`,
          text: mode,
          onclick: () => setSetting(key, mode),
        }),
      ),
    );
  }
  $("#settings-note").textContent =
    (state.current
      ? "This chat. New chats start with these too. Changing them restarts the prompt cache once."
      : "For the next new chat.") + " Engine prompts: this browser, display only.";
}

async function setSetting(key, value) {
  localStorage.setItem(`rewind.${key}`, String(value));
  if (state.current && state.info) {
    state.info = { ...state.info, [key]: value };
    try {
      await api("PATCH", `/api/sessions/${state.current}`, { [key]: value });
    } catch (error) {
      alert(error.message);
    }
  }
  renderSettings();
}

async function loadModels() {
  try {
    const data = await api("GET", "/api/models");
    state.models = data.models;
    state.modelsError = data.error || null;
    if (data.default) state.defaultModel = data.default;
  } catch (error) {
    state.modelsError = error.message;
  }
  renderSettings();
  renderSaved();
}

function togglePopover(id, button, open) {
  const pop = $(id);
  const show = open ?? pop.hidden;
  for (const other of document.querySelectorAll(".popover")) other.hidden = true;
  for (const b of document.querySelectorAll("[aria-expanded]")) b.setAttribute("aria-expanded", "false");
  pop.hidden = !show;
  button.setAttribute("aria-expanded", String(show));
  return show;
}

function toast(text) {
  const node = el("div", { class: "toast", text });
  $("#toasts").append(node);
  setTimeout(() => node.remove(), 6000);
}

// The engine asking, in the background, whether to rewind the last turn.
const SPIN = ["░", "▒", "▓", "█", "▓", "▒"];
let spinTimer = 0;

function spinner() {
  const node = el("span", { class: "spin", text: SPIN[0] });
  let i = 0;
  clearInterval(spinTimer);
  spinTimer = setInterval(() => {
    if (!node.isConnected) return clearInterval(spinTimer);
    node.textContent = SPIN[++i % SPIN.length];
  }, 110);
  return node;
}

function renderStatus() {
  const status = $("#status");
  document.body.classList.toggle("busy", state.running); // no edits mid-turn
  if (!(state.reflecting || state.reviewing) || state.running) delete status.dataset.kind;
  if (state.running) {
    const tool = state.activeTool ? `${state.activeTool.name} ${shortArgs(parseArgs(state.activeTool.arguments))}` : "thinking";
    status.className = "";
    status.replaceChildren(el("span", { class: "bar", text: "▓▒░ " }), tool);
    status.hidden = false;
  } else if (state.reflecting) {
    status.className = "reflecting";
    if (status.dataset.kind !== "reflecting") {
      status.dataset.kind = "reflecting";
      status.replaceChildren(spinner(), " ⟲ rewind. is reviewing the last turn in the background");
    }
    status.hidden = false;
  } else if (state.reviewing) {
    status.className = "reflecting";
    if (status.dataset.kind !== "reviewing") {
      status.dataset.kind = "reviewing";
      status.replaceChildren(spinner(), " ◆ updating memory/skills in the background");
    }
    status.hidden = false;
  } else if (state.error) {
    status.className = "error";
    status.textContent = state.error === "interrupted" ? "[turn interrupted]" : `[error] ${state.error}`;
    status.hidden = false;
  } else {
    status.hidden = true;
  }
  const send = $("#send");
  send.textContent = state.uploading ? "UPLOAD" : state.running ? "QUEUE" : "SEND";
  send.title = state.running ? "Goes in when the agent's current step ends (it keeps working)" : "";
  send.disabled = state.uploading;
  $("#stop").hidden = !state.running;
}

function walk(items, visit) {
  for (const item of items) {
    if (item.type === "fold") walk(item.items, visit);
    else visit(item);
  }
}

// ------------------------------------------------------------------ sub-agents

const AGENT_STATE = {
  running: "▓▒░ running",
  paused: "║ paused",
  interrupted: "◌ waiting for a message",
  done: "✓ done",
  killed: "╳ killed",
  stopped: "╳ stopped by you",
  failed: "! failed",
};
const ENDED = new Set(["done", "killed", "stopped", "failed"]);

function agentResults(items) {
  const results = new Map();
  walk(items, (entry) => {
    if (entry.message.role === "tool") results.set(entry.message.tool_call_id, entry);
  });
  return results;
}

function renderAgents() {
  const box = $("#agents");
  const agents = [...state.agents.values()];
  document.getElementById("main").classList.toggle("split", agents.length > 0);
  box.hidden = agents.length === 0;
  const keep = new Set(agents.map((a) => a.info.id));
  for (const pane of [...box.children]) if (!keep.has(pane.dataset.id)) pane.remove();
  for (const agent of agents) {
    let pane = box.querySelector(`.agent-pane[data-id="${agent.info.id}"]`);
    if (!pane) {
      pane = el("div", { class: "agent-pane", "data-id": agent.info.id });
      pane.append(el("div", { class: "head" }), el("div", { class: "body" }));
      box.append(pane);
    }
    renderAgentHead(pane, agent);
    renderAgentBody(pane, agent);
  }
}

function renderAgentHead(pane, agent) {
  const { id, parent, task, status, model } = agent.info;
  const ended = ENDED.has(status);
  const stateText = ended && status === "done" ? "✓ done · result waiting" : AGENT_STATE[status] || status;
  pane.classList.toggle("leaving", agent.leaving);
  const parts = [
    el("span", { class: "id", text: `${parent ? `${id} ← ${parent}` : id}:` }),
    el("span", {
      class: `task${agent.taskOpen ? " open" : ""}`,
      title: `${task}\n(${model})`,
      text: task,
      onclick: () => { agent.taskOpen = !agent.taskOpen; renderAgentHead(pane, agent); }, // all of it, wrapped
    }),
    el("span", { class: `state ${status}${ended ? " ended" : ""}`, text: stateText }),
  ];
  if (!ended)
    parts.push(
      el("button", {
        class: "stop",
        type: "button",
        title: `Stop ${id}; the agent that started it is told you stopped it`,
        text: "■ stop",
        onclick: () => stopAgent(id),
      }),
    );
  pane.querySelector(".head").replaceChildren(...parts);
}

function renderAgentBody(pane, agent) {
  const body = pane.querySelector(".body");
  const atBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 60;
  const nodes = renderItems(agent.items, agentResults(agent.items), false);
  if (agent.live) nodes.push(liveNode(agent.live, `live-${agent.info.id}`));
  body.replaceChildren(...nodes);
  if (atBottom) body.scrollTop = body.scrollHeight;
}

const paneFrames = new Map();
function schedulePane(id) {
  if (paneFrames.has(id)) return;
  paneFrames.set(
    id,
    requestAnimationFrame(() => {
      paneFrames.delete(id);
      const agent = state.agents.get(id);
      const pane = $(`.agent-pane[data-id="${id}"]`);
      if (agent && pane) renderAgentBody(pane, agent);
    }),
  );
}

function agentFrom(data) {
  return { info: data, items: data.items || [], saved: data.saved || 0, live: null, leaving: false };
}

function handleAgent(event) {
  const agent = state.agents.get(event.id ?? event.agent?.id);
  switch (event.type) {
    case "agent_started":
      state.agents.set(event.agent.id, agentFrom(event.agent));
      renderAgents();
      return;
    case "agent_status":
      if (!agent) return;
      agent.info = { ...agent.info, ...event.agent };
      if (ENDED.has(agent.info.status)) agent.live = null;
      renderAgentHead($(`.agent-pane[data-id="${agent.info.id}"]`), agent);
      return;
    case "agent_delta": {
      if (!agent) return;
      const live = (agent.live ??= { content: "", reasoning: "", tools: [] });
      if (event.kind === "text") live.content += event.text;
      else if (event.kind === "reasoning") live.reasoning += event.text;
      else if (event.kind === "tool_call") live.tools.push(event.text);
      schedulePane(event.id);
      return;
    }
    case "agent_entry":
      if (!agent) return;
      if (event.entry.message.role === "assistant") agent.live = null;
      agent.items.push(event.entry);
      schedulePane(event.id);
      return;
    case "agent_cut": {
      if (!agent) return;
      agent.items = applyCut(agent.items, event);
      agent.saved = event.saved;
      schedulePane(event.id);
      return;
    }
    case "agent_tool_started":
      return;
    case "agent_ingested":
      if (!agent) return;
      agent.leaving = true; // its result is with its parent now: glitch out
      renderAgentHead($(`.agent-pane[data-id="${agent.info.id}"]`), agent);
      setTimeout(() => {
        state.agents.delete(event.id);
        renderAgents();
      }, 750);
      return;
  }
}

async function stopAgent(id) {
  if (!state.current) return;
  try {
    await api("POST", `/api/sessions/${state.current}/agents/${encodeURIComponent(id)}/stop`);
  } catch (error) {
    alert(error.message);
  }
}

function renderTranscript() {
  const box = $("#transcript");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  if (!state.current) {
    box.replaceChildren($("#empty") || emptyNode());
    return;
  }
  const results = new Map();
  walk(state.items, (entry) => {
    if (entry.message.role === "tool") results.set(entry.message.tool_call_id, entry);
  });
  const nodes = renderItems(state.items, results, true);
  if (!nodes.length) nodes.push(el("div", { class: "msg", style: "color: var(--muted)" }, "New chat. Say something."));
  box.replaceChildren(...nodes);
  if (state.live) box.append(liveNode());
  if (atBottom) box.scrollTop = box.scrollHeight;
}

function renderItems(items, results, top) {
  const nodes = [];
  for (const item of items) {
    const node = item.type === "fold" ? renderFold(item, results) : renderEntry(item, results, top);
    if (node) nodes.push(node);
  }
  return nodes;
}

function renderEntry(entry, results, top) {
  const m = entry.message;
  const reflection = entry.tags.includes("reflection");
  if (reflection && top) return null; // the question being asked right now; the spinner covers it
  const prompt = m.role === "user" && (reflection || entry.tags.includes("rewind-hint"));
  if (prompt && !showEngine()) return null; // the engine's rewind prompts: hidden by default
  if (m.role === "user" && entry.tags.includes("agent-note")) {
    const text = textOf(m.content);
    const who = text.startsWith("[From the agent that started you]") ? "// from its parent" : "// Rewind. engine · sub-agents";
    return el("div", { class: "msg engine" }, el("div", { class: "who", text: who }), text);
  }
  if (m.role === "user") {
    if (prompt) {
      return el("div", { class: "msg engine" }, el("div", { class: "who", text: "// Rewind. engine" }), textOf(m.content));
    }
    const node = el("div", { class: "msg user" }, textOf(m.content), ...images(m.content));
    return top ? withActions(node, entry) : node;
  }
  if (m.role !== "assistant") return null;
  const summary = entry.tags.includes("rewind-summary");
  const node = el("div", { class: `msg assistant${summary ? " summary" : ""}` });
  if (summary) node.append(el("div", { class: "who", text: "⟲ summary" }));
  if (m.reasoning) {
    node.append(el("details", { class: "thinking" }, el("summary"), markdownNode(m.reasoning)));
  }
  if (m.content.trim()) {
    const text = el("div", { class: "text" });
    text.innerHTML = markdown(m.content);
    node.append(text);
  }
  const synthetic = entry.tags.includes("synthetic");
  for (const call of m.tool_calls) node.append(renderCall(call, results.get(call.id), synthetic));
  return top ? withActions(node, entry) : node;
}

// The user's own edits to the context: a small ✎ and × in a message's corner (on hover;
// long press on a phone). Each is a cut, so the original stays in the log, folded.
function withActions(node, entry) {
  if (state.editing && state.editing.id === entry.id) return editForm(node, entry);
  const m = entry.message;
  const act = (text, title, onclick, extra = "") =>
    el("button", { class: `msg-act${extra}`, text, title, onclick: (event) => { event.stopPropagation(); onclick(); } });
  const canEdit = m.role === "user" || m.content.trim();
  node.classList.add("editable");
  node.append(
    el(
      "div",
      { class: "msg-actions" },
      m.role === "user" || m.content.trim() ? act("⧉", "Copy", () => copyText(m.role === "user" ? textOf(m.content) : m.content)) : null,
      canEdit ? act("✎", "Edit", () => startEdit(entry)) : null,
      act("×", m.tool_calls?.length ? "Delete (with its tool calls)" : "Delete", () => deleteEntry(entry), " danger")
    )
  );
  if (coarse) {
    const open = () => {
      for (const other of document.querySelectorAll(".msg.actions-open")) other.classList.remove("actions-open");
      node.classList.add("actions-open");
      navigator.vibrate?.(15);
    };
    // Android fires contextmenu on a long press; taking it stops the text selection.
    // Links and images keep the browser's own menu.
    node.addEventListener("contextmenu", (event) => {
      if (event.target.closest("a, img, textarea")) return;
      event.preventDefault();
      open();
    });
    // iOS fires no contextmenu on a long press: a timer, off if the finger lifts or moves.
    let timer = 0;
    let start = null;
    node.addEventListener("touchstart", (event) => {
      if (event.target.closest("a, img, textarea, .msg-actions")) return;
      start = event.touches[0];
      timer = setTimeout(open, 550);
    }, { passive: true });
    node.addEventListener("touchmove", (event) => {
      const t = event.touches[0];
      if (start && Math.hypot(t.clientX - start.clientX, t.clientY - start.clientY) > 10) clearTimeout(timer);
    }, { passive: true });
    for (const name of ["touchend", "touchcancel"]) node.addEventListener(name, () => clearTimeout(timer), { passive: true });
  }
  return node;
}

// The clipboard API needs https (or localhost); over plain http on the tailnet, the old way.
async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const area = el("textarea", { style: "position: fixed; opacity: 0" });
    area.value = text;
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  for (const node of document.querySelectorAll(".msg.actions-open")) node.classList.remove("actions-open");
  toast("copied");
}

function startEdit(entry) {
  const m = entry.message;
  state.editing = { id: entry.id, text: m.role === "user" ? textOf(m.content) : m.content };
  renderTranscript();
  const box = $("#transcript .edit-box");
  if (box) {
    box.focus();
    box.setSelectionRange(box.value.length, box.value.length);
  }
}

function editForm(node, entry) {
  const user = entry.message.role === "user";
  const box = el("textarea", { class: "edit-box", rows: "1", oninput: () => { state.editing.text = box.value; size(); } });
  const size = () => { box.style.height = "auto"; box.style.height = `${box.scrollHeight + 2}px`; };
  box.value = state.editing.text;
  requestAnimationFrame(size);
  const save = (resend) => async () => {
    try {
      await api("PATCH", `/api/sessions/${state.current}/entries/${entry.id}`, { text: box.value, resend });
      state.editing = null;
      renderTranscript();
    } catch (error) {
      alert(error.message);
    }
  };
  const cancel = () => { state.editing = null; renderTranscript(); };
  box.addEventListener("keydown", (event) => { if (event.key === "Escape") cancel(); });
  node.classList.add("editing");
  node.replaceChildren(
    box,
    el(
      "div",
      { class: "edit-buttons" },
      el("button", { class: "btn", text: "SAVE", title: "Change it in the context; what follows stays", onclick: save(false) }),
      user ? el("button", { class: "btn", text: "SAVE & RESEND", title: "Drop everything after it and run it again", onclick: save(true) }) : null,
      el("button", { class: "btn", text: "CANCEL", onclick: cancel })
    )
  );
  return node;
}

async function deleteEntry(entry) {
  const steps = entry.message.tool_calls?.length ? " and its tool calls" : "";
  if (!confirm(`Delete this message${steps} from the context? It stays in the log, folded.`)) return;
  try {
    await api("DELETE", `/api/sessions/${state.current}/entries/${entry.id}`);
  } catch (error) {
    alert(error.message);
  }
}

const REASONS = {
  "rewind:reflect": ["agent", "end-of-turn rewind"],
  "failed-call": ["auto", "failed call retried"],
  "edit-episode": ["auto", "edits collapsed"],
  transient: ["auto", "not needed"],
  trim: ["agent", "output trimmed"],
  "user:delete": ["you", "deleted by you"],
  "user:edit": ["you", "edited by you"],
};

// A cut as the server's timeline applies it: folds right before the cut point went
// into the new fold too (history.Timeline._cut), so they go from here as well.
function applyCut(items, event) {
  let start = items.findIndex((i) => i.type !== "fold" && i.id === event.cut_from);
  if (start < 0) return items;
  if (event.fold) while (start > 0 && items[start - 1].type === "fold") start--;
  return items.slice(0, start).concat(event.fold ? [event.fold] : [], event.replacement);
}

function renderFold(fold, results) {
  const [kind, why] = REASONS[fold.reason] || (fold.reason.startsWith("rewind:") ? ["agent", `rewind ${fold.reason.slice(7)}`] : ["auto", fold.reason]);
  const label = el("span", { class: "label", "data-text": "Rewound.", text: "Rewound." });
  if (fold.id === state.freshFold) label.classList.add("burst");
  const sign = fold.saved >= 0 ? "−" : "+";
  const meta = `${fold.messages} msg · ${sign}${tokens(Math.abs(fold.saved))} tok · ${why}`;
  const details = el(
    "details",
    {
      class: `fold ${kind}`,
      ontoggle: (event) => {
        if (event.target !== details) return;
        if (details.open) state.openFolds.add(fold.id);
        else state.openFolds.delete(fold.id);
      },
    },
    el("summary", {}, el("span", { class: "mark", text: "⟲ " }), label, el("span", { class: "meta", text: meta })),
    el("div", { class: "fold-body" }, ...renderItems(fold.items, results, false))
  );
  if (state.openFolds.has(fold.id)) details.open = true;
  return details;
}

// The reply being streamed is drawn in its own node, redrawn at most once a frame.
let liveFrame = 0;

function liveNode(live = state.live, id = "live") {
  const node = el("div", { class: "msg assistant live", id });
  if (live.reasoning) {
    const tail = live.reasoning.length > 600 ? `…${live.reasoning.slice(-600)}` : live.reasoning;
    node.append(el("details", { class: "thinking", open: "" }, el("summary"), markdownNode(tail)));
  }
  if (live.content) {
    const text = el("div", { class: "text" });
    text.innerHTML = markdown(live.content);
    text.append(el("span", { class: "cursor", text: "█" }));
    node.append(text);
  }
  for (const name of live.tools) {
    node.append(
      el(
        "details",
        { class: "tool pending" },
        el("summary", {}, el("span", { class: "bars", text: "▓▒░ " }), el("span", { class: "name", text: name }))
      )
    );
  }
  if (!live.reasoning && !live.content && !live.tools.length) node.append(el("span", { class: "cursor", text: "█" }));
  return node;
}

function scheduleLive() {
  if (liveFrame) return;
  liveFrame = requestAnimationFrame(() => {
    liveFrame = 0;
    const box = $("#transcript");
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    const old = document.getElementById("live");
    if (!state.live) {
      old?.remove();
      return;
    }
    const node = liveNode();
    if (old) old.replaceWith(node);
    else box.append(node);
    if (atBottom) box.scrollTop = box.scrollHeight;
  });
}

function renderCall(call, resultEntry, synthetic) {
  const args = parseArgs(call.arguments);
  const result = resultEntry?.message;
  if (call.name === "rewind" && args?.to && args.to !== "trim_last" && result && !result.is_error) {
    return el(
      "div",
      { class: "rewind-note" },
      el("div", { class: "head", text: `⟲ rewind(to=${args.to})` }),
      args.summary ? el("div", { text: args.summary }) : null,
      el("pre", { class: "note", text: textOf(result.content) })
    );
  }
  const classes = ["tool"];
  if (!result) classes.push("pending");
  if (result?.is_error) classes.push("error");
  const summary = el(
    "summary",
    {},
    el("span", { class: "bars", text: "▓▒░ " }),
    el("span", { class: "name", text: call.name }),
    " ",
    el("span", { class: "args", text: shortArgs(args) }),
    synthetic ? el("span", { class: "synthetic", title: "written by Rewind.", text: "⟲" }) : null
  );
  const body = [el("pre", { class: "args-full", text: args ? JSON.stringify(args, null, 2) : call.arguments })];
  if (result) {
    const text = textOf(result.content);
    if (text) body.push(el("pre", { class: `result${result.is_error ? " error" : ""}`, text }));
    body.push(...images(result.content));
  }
  return el("details", { class: classes.join(" ") }, summary, ...body);
}

function emptyNode() {
  return el(
    "div",
    { id: "empty" },
    el("pre", { class: "splash glitch-soft", "aria-hidden": "true", text: SPLASH }),
    el("p", { text: "Start a chat, or pick one from the list." })
  );
}

const SPLASH = String.raw`
 ██████╗ ███████╗██╗    ██╗██╗███╗   ██╗██████╗
 ██╔══██╗██╔════╝██║    ██║██║████╗  ██║██╔══██╗
 ██████╔╝█████╗  ██║ █╗ ██║██║██╔██╗ ██║██║  ██║
 ██╔══██╗██╔══╝  ██║███╗██║██║██║╚██╗██║██║  ██║
 ██║  ██║███████╗╚███╔███╔╝██║██║ ╚████║██████╔╝██╗
 ╚═╝  ╚═╝╚══════╝ ╚══╝╚══╝ ╚═╝╚═╝  ╚═══╝╚═════╝ ╚═╝`.slice(1);

function renderAll() {
  renderSidebar();
  renderHeader();
  renderTranscript();
  renderStatus();
}

function glitch() {
  for (const node of [$("#transcript"), $("#saved")]) {
    node.classList.remove("rewinding");
    void node.offsetWidth;
    node.classList.add("rewinding");
  }
}

// ------------------------------------------------------------------ sessions

async function loadSessions() {
  const data = await api("GET", "/api/sessions");
  state.sessions = data.sessions;
  state.defaultCwd = data.default_cwd;
  $("#model-name").textContent = data.model;
  if (!state.defaultModel) {
    state.defaultModel = data.model;
    renderSettings();
  }
  renderSidebar();
}

function openSession(id) {
  if (state.source) state.source.close();
  state.current = id;
  state.editing = null;
  state.items = [];
  state.saved = 0;
  state.unsent = 0;
  state.context = 0;
  state.freshFold = null;
  state.openFolds = new Set();
  state.reflecting = false;
  state.reviewing = false;
  state.agents = new Map();
  renderAgents();
  state.info = state.sessions.find((s) => s.id === id) || null;
  state.running = false;
  state.error = null;
  state.activeTool = null;
  history.replaceState(null, "", id ? `#${id}` : "#");
  document.getElementById("app").classList.remove("drawer");
  renderAll();
  if (!id) return;
  const source = new EventSource(`/api/sessions/${encodeURIComponent(id)}/events`);
  state.source = source;
  source.onmessage = (event) => {
    if (state.source === source) handle(JSON.parse(event.data));
  };
  source.onerror = () => {
    if (state.source !== source) return;
    if (source.readyState === EventSource.CLOSED) {
      state.error = "connection lost";
      renderStatus();
    }
  };
}

function handle(event) {
  if (event.type.startsWith("agent_")) return handleAgent(event);
  switch (event.type) {
    case "delta": {
      const live = (state.live ??= { content: "", reasoning: "", tools: [] });
      if (event.kind === "text") live.content += event.text;
      else if (event.kind === "reasoning") live.reasoning += event.text;
      else if (event.kind === "tool_call") live.tools.push(event.text);
      scheduleLive();
      break;
    }
    case "snapshot":
      state.live = null;
      state.items = event.items;
      state.saved = event.saved;
      state.unsent = event.unsent || 0;
      state.context = event.context || 0;
      state.reflecting = event.reflecting;
      state.reviewing = event.reviewing;
      state.agents = new Map((event.agents || []).map((a) => [a.id, agentFrom(a)]));
      renderAgents();
      state.queued = event.queued || [];
      renderQueued();
      state.info = event.info;
      state.running = event.running;
      state.error = event.error;
      renderAll();
      break;
    case "entry":
      if (event.entry.message.role === "assistant") state.live = null;
      state.items.push(event.entry);
      state.context = event.context ?? state.context;
      state.unsent = event.unsent ?? state.unsent;
      if (event.entry.message.role === "tool") state.activeTool = null;
      renderTranscript();
      renderStatus();
      renderSaved();
      break;
    case "cut": {
      state.items = applyCut(state.items, event);
      state.saved = event.saved;
      state.unsent = event.unsent ?? state.unsent;
      state.context = event.context ?? state.context;
      if (event.fold) {
        state.freshFold = event.fold.id; // an undone question folds nothing and changes nothing
        glitch();
      }
      renderTranscript();
      renderHeader();
      break;
    }
    case "tool_started":
      state.activeTool = event.call;
      renderStatus();
      break;
    case "tool_finished":
      break;
    case "reflection":
      state.reflecting = event.state === "started";
      renderStatus();
      break;
    case "review":
      state.reviewing = event.state === "started";
      if (event.state === "failed") toast("◆ memory/skills review failed");
      renderStatus();
      break;
    case "learned":
      toast(`◆ ${event.text}`);
      break;
    case "restarting":
      toast("◆ server restarting once nothing is running; this page reconnects by itself");
      break;
    case "queued":
      state.queued = event.messages;
      renderQueued();
      break;
    case "requeue": {
      // a stopped turn hands back what it never took: edit it or send it again
      const input = $("#input");
      input.value = [event.text, input.value].filter((t) => t.trim()).join("\n\n");
      state.pending.push(...event.images);
      renderAttachments();
      autosize();
      toast("your queued messages are back in the box");
      break;
    }
    case "turn":
    case "info":
      if (event.info) {
        state.info = event.info;
        const index = state.sessions.findIndex((s) => s.id === event.info.id);
        if (index >= 0) state.sessions[index] = { ...state.sessions[index], ...event.info };
      }
      if (event.type === "turn") {
        if (!event.running) state.live = null;
        // llama-swap gives a model's context only once it's loaded: ask again after a turn
        if (!event.running && !state.models.find((m) => m.id === settings().model)?.context) loadModels();
        state.running = event.running;
        state.error = event.error;
        state.activeTool = null;
        const index = state.sessions.findIndex((s) => s.id === state.current);
        if (index >= 0) state.sessions[index].running = event.running;
        if (!event.running) loadSessions();
      }
      renderSidebar();
      renderHeader();
      renderStatus();
      break;
  }
}

async function newChat() {
  const cwd = prompt("Working folder for this chat", state.defaultCwd);
  if (cwd === null) return;
  try {
    const info = await api("POST", "/api/sessions", { cwd: cwd.trim() || null, ...prefs() });
    state.sessions.unshift(info);
    openSession(info.id);
    $("#input").focus();
  } catch (error) {
    alert(error.message);
  }
}

async function renameChat() {
  if (!state.current) return;
  const title = prompt("Chat title", state.info?.title || "");
  if (title === null) return;
  await api("PATCH", `/api/sessions/${state.current}`, { title });
  await loadSessions();
}

async function restartChat() {
  if (!state.current) return;
  try {
    await api("POST", `/api/sessions/${state.current}/restart`);
    window.location.reload();
  } catch (error) {
    alert(error.message);
  }
}

async function archiveChat() {
  if (!state.current) return;
  if (!confirm(`Archive "${state.info?.title || "untitled"}"? It moves to sessions/archive.`)) return;
  await api("POST", `/api/sessions/${state.current}/archive`);
  openSession(null);
  await loadSessions();
}

async function deleteChat() {
  if (!state.current) return;
  if (!confirm(`Delete "${state.info?.title || "untitled"}" for good? This can't be undone.`)) return;
  try {
    await api("DELETE", `/api/sessions/${state.current}`);
  } catch (error) {
    alert(error.message);
    return;
  }
  openSession(null);
  await loadSessions();
}

// ------------------------------------------------------------------ composer

async function send(event) {
  event?.preventDefault();
  if (state.uploading) return;
  const input = $("#input");
  const text = input.value;
  const pending = state.pending;
  const files = state.files;
  if (!text.trim() && !pending.length && !files.length) return; // while running, the server queues it
  state.uploading = true;
  renderStatus();
  try {
    if (!state.current) {
      const info = await api("POST", "/api/sessions", prefs());
      state.sessions.unshift(info);
      openSession(info.id);
    }
    const sessionId = state.current;
    const images = pending.map(({ media_type, data }) => ({ media_type, data }));
    const body = new FormData();
    body.append("text", text);
    body.append("images", JSON.stringify(images));
    for (const file of files) body.append("files", file, file.name);
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/messages`, {
      method: "POST",
      body,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || response.statusText);
    input.value = "";
    state.pending = [];
    state.files = [];
    renderAttachments();
    autosize();
  } catch (error) {
    input.value = text;
    state.pending = pending;
    state.files = files;
    state.error = error.message;
    renderAttachments();
  } finally {
    state.uploading = false;
    renderStatus();
  }
}

async function stop() {
  if (state.current) await api("POST", `/api/sessions/${state.current}/interrupt`);
}

function autosize() {
  const input = $("#input");
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight + 4}px`;
}

async function shrink(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, MAX_EDGE / Math.max(bitmap.width, bitmap.height));
  const keepPng = file.type === "image/png" && file.size < 600_000 && scale === 1;
  if (keepPng) {
    const data = await new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.readAsDataURL(file);
    });
    return { media_type: file.type, data };
  }
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  // a GIF (which model servers refuse) keeps its transparency as a PNG of its first frame
  const type = file.type === "image/gif" ? "image/png" : "image/jpeg";
  const url = canvas.toDataURL(type, 0.86);
  return { media_type: type, data: url.split(",")[1] };
}

async function addFiles(files) {
  for (const file of files) {
    if (!file.type.startsWith("image/")) {
      state.files.push(file);
      continue;
    }
    try {
      state.pending.push(await shrink(file));
    } catch (error) {
      console.error(error);
    }
  }
  renderAttachments();
}

function renderQueued() {
  const box = $("#queued");
  box.hidden = !state.queued.length;
  box.replaceChildren(
    ...state.queued.map((q) =>
      el(
        "div",
        { class: "queued-row" },
        el("span", { class: "tag", text: "↳ queued" }),
        el("span", { class: "text", text: q.text || "(image)" }),
        q.images ? el("span", { class: "tag", text: `▣ ${q.images}` }) : null,
        el("button", {
          type: "button",
          class: "cancel",
          title: "Take it back",
          "aria-label": "Take it back",
          text: "✕",
          onclick: () => unqueue(q),
        })
      )
    )
  );
}

async function unqueue(q) {
  try {
    await api("DELETE", `/api/sessions/${state.current}/queue/${q.id}`);
  } catch {
    return; // it went in already
  }
  const input = $("#input");
  input.value = [q.text, input.value].filter((t) => t.trim()).join("\n\n");
  autosize();
}

function renderAttachments() {
  const remove = (list, index) => {
    list.splice(index, 1);
    renderAttachments();
  };
  const thumbs = state.pending.map((image, index) =>
    el(
      "div",
      { class: "thumb" },
      el("img", { src: `data:${image.media_type};base64,${image.data}`, alt: "attachment" }),
      el("button", {
        type: "button",
        "aria-label": "Remove",
        text: "×",
        onclick: () => remove(state.pending, index),
      })
    )
  );
  const files = state.files.map((file, index) =>
    el(
      "div",
      { class: "file-chip" },
      el("span", { text: `▤ ${file.name} (${file.size} B) ` }),
      el("button", {
        type: "button",
        "aria-label": `Remove ${file.name}`,
        text: "×",
        onclick: () => remove(state.files, index),
      })
    )
  );
  $("#attachments").replaceChildren(...thumbs, ...files);
}

// ------------------------------------------------------------------ wiring

$("#composer").addEventListener("submit", send);
$("#stop").addEventListener("click", stop);
$("#new-chat").addEventListener("click", newChat);
$(".brand .logo").addEventListener("click", () => openSession(null)); // back to the splash
$("#title").addEventListener("click", renameChat);
$("#chat-menu").addEventListener("click", (event) => {
  event.stopPropagation();
  togglePopover("#chat-actions", $("#chat-menu"));
});
$("#chat-actions").addEventListener("click", (event) => {
  const schemeButton = event.target.closest("[data-scheme]");
  if (schemeButton) {
    setScheme(schemeButton.dataset.scheme);
    $("#chat-actions").hidden = true;
    return;
  }
  const action = event.target.closest("[data-action]")?.dataset.action;
  if (!action) return;
  $("#chat-actions").hidden = true;
  ({ rename: renameChat, restart: restartChat, archive: archiveChat, delete: deleteChat })[action]();
});
$("#settings-chip").addEventListener("click", (event) => {
  event.stopPropagation();
  if (togglePopover("#settings", $("#settings-chip"))) {
    renderSettings();
    loadModels(); // fresh list, and which are loaded right now
  }
});
$("#settings").addEventListener("click", (event) => event.stopPropagation());
$("#set-model").addEventListener("change", (event) => setSetting("model", event.target.value));
$("#set-thinking").addEventListener("change", (event) => setSetting("thinking", event.target.value));
document.addEventListener("click", () => {
  for (const pop of document.querySelectorAll(".popover")) pop.hidden = true;
  for (const b of document.querySelectorAll("[aria-expanded]")) b.setAttribute("aria-expanded", "false");
});
document.addEventListener("click", (event) => {
  // a long-pressed message's ✎ × go away on a tap anywhere else
  for (const node of document.querySelectorAll(".msg.actions-open")) {
    if (!node.contains(event.target)) node.classList.remove("actions-open");
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") document.dispatchEvent(new Event("click"));
});
$("#menu").addEventListener("click", () => document.getElementById("app").classList.toggle("drawer"));
$("#file").addEventListener("change", (event) => {
  addFiles(event.target.files);
  event.target.value = "";
});
$("#input").addEventListener("input", autosize);
$("#input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !coarse && !event.isComposing) send(event);
});
$("#input").addEventListener("paste", (event) => {
  const files = [...(event.clipboardData?.files || [])].filter((f) => f.type.startsWith("image/"));
  if (files.length) {
    event.preventDefault();
    addFiles(files);
  }
});
$("#transcript").addEventListener("dragover", (event) => event.preventDefault());
$("#transcript").addEventListener("drop", (event) => {
  event.preventDefault();
  addFiles(event.dataTransfer.files);
});
window.addEventListener("resize", paintDither);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) loadSessions();
});

applyScheme(localStorage.getItem("rewind.scheme"));
$(".splash").textContent = SPLASH;
paintDither();
setInterval(paintDither, 2500);
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});

loadModels(); // limits for the context pie, and whether each model is hosted
loadSessions().then(() => {
  const id = location.hash.slice(1);
  if (id && state.sessions.some((s) => s.id === id)) openSession(id);
});
setInterval(loadSessions, 15000);
