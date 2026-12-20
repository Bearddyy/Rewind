// Rewind. web client: chats list, live transcript over SSE, composer with images.

const $ = (selector) => document.querySelector(selector);
const DITHER = " ░▒▓█";
const MAX_EDGE = 1600;
const coarse = matchMedia("(pointer: coarse)").matches;

const state = {
  sessions: [],
  current: null, // session id
  info: null,
  view: [],
  running: false,
  error: null,
  activeTool: null,
  live: null, // reply being streamed: {content, reasoning, tools: []}
  source: null,
  pending: [], // images waiting to be sent: {media_type, data, url}
  defaultCwd: "",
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

function renderHeader() {
  $("#title").textContent = state.info?.title || (state.current ? "untitled" : "Rewind.");
  $("#cwd").textContent = state.info?.cwd || "";
  $("#archive").hidden = !state.current;
}

function renderStatus() {
  const status = $("#status");
  if (state.running) {
    const tool = state.activeTool ? `${state.activeTool.name} ${shortArgs(parseArgs(state.activeTool.arguments))}` : "thinking";
    status.className = "";
    status.replaceChildren(el("span", { class: "bar", text: "▓▒░ " }), tool);
    status.hidden = false;
  } else if (state.error) {
    status.className = "error";
    status.textContent = state.error === "interrupted" ? "[turn interrupted]" : `[error] ${state.error}`;
    status.hidden = false;
  } else {
    status.hidden = true;
  }
  $("#send").hidden = state.running;
  $("#stop").hidden = !state.running;
}

function renderTranscript() {
  const box = $("#transcript");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  if (!state.current) {
    box.replaceChildren($("#empty") || emptyNode());
    return;
  }
  const results = new Map();
  for (const entry of state.view) {
    if (entry.message.role === "tool") results.set(entry.message.tool_call_id, entry);
  }
  const nodes = [];
  for (const entry of state.view) {
    const m = entry.message;
    const synthetic = entry.tags.includes("synthetic");
    if (m.role === "user") {
      nodes.push(el("div", { class: "msg user" }, textOf(m.content), ...images(m.content)));
    } else if (m.role === "assistant") {
      const node = el("div", { class: "msg assistant" });
      if (m.reasoning) {
        node.append(el("details", { class: "thinking" }, el("summary"), el("div", { text: m.reasoning })));
      }
      if (m.content.trim()) {
        const text = el("div", { class: "text" });
        text.innerHTML = markdown(m.content);
        node.append(text);
      }
      for (const call of m.tool_calls) node.append(renderCall(call, results.get(call.id), synthetic));
      nodes.push(node);
    }
  }
  if (!nodes.length) nodes.push(el("div", { class: "msg", style: "color: var(--muted)" }, "New chat. Say something."));
  box.replaceChildren(...nodes);
  if (state.live) box.append(liveNode());
  if (atBottom) box.scrollTop = box.scrollHeight;
}

// The reply being streamed is drawn in its own node, redrawn at most once a frame.
let liveFrame = 0;

function liveNode() {
  const live = state.live;
  const node = el("div", { class: "msg assistant live", id: "live" });
  if (live.reasoning) {
    const tail = live.reasoning.length > 600 ? `…${live.reasoning.slice(-600)}` : live.reasoning;
    node.append(el("details", { class: "thinking", open: "" }, el("summary"), el("div", { text: tail })));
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
  if (call.name === "rewind" && args?.summary && result && !result.is_error) {
    return el(
      "div",
      { class: "rewind-note" },
      el("div", { class: "head", text: `⟲ REWIND ${args.to ?? ""}` }),
      el("div", { text: args.summary }),
      el("details", {}, el("summary", { text: "note" }), el("pre", { text: textOf(result.content) }))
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
  const box = $("#transcript");
  box.classList.remove("rewinding");
  void box.offsetWidth;
  box.classList.add("rewinding");
}

// ------------------------------------------------------------------ sessions

async function loadSessions() {
  const data = await api("GET", "/api/sessions");
  state.sessions = data.sessions;
  state.defaultCwd = data.default_cwd;
  $("#model-name").textContent = data.model;
  renderSidebar();
}

function openSession(id) {
  if (state.source) state.source.close();
  state.current = id;
  state.view = [];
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
      state.view = event.view;
      state.info = event.info;
      state.running = event.running;
      state.error = event.error;
      renderAll();
      break;
    case "entry":
      if (event.entry.message.role === "assistant") state.live = null;
      state.view.push(event.entry);
      if (event.entry.message.role === "tool") state.activeTool = null;
      renderTranscript();
      renderStatus();
      break;
    case "cut": {
      const index = state.view.findIndex((e) => e.id === event.cut.cut_from);
      if (index >= 0) state.view = state.view.slice(0, index).concat(event.cut.replacement);
      glitch();
      renderTranscript();
      break;
    }
    case "tool_started":
      state.activeTool = event.call;
      renderStatus();
      break;
    case "tool_finished":
      break;
    case "turn":
    case "info":
      if (event.info) {
        state.info = event.info;
        const index = state.sessions.findIndex((s) => s.id === event.info.id);
        if (index >= 0) state.sessions[index] = { ...state.sessions[index], ...event.info };
      }
      if (event.type === "turn") {
        if (!event.running) state.live = null;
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
    const info = await api("POST", "/api/sessions", { cwd: cwd.trim() || null });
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

async function archiveChat() {
  if (!state.current) return;
  if (!confirm(`Archive "${state.info?.title || "untitled"}"? It moves to sessions/archive.`)) return;
  await api("DELETE", `/api/sessions/${state.current}`);
  openSession(null);
  await loadSessions();
}

// ------------------------------------------------------------------ composer

async function send(event) {
  event?.preventDefault();
  const input = $("#input");
  const text = input.value;
  if (state.running || (!text.trim() && !state.pending.length)) return;
  if (!state.current) {
    const info = await api("POST", "/api/sessions", {});
    state.sessions.unshift(info);
    openSession(info.id);
  }
  const images = state.pending.map(({ media_type, data }) => ({ media_type, data }));
  input.value = "";
  state.pending = [];
  renderAttachments();
  autosize();
  try {
    await api("POST", `/api/sessions/${state.current}/messages`, { text, images });
  } catch (error) {
    input.value = text;
    state.error = error.message;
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
  if (keepPng || file.type === "image/gif") {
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
  const url = canvas.toDataURL("image/jpeg", 0.86);
  return { media_type: "image/jpeg", data: url.split(",")[1] };
}

async function addFiles(files) {
  for (const file of files) {
    if (!file.type.startsWith("image/")) continue;
    try {
      state.pending.push(await shrink(file));
    } catch (error) {
      console.error(error);
    }
  }
  renderAttachments();
}

function renderAttachments() {
  $("#attachments").replaceChildren(
    ...state.pending.map((image, index) =>
      el(
        "div",
        { class: "thumb" },
        el("img", { src: `data:${image.media_type};base64,${image.data}`, alt: "attachment" }),
        el("button", {
          type: "button",
          "aria-label": "Remove",
          text: "×",
          onclick: () => {
            state.pending.splice(index, 1);
            renderAttachments();
          },
        })
      )
    )
  );
}

// ------------------------------------------------------------------ wiring

$("#composer").addEventListener("submit", send);
$("#stop").addEventListener("click", stop);
$("#new-chat").addEventListener("click", newChat);
$("#title").addEventListener("click", renameChat);
$("#archive").addEventListener("click", archiveChat);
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

$(".splash").textContent = SPLASH;
paintDither();
setInterval(paintDither, 2500);
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});

loadSessions().then(() => {
  const id = location.hash.slice(1);
  if (id && state.sessions.some((s) => s.id === id)) openSession(id);
});
setInterval(loadSessions, 15000);
