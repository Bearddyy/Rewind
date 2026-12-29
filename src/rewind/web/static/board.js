// The task board view: a CHAT | BOARD switch in the top bar, and the board itself.
// Self-contained: it talks to /api/board/* and leaves the chat's own code alone.

const $ = (selector, root = document) => root.querySelector(selector);
const TERMINAL = new Set(["complete", "closed"]);
const COLUMNS = [
  ["proposed", "PROPOSED"],
  ["blocked", "BLOCKED"],
  ["queued", "QUEUED"],
  ["active", "ACTIVE"],
  ["done", "DONE"],
];
const ENTRY_CAP = 300;
const LEAVE_MS = 750;

function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === false || value == null) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, value);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    node.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return node;
}

async function api(path, body, method = "POST") {
  const response = await fetch(`/api/board${path}`, {
    method,
    headers: body === undefined ? {} : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `${response.status}`);
  return data;
}

// With a worker pool a task needn't be given a model: the first free seat takes it. Picking one
// here pins the task to that model.
function anyLabel() {
  return (S.state?.worker_pool || []).length ? "any free seat" : "role default";
}

// The models, grouped by where they come from (the main endpoint, board.toml, Copilot).
function groupedModels(models) {
  const groups = new Map();
  for (const model of models) {
    const name = model.group || "";
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(el("option", { value: model.id }, model.label));
  }
  if (groups.size <= 1) return [...groups.values()].flat();
  return [...groups].map(([name, options]) => el("optgroup", { label: name }, ...options));
}

function modelOptions(models) {
  return [el("option", { value: "" }, anyLabel()), ...groupedModels(models)];
}

function syncModelSelect(select, models, selected) {
  const signature = JSON.stringify([models, selected]);
  // Don't rebuild a focused select: doing so can reset the user's current choice.
  if (select.dataset.models !== signature && document.activeElement !== select) {
    const options = modelOptions(models);
    if (selected && !models.some((model) => model.id === selected)) {
      options.push(el("option", { value: selected }, `${selected} (not configured)`));
    }
    select.replaceChildren(...options);
    select.dataset.models = signature;
  }
  if (document.activeElement !== select) select.value = selected || "";
}

function taskModelSelect(task) {
  const models = S.state?.models || [];
  const choices = modelOptions(models);
  if (task.model && !models.some((model) => model.id === task.model)) {
    choices.push(el("option", { value: task.model }, `${task.model} (not configured)`));
  }
  const locked = task.status === "active" || TERMINAL.has(task.status);
  const select = el("select", {
    class: "task-model",
    "aria-label": `Model for ${task.id} (${task.role})`,
    title: locked ? "Stop or requeue the task before changing its model" : (task.model ? "Pinned to this model" : `${anyLabel()}: the first free worker takes it. Pick a model to pin it.`),
    disabled: locked,
    onclick: (event) => event.stopPropagation(),
    onchange: async (event) => {
      const control = event.currentTarget;
      const previous = task.model || "";
      control.disabled = true;
      try {
        await api(`/tasks/${task.id}/update`, { model: control.value || null });
      } catch (error) {
        control.value = previous;
        banner(error.message);
      } finally {
        control.disabled = locked;
        control.blur();
      }
    },
  }, ...choices);
  select.value = task.model || "";
  return select;
}

// ------------------------------------------------------------------ model glyphs
// Every model gets a glyph and a colour, so you can see at a glance who is doing what. They are
// picked by the model's place in the dropdown list, so they stay put while the page is open.

const GLYPHS = ["◬", "⌬", "▚", "⍟", "☍", "⎔", "⟁", "⧫", "⨳", "⛧", "⌖", "⏃", "⧖", "⍙", "ᛯ", "▞"];
const TINTS = ["fg", "cyan", "accent"];
const FALLBACK_GLYPH = "░";

function modelKey(selector, name) {
  return selector || (name ? `default:${name}` : "");
}

function glyphOf(selector, name) {
  const key = modelKey(selector, name);
  if (!key) return { char: FALLBACK_GLYPH, tint: "muted" };
  const models = S.state?.models || [];
  let index = models.findIndex((model) => model.id === key);
  // "role default" has no selector: borrow the glyph of the listed model with the same name.
  if (index < 0 && name) index = models.findIndex((model) => model.label.endsWith(`— ${name}`));
  if (index < 0) {
    index = 0;
    for (const ch of key) index = (index * 31 + ch.charCodeAt(0)) >>> 0;
  }
  return { char: GLYPHS[index % GLYPHS.length], tint: TINTS[index % TINTS.length] };
}

function glyph(selector, name, live = false) {
  const { char, tint } = glyphOf(selector, name);
  const label = (S.state?.models || []).find((model) => model.id === selector)?.label || name || "default model";
  return el("span", {
    class: `mglyph ${tint}${live ? " live" : ""}`,
    "data-g": char,
    title: label,
    "aria-label": label,
    role: "img",
  }, char);
}

const S = {
  tasks: new Map(),
  state: null,
  prev: new Map(), // task id -> status last time, to see what just finished
  ghosts: new Map(), // task id -> status it left (cards still shown while they glitch out)
  entries: new Map(), // task id -> transcript entries seen
  chat: [],
  panes: new Map(), // seat -> {node, task}
  selected: null,
  detail: null,
  detailDirty: false,
  source: null,
  questionSig: "",
  pool: null, // the worker pool being edited (null: follow the server)
  poolDirty: false,
  poolError: "",
  projects: null, // {current, base, recent, folders} for the folder picker
  folderDraft: "",
  folderBusy: false,
  folderError: "",
  settingsOpen: false,
  firstState: true,
  columnsStale: false,
  detailStale: false,
};

// ------------------------------------------------------------------ building the page

function build() {
  const board = $("#board");
  if (!board || board.dataset.built) return;
  board.dataset.built = "1";
  board.append(
    el("div", { class: "board-head" },
      el("div", { class: "counts", id: "b-counts" }),
      el("span", { class: "note", id: "b-mode" }),
      el("button", { class: "btn", id: "b-run", type: "button" }),
      el("button", { class: "btn", type: "button", onclick: () => openNewTask() }, "+ TASK"),
      el("button", {
        class: "btn", id: "b-setup", type: "button", "aria-expanded": "false", "aria-controls": "b-settings",
        title: "Which models run the board, and how many seats each gets",
        onclick: () => toggleSettings(),
      }, "⚙ SETUP"),
    ),
    el("section", { class: "board-settings", id: "b-settings", hidden: true, "aria-label": "Board setup" }),
    el("div", { class: "board-banner", id: "b-banner", hidden: true }),
    el("div", { class: "board-questions", id: "b-questions" }),
    el("div", { class: "board-cols", id: "b-cols" },
      ...COLUMNS.map(([key, label]) =>
        el("div", { class: `col ${key}`, "data-col": key },
          el("h3", {}, label, el("span", { "data-count": key })),
          el("div", { class: "cards" })))),
    el("div", { class: "board-bottom" },
      chatPane(),
      el("div", { class: "seats", id: "b-seats" })),
    el("aside", { id: "task-detail", "aria-label": "Task" }),
  );
  // when the user lets go of a control, catch up on what was held back
  $("#b-cols").addEventListener("focusout", () => setTimeout(() => { if (S.columnsStale) renderColumns(); }, 0));
  $("#task-detail").addEventListener("focusout", () => setTimeout(() => { if (S.detailStale) refreshDetail(); }, 0));
  $("#b-run").addEventListener("click", async () => {
    try {
      await api(S.state?.running ? "/control/pause" : "/control/run");
    } catch (error) { banner(error.message); }
  });
}

function chatPane() {
  const input = el("textarea", { id: "b-chat-input", rows: "2", placeholder: "> tell the orchestrator what to build" });
  const send = async (quiet) => {
    const text = input.value.trim();
    if (!text) return;
    try {
      await api(quiet ? "/brief" : "/chat", { text });
      input.value = "";
      if (quiet) S.chat.push({ role: "user", content: `(brief) ${text}` });
      renderChat();
    } catch (error) { banner(error.message); }
  };
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); send(false); }
  });
  return el("div", { class: "agent-pane chat-pane" },
    el("div", { class: "head" },
      el("span", { class: "id" }, "orchestrator"),
      el("span", { id: "b-orch-glyph" }),
      el("select", {
        id: "b-orchestrator-model",
        "aria-label": "Orchestrator model",
        onchange: async (event) => {
          const select = event.currentTarget;
          try { await api("/orchestrator-model", { model: select.value }); }
          catch (error) {
            select.value = S.state?.orchestrator_model || "";
            banner(error.message);
          }
        },
      }),
      el("span", { class: "task" }, "chat: it plans, and answers for the board"),
      el("span", { class: "state", id: "b-chat-state" }),
      el("button", { class: "stop", type: "button", hidden: true, id: "b-chat-stop", onclick: () => api("/control/interrupt-chat") }, "■ stop")),
    el("div", { class: "body", id: "b-chat-body" }),
    el("div", { class: "pane-form" }, input,
      el("button", { class: "btn", type: "button", onclick: () => send(false) }, "SEND"),
      el("button", { class: "btn quiet", type: "button", title: "Plan quietly: no chat, the orchestrator just decides", onclick: () => send(true) }, "BRIEF")));
}

// ------------------------------------------------------------------ mode switch

function setMode(mode) {
  document.body.dataset.mode = mode;
  try { localStorage.setItem("rewind.mode", mode); } catch {}
  for (const button of document.querySelectorAll("#mode button")) {
    const on = button.dataset.mode === mode;
    button.classList.toggle("on", on);
    button.setAttribute("aria-selected", on);
  }
  if (mode === "board") connect(); else disconnect();
}

function connect() {
  if (S.source) return;
  S.firstState = true;
  S.source = new EventSource("/api/board/events");
  S.source.onmessage = (message) => handle(JSON.parse(message.data));
  S.source.onerror = () => banner("Lost the connection; reconnecting…", true);
}

function disconnect() {
  S.source?.close();
  S.source = null;
}

function handle(event) {
  switch (event.t) {
    case "state": onState(event); break;
    case "entry": onEntry(event); break;
    case "error": banner(event.message); break;
    case "project": if (event.path !== S.projects?.current) resetBoard(); break; // changed from another tab
  }
}

function banner(text, soft = false) {
  const node = $("#b-banner");
  if (!node) return;
  node.hidden = !text;
  node.textContent = text || "";
  if (soft) setTimeout(() => { if (node.textContent === text) node.hidden = true; }, 3000);
}

// ------------------------------------------------------------------ state

function onState(state) {
  const fresh = new Map(state.tasks.map((task) => [task.id, task]));
  if (!S.firstState) {
    for (const [id, task] of fresh) {
      const before = S.prev.get(id);
      if (before && !TERMINAL.has(before) && TERMINAL.has(task.status)) {
        S.ghosts.set(id, before); // glitch out of the old column, then appear in DONE
        setTimeout(() => { S.ghosts.delete(id); S.arrived = id; renderColumns(); S.arrived = null; }, LEAVE_MS);
      }
    }
  }
  S.firstState = false;
  S.prev = new Map(state.tasks.map((task) => [task.id, task.status]));
  S.tasks = fresh;
  S.state = state;
  renderHead();
  renderQuestions();
  renderColumns();
  renderSeats();
  renderChat();
  if (S.selected) refreshDetail(); // skipped while the drawer has unsaved edits
  banner(state.error);
  $("#board-title").replaceChildren(el("b", {}, "BOARD "), state.project);
}

function renderHead() {
  const { counts, running, mode, chat_busy } = S.state;
  const open = (counts.proposed || 0) + (counts.queued || 0) + (counts.blocked || 0);
  $("#b-counts").replaceChildren(
    ...["proposed", "blocked", "queued", "active", "complete", "closed"].map((status) =>
      el("span", { class: status }, status, " ", el("b", {}, counts[status] || 0))),
    el("span", { class: "run" }, running ? "● running" : open || counts.active ? "○ paused" : ""));
  $("#b-mode").textContent = mode === "draining" ? "design review: waiting for seats to finish"
    : mode === "review" ? "design review: the orchestrator is deciding" : "";
  $("#b-run").textContent = running ? "⏸ PAUSE" : "▶ RUN";
  $("#b-chat-state").textContent = chat_busy ? "thinking…" : "";
  $("#b-chat-stop").hidden = !chat_busy;
  syncModelSelect($("#b-orchestrator-model"), S.state.models || [], S.state.orchestrator_model || "");
  $("#b-orch-glyph").replaceChildren(glyph(S.state.orchestrator_model || "", S.state.orchestrator_model_name, S.state.chat_busy));
  renderSettings();
}

// ------------------------------------------------------------------ setup panel

const MAX_SEATS_CHOICE = 16;

// The board now shows a different folder: forget everything seen so far and reconnect.
function resetBoard() {
  S.tasks = new Map(); S.prev = new Map(); S.ghosts = new Map(); S.entries = new Map(); S.chat = [];
  for (const pane of S.panes.values()) pane.node.remove();
  S.panes = new Map();
  S.selected = null; S.detail = null; S.detailDirty = false; S.questionSig = "";
  S.pool = null; S.poolDirty = false; S.poolError = "";
  $("#task-detail")?.classList.remove("open");
  $("#b-seats")?.replaceChildren();
  disconnect();
  connect();
  loadProjects();
}

// Ask the server to look again at what the main endpoint and Copilot offer.
async function refreshModels() {
  try {
    const fresh = await api("/models/refresh", {});
    S.state = { ...S.state, models: fresh.models, models_error: fresh.models_error };
  } catch { /* keep the list we have */ }
  renderHead();
}

async function loadProjects() {
  try { S.projects = await api("/projects", undefined, "GET"); } catch { /* the picker just has no suggestions */ }
  renderSettings(true);
}

async function openFolder(text) {
  if (!text.trim() || S.folderBusy) return;
  const working = S.state?.running || S.state?.chat_busy;
  if (working && !confirm("The board is working in the current folder. Pause it and open the new one?\nWhat the agents are doing goes back in the queue.")) return;
  S.folderBusy = true;
  S.folderError = "";
  renderSettings(true);
  try {
    if (S.state?.chat_busy) await api("/control/interrupt-chat");
    if (S.state?.running) await api("/control/pause");
    const result = await api("/project", { path: text });
    S.folderDraft = "";
    S.projects = result;
    resetBoard();
  } catch (error) {
    banner(error.message);
    S.folderError = error.message;
  }
  S.folderBusy = false;
  renderSettings(true);
}

function toggleSettings(force) {
  S.settingsOpen = force ?? !S.settingsOpen;
  $("#b-settings").hidden = !S.settingsOpen;
  $("#b-setup").setAttribute("aria-expanded", S.settingsOpen);
  $("#b-setup").classList.toggle("on", S.settingsOpen);
  if (S.settingsOpen) { S.poolDirty = false; S.pool = null; S.folderError = ""; renderSettings(true); loadProjects(); refreshModels(); }
}

function currentPool() {
  return S.pool ?? S.state?.worker_pool ?? [];
}

async function savePool(next) {
  S.pool = next;
  S.poolDirty = true;
  S.poolError = "";
  renderSettings(true);
  try {
    const fresh = await api("/worker-pool", { pool: next });
    // The reply is the board's new state: use it now rather than waiting for the live stream
    // to push it (it can lag, or drop, on a phone).
    S.state = { ...S.state, worker_pool: fresh.worker_pool };
    S.pool = null;
  } catch (error) {
    S.poolError = error.message;
    banner(error.message);
    S.pool = null; // the server kept the old pool: show that again
  }
  S.poolDirty = false;
  renderSettings(true);
}

// The most seats a model's endpoint can serve (board.toml max_seats); null: no limit set.
function seatCap(selector) {
  if (!selector) return S.state?.default_worker_cap ?? null;
  return (S.state?.models || []).find((model) => model.id === selector)?.max_seats ?? null;
}

function seatSelect(value, cap, onchange) {
  const select = el("select", {
    class: "pool-seats", "aria-label": cap ? `Seats (this model allows up to ${cap})` : "Seats",
    title: cap ? `This endpoint serves at most ${cap} at once` : "",
    onchange: (event) => onchange(Number(event.currentTarget.value)),
  });
  const top = cap ?? Math.max(MAX_SEATS_CHOICE, value);
  for (let n = 1; n <= top; n++) select.append(el("option", { value: n }, String(n)));
  select.value = String(Math.min(value, top));
  return select;
}

function renderSettings(force = false) {
  const panel = $("#b-settings");
  if (!panel || panel.hidden) return;
  // Leave a control alone while the user has it open; the next update repaints.
  if (!force && panel.contains(document.activeElement)) return;
  const models = S.state?.models || [];
  const pool = currentPool();
  const total = pool.reduce((sum, entry) => sum + entry.seats, 0);
  const defaultName = S.state?.default_worker_model || "the worker role's model";
  const choices = (selected) => {
    const options = [el("option", { value: "" }, `role default (${defaultName})`), ...groupedModels(models)];
    if (selected && !models.some((m) => m.id === selected)) options.push(el("option", { value: selected }, `${selected} (not configured)`));
    return options;
  };
  const rows = pool.map((entry, index) => {
    const model = el("select", {
      class: "pool-model", "aria-label": `Worker model ${index + 1}`,
      onchange: (event) => {
        const picked = event.currentTarget.value;
        const cap = seatCap(picked);
        savePool(pool.map((e, i) => i === index ? { ...e, model: picked, seats: cap ? Math.min(e.seats, cap) : e.seats } : e));
      },
    }, ...choices(entry.model));
    model.value = entry.model || "";
    return el("div", { class: "pool-row" },
      glyph(entry.model, defaultName),
      model,
      el("span", { class: "times" }, "×"),
      seatSelect(entry.seats, seatCap(entry.model), (seats) => savePool(pool.map((e, i) => i === index ? { ...e, seats } : e))),
      el("span", { class: "unit", title: seatCap(entry.model) ? `up to ${seatCap(entry.model)}` : "" }, entry.seats === 1 ? "seat" : "seats"),
      el("button", {
        class: "btn quiet", type: "button", title: "Remove this model from the workers", "aria-label": "Remove",
        onclick: () => savePool(pool.filter((_, i) => i !== index)),
      }, "✕"));
  });
  const orchestrator = el("select", {
    class: "pool-model", "aria-label": "Orchestrator model",
    onchange: async (event) => {
      const select = event.currentTarget;
      try { await api("/orchestrator-model", { model: select.value }); }
      catch (error) { select.value = S.state?.orchestrator_model || ""; banner(error.message); }
    },
  }, ...choices(S.state?.orchestrator_model || ""));
  orchestrator.value = S.state?.orchestrator_model || "";
  const info = S.projects;
  const folderInput = el("input", {
    class: "folder-input", type: "text", list: "b-folders", value: S.folderDraft, autocomplete: "off", autocapitalize: "off", spellcheck: "false",
    placeholder: info ? `a folder in ${info.base}, or a full path` : "a folder name or full path",
    "aria-label": "Project folder", disabled: S.folderBusy,
    oninput: (event) => { S.folderDraft = event.currentTarget.value; S.folderError = ""; },
    onkeydown: (event) => { if (event.key === "Enter") { event.preventDefault(); openFolder(folderInput.value); } },
  });
  const folders = el("datalist", { id: "b-folders" },
    ...(info?.recent || []).map((path) => el("option", { value: path }, "recent")),
    ...(info?.folders || []).map((f) => el("option", { value: f.name }, f.git ? "git project" : "folder")));
  panel.replaceChildren(
    el("div", { class: "set-block wide" },
      el("h4", {}, "PROJECT FOLDER", el("span", { class: "total" }, S.folderBusy ? "opening…" : "")),
      el("div", { class: "folder-current", title: "The folder the board and its agents work in" }, "▸ ", el("b", {}, S.state?.project || "")),
      el("div", { class: "pool-row" }, folderInput, folders,
        el("button", { class: "btn", type: "button", disabled: S.folderBusy, onclick: () => openFolder(folderInput.value) }, "OPEN")),
      S.folderError && el("div", { class: "hint err", role: "alert" }, `Not changed: ${S.folderError}`),
      info?.recent?.length > 1 && el("div", { class: "recent" },
        ...info.recent.filter((path) => path !== S.state?.project).slice(0, 5).map((path) =>
          el("button", { class: "chip", type: "button", title: path, onclick: () => openFolder(path) }, path.split("/").filter(Boolean).pop() || path))),
      el("div", { class: "hint" }, "Each folder keeps its own tasks (in its .rewind folder). If the board is running it is paused first. The worker and orchestrator models carry over if the new folder allows them.")),
    el("div", { class: "set-block" },
      el("h4", {}, "ORCHESTRATOR"),
      el("div", { class: "pool-row" }, glyph(S.state?.orchestrator_model || "", S.state?.orchestrator_model_name), orchestrator),
      el("div", { class: "hint" }, "Plans the work, chats with you and answers the other agents' questions. Any model the chat can use is here, including GitHub Copilot's if you have logged in."),
      S.state?.models_error && el("div", { class: "hint err" }, `Couldn't list every model: ${S.state.models_error}`),
      el("button", { class: "btn quiet", type: "button", title: "Look again at what the endpoints offer", onclick: refreshModels }, "↻ REFRESH MODELS")),
    el("div", { class: "set-block" },
      el("h4", {}, "WORKERS", el("span", { class: "total" }, pool.length ? `${total} seat${total === 1 ? "" : "s"}` : "")),
      ...rows,
      el("div", { class: "pool-row" },
        el("button", {
          class: "btn", type: "button", disabled: S.poolDirty || pool.length >= 16,
          onclick: () => savePool([...pool, { model: models.find((m) => !pool.some((e) => e.model === m.id))?.id ?? "", seats: 1 }]),
        }, "+ ADD A MODEL")),
      S.poolError && el("div", { class: "hint err", role: "alert" }, `Not saved: ${S.poolError}`),
      el("div", { class: "hint" }, pool.length
        ? "Each row is a model and how many workers it runs at once. Changes apply to the next task a seat picks up; a seat in the middle of a task finishes it first."
        : `No pool set: ${S.state?.default_seats ?? "?"} generic seats, each on its role's own model. Add a model to choose which ones work.`)));
}

function renderQuestions() {
  const box = $("#b-questions");
  const sig = JSON.stringify(S.state.questions.map((q) => q.id));
  if (sig === S.questionSig) return;
  S.questionSig = sig;
  box.replaceChildren(...S.state.questions.map((q) => {
    const input = el("input", { placeholder: "your answer", "aria-label": "answer" });
    return el("div", { class: "question" },
      el("div", { class: "q" }, `? ${q.kind.toUpperCase()}  ·  ${q.task_id}`),
      el("div", {}, q.text),
      el("form", {
        onsubmit: async (event) => {
          event.preventDefault();
          if (!input.value.trim()) return;
          try { await api(`/questions/${q.id}/answer`, { answer: input.value }); }
          catch (error) { banner(error.message); }
        },
      }, input, el("button", { class: "btn", type: "submit" }, "ANSWER")));
  }));
}

// ------------------------------------------------------------------ columns and cards

function columnOf(task) {
  const ghost = S.ghosts.get(task.id);
  const status = ghost || task.status;
  return TERMINAL.has(status) ? "done" : status;
}

// A dropdown or field that is being used must not be rebuilt under the user's finger: the page
// repaints on every update from an agent, and a repaint closes an open dropdown. The repaint
// is put off until they let go of it.
function inUse(root) {
  const active = document.activeElement;
  return !!root && !!active && root.contains(active) && /^(SELECT|INPUT|TEXTAREA)$/.test(active.tagName);
}

function renderColumns() {
  if (inUse($("#b-cols"))) { S.columnsStale = true; return; }
  S.columnsStale = false;
  const seatOf = new Map(S.state.seats.map((seat) => [seat.task, seat]));
  const buckets = Object.fromEntries(COLUMNS.map(([key]) => [key, []]));
  for (const task of S.tasks.values()) buckets[columnOf(task)].push(task);
  buckets.done.sort((a, b) => (b.finished_at || "").localeCompare(a.finished_at || "") || b.id.localeCompare(a.id));
  for (const [key] of COLUMNS) {
    const col = $(`.col[data-col="${key}"]`);
    const cards = $(".cards", col);
    const scroll = cards.scrollTop;
    const list = key === "done" ? buckets.done.slice(0, 40) : buckets[key];
    cards.replaceChildren(...list.map((task) => card(task, seatOf.get(task.id))));
    cards.scrollTop = scroll;
    $(`[data-count="${key}"]`, col).textContent = buckets[key].length;
  }
}

function card(task, seat) {
  const waiting = task.blocked_by.filter((id) => S.tasks.get(id) && !TERMINAL.has(S.tasks.get(id).status));
  const what = task.kind === "work" ? task.role : task.kind;
  return el("div", {
    class: ["card", task.kind, task.id === S.selected ? "selected" : "", S.ghosts.has(task.id) ? "leaving" : "", S.arrived === task.id ? "arriving" : ""].filter(Boolean).join(" "),
    "data-id": task.id,
    onclick: () => openDetail(task.id),
  },
    el("div", { class: "top" }, el("span", { class: "id" }, task.id), el("span", { class: "role" }, what), el("span", { class: "pri" }, `p${task.priority}`)),
    el("div", { class: "title" }, task.title),
    el("div", { class: "meta" },
      task.kind !== "group" && taskModelSelect(task),
      seat && el("span", { class: "seat" }, glyph(seat.model, seat.model_name, true), ` ${seat.seat}`),
      task.parent_id && el("span", {}, `↳ ${task.parent_id}`),
      task.target_id && el("span", {}, `→ ${task.target_id}`),
      waiting.length > 0 && el("span", { class: "wait" }, `⛓ ${waiting.join(" ")}`),
      task.failures > 0 && el("span", { class: "wait" }, `✗${task.failures}`)));
}

// ------------------------------------------------------------------ transcripts

function onEntry(entry) {
  if (entry.run.startsWith("chat")) {
    S.chat.push(entry);
    if (S.chat.length > ENTRY_CAP) S.chat.shift();
    renderChat();
    return;
  }
  const id = entry.run.replace(/-\d+$/, "");
  const list = S.entries.get(id) || [];
  list.push(entry);
  if (list.length > ENTRY_CAP) list.shift();
  S.entries.set(id, list);
  for (const pane of S.panes.values()) if (pane.task === id) paintBody(pane);
  if (S.selected === id) paintDetailTranscript();
}

function lines(entry) {
  if (entry.cut) return [el("div", { class: "ln cut" }, "⟲ rewound")];
  const out = [];
  if (entry.role === "assistant") {
    if (entry.reasoning) out.push(el("div", { class: "ln think" }, short(entry.reasoning, 300)));
    if (entry.content) out.push(el("div", { class: "ln" }, entry.content));
    for (const call of entry.tool_calls || []) {
      out.push(el("div", { class: "ln call" }, `▸ ${call.name} `, el("span", { class: "args" }, short(call.arguments, 240))));
    }
  } else if (entry.role === "tool") {
    const text = entry.content || "";
    const body = text.length > 280 || text.split("\n").length > 6
      ? el("details", {}, el("summary", {}, `${entry.is_error ? "✗" : "←"} ${short(text.split("\n")[0], 100)}`), el("pre", {}, text))
      : `${entry.is_error ? "✗" : "←"} ${text}`;
    out.push(el("div", { class: `ln res${entry.is_error ? " err" : ""}` }, body));
  } else if (entry.role === "user") {
    out.push(el("div", { class: "ln user" }, short(entry.content || "", 600)));
  }
  return out;
}

function short(text, limit) {
  const flat = String(text).trim();
  return flat.length > limit ? flat.slice(0, limit).trimEnd() + " …" : flat;
}

function paint(body, entries) {
  const stick = body.scrollHeight - body.scrollTop - body.clientHeight < 60;
  body.replaceChildren(...entries.flatMap(lines));
  if (stick) body.scrollTop = body.scrollHeight;
}

function renderChat() {
  const body = $("#b-chat-body");
  if (!body) return;
  const shown = S.chat.filter((e) => e.role !== "tool" || e.is_error);
  paint(body, shown);
}

// ------------------------------------------------------------------ seats

function renderSeats() {
  const box = $("#b-seats");
  const live = new Map(S.state.seats.map((seat) => [seat.seat, seat.task]));
  const info = new Map(S.state.seats.map((seat) => [seat.seat, seat]));
  for (const [seat, task] of live) {
    let pane = S.panes.get(seat);
    if (pane && pane.task !== task) { pane.node.remove(); S.panes.delete(seat); pane = null; }
    if (!pane) {
      pane = { seat, task, node: null, body: null };
      pane.body = el("div", { class: "body" });
      pane.node = el("div", { class: "agent-pane", "data-seat": seat },
        el("div", { class: "head" },
          el("span", { class: "who" }),
          el("span", { class: "id" }, seat),
          el("span", { class: "task", title: "Open the task", onclick: () => openDetail(pane.task) }, ""),
          el("span", { class: "state running" }, "working"),
          el("button", { class: "stop", type: "button", onclick: () => api(`/seats/${seat}/stop`, {}) }, "■ stop")),
        pane.body);
      S.panes.set(seat, pane);
      box.append(pane.node);
    }
    const who = info.get(seat);
    $(".who", pane.node).replaceChildren(glyph(who?.model, who?.model_name, true), el("span", { class: "mname" }, who?.model_name || ""));
    const t = S.tasks.get(task);
    $(".task", pane.node).textContent = t ? `${t.id} ${t.title}` : task;
    paintBody(pane);
  }
  for (const [seat, pane] of [...S.panes]) {
    if (live.has(seat) || pane.leaving) continue;
    pane.leaving = true; // its task is handed on: glitch out
    pane.node.classList.add("leaving");
    $(".state", pane.node).textContent = "done";
    setTimeout(() => { pane.node.remove(); if (S.panes.get(seat) === pane) S.panes.delete(seat); }, LEAVE_MS);
  }
}

function paintBody(pane) {
  paint(pane.body, S.entries.get(pane.task) || []);
}

// ------------------------------------------------------------------ the task drawer

async function openDetail(id) {
  S.selected = id;
  S.detailDirty = false;
  renderColumns();
  await refreshDetail();
}

async function refreshDetail(force = false) {
  const drawer = $("#task-detail");
  if (!S.selected || (S.detailDirty && !force)) return;
  if (!force && inUse(drawer)) { S.detailStale = true; return; }
  S.detailStale = false;
  const id = S.selected;
  try {
    S.detail = await api(`/tasks/${id}`, undefined, "GET");
    if (S.selected !== id || S.detailDirty) return;
  } catch (error) { banner(error.message); return; }
  const { task, events, children, waiting_on, dependents } = S.detail;
  const link = (id) => el("a", { onclick: () => openDetail(id) }, id);
  const title = el("input", { value: task.title, "aria-label": "title" });
  const description = el("textarea", { "aria-label": "description" }, task.description);
  const priority = el("input", { type: "number", value: task.priority, style: "width:90px", "aria-label": "priority" });
  const note = el("input", { placeholder: "add a note for whoever works on it" });
  const modelChoices = modelOptions(S.state?.models || []);
  if (task.model && !(S.state?.models || []).some((item) => item.id === task.model)) {
    modelChoices.push(el("option", { value: task.model }, `${task.model} (not configured)`));
  }
  const model = el("select", {}, ...modelChoices);
  model.value = task.model || "";
  model.disabled = task.status === "active";
  if (model.disabled) model.title = "Stop or requeue the task before changing its model";
  const editable = !TERMINAL.has(task.status);
  for (const control of [title, description, priority, model, note]) {
    control.addEventListener("input", () => { S.detailDirty = true; });
    control.addEventListener("change", () => { S.detailDirty = true; });
  }
  const act = async (action, body = {}) => {
    try {
      await api(`/tasks/${task.id}/${action}`, body);
      const savesEdit = action === "update" || action === "note";
      if (savesEdit) S.detailDirty = false;
      await refreshDetail(savesEdit);
    } catch (error) { banner(error.message); }
  };
  drawer.classList.add("open");
  drawer.replaceChildren(
    el("div", { class: "dhead" },
      el("span", { class: "id" }, task.id),
      el("span", { class: "status" }, `${task.status} · ${task.kind === "work" ? task.role : task.kind} · by ${task.created_by}`),
      el("button", { class: "btn", type: "button", onclick: () => { S.selected = null; S.detailDirty = false; drawer.classList.remove("open"); renderColumns(); } }, "✕")),
    el("div", { class: "dbody" },
      el("label", {}, "TITLE", title),
      el("label", {}, "DESCRIPTION", description),
      el("div", { class: "row" },
        el("label", {}, "PRIORITY (lower runs first)", priority),
        el("label", {}, "MODEL (optional: pins the task)", model),
        editable && el("button", { class: "btn", type: "button", onclick: () => act("update", { title: title.value, description: description.value, priority: Number(priority.value), model: model.value || null }) }, "SAVE")),
      el("div", { class: "row" },
        task.status === "proposed" && el("button", { class: "btn", type: "button", onclick: () => act("approve") }, "APPROVE"),
        (task.status === "blocked" || task.status === "closed") && el("button", { class: "btn", type: "button", onclick: () => act("requeue") }, "REQUEUE"),
        editable && el("button", { class: "btn danger", type: "button", onclick: () => { const reason = prompt("Why close it?", "not needed"); if (reason) act("close", { reason }); } }, "CLOSE")),
      task.files.length > 0 && el("div", {}, el("h4", {}, "FILES"), el("pre", {}, task.files.join("\n"))),
      (task.blocked_by.length > 0) && el("div", { class: "chips" }, el("h4", {}, "WAITS FOR"), ...task.blocked_by.map((id) => waiting_on.includes(id) ? link(id) : el("span", {}, `${id} ✓`))),
      (children.length > 0 || task.parent_id) && el("div", { class: "chips" }, el("h4", {}, "HIERARCHY"), task.parent_id && link(task.parent_id), ...children.map(link)),
      dependents.length > 0 && el("div", { class: "chips" }, el("h4", {}, "BLOCKS"), ...dependents.map(link)),
      task.summary && el("div", {}, el("h4", {}, "RESULT"), el("pre", {}, task.summary)),
      task.error && el("div", {}, el("h4", {}, "LAST ERROR"), el("pre", {}, task.error)),
      task.resume_summary && el("div", {}, el("h4", {}, "WHERE IT WAS LEFT"), el("pre", {}, task.resume_summary)),
      el("div", {}, el("h4", {}, "NOTES"), el("pre", {}, task.notes || "(none)")),
      el("form", { class: "row", onsubmit: (event) => { event.preventDefault(); if (note.value.trim()) act("note", { text: note.value }); } }, note, el("button", { class: "btn", type: "submit" }, "NOTE")),
      el("div", {}, el("h4", {}, "HISTORY"), el("div", { class: "events" }, ...events.slice(-20).map((e) => el("div", {}, `${e.at.slice(11, 19)} ${e.actor}: ${e.action}${e.detail ? " — " + short(e.detail, 90) : ""}`)))),
      el("div", { class: "transcript" }, el("h4", {}, "WHAT THE AGENT DID"), el("div", { id: "detail-transcript" }))));
  paintDetailTranscript();
}

function paintDetailTranscript() {
  const box = $("#detail-transcript");
  if (!box) return;
  const entries = S.entries.get(S.selected) || [];
  box.replaceChildren(...(entries.length ? entries.flatMap(lines) : [el("div", { class: "ln cut" }, "(nothing seen since this page opened)")]));
}

function openNewTask() {
  const drawer = $("#task-detail");
  S.selected = null;
  S.detailDirty = false;
  const title = el("input", { "aria-label": "title" });
  const description = el("textarea", {});
  const role = el("select", {}, ...Object.keys(S.state?.roles || {}).map((r) => el("option", { value: r }, r)));
  if (Object.keys(S.state?.roles || {}).includes("worker")) role.value = "worker";
  const model = el("select", {}, ...modelOptions(S.state?.models || []));
  const queue = el("input", { type: "checkbox" });
  drawer.classList.add("open");
  drawer.replaceChildren(
    el("div", { class: "dhead" }, el("span", { class: "id" }, "NEW TASK"), el("span", { class: "status" }), el("button", { class: "btn", type: "button", onclick: () => drawer.classList.remove("open") }, "✕")),
    el("div", { class: "dbody" },
      el("label", {}, "TITLE", title),
      el("label", {}, "DESCRIPTION (whoever does it has none of your context)", description),
      el("label", {}, "ROLE", role),
      el("label", {}, "MODEL (optional: pins the task)", model),
      el("label", {}, el("span", {}, queue, " skip review: queue it now")),
      el("div", { class: "row" }, el("button", { class: "btn", type: "button", onclick: async () => {
        try {
          const made = await api("/tasks", { title: title.value, description: description.value, role: role.value, model: model.value || null, queue: queue.checked });
          drawer.classList.remove("open");
          openDetail(made.id);
        } catch (error) { banner(error.message); }
      } }, "ADD"))));
}

// ------------------------------------------------------------------ the on-screen keyboard

// Size the page to what is really visible (Android already does this; iOS doesn't), and keep
// the orchestrator's latest line in view while the keyboard opens.
function followVisibleViewport() {
  const vv = window.visualViewport;
  if (!vv) return;
  const fit = () => {
    document.documentElement.style.setProperty("--vvh", `${Math.round(vv.height)}px`);
    if (vv.offsetTop > 0) window.scrollTo(0, 0); // iOS scrolls the page up to the field instead
  };
  vv.addEventListener("resize", fit);
  vv.addEventListener("scroll", fit);
  fit();
  document.addEventListener("focusin", (event) => {
    if (event.target?.id !== "b-chat-input") return;
    setTimeout(() => {
      const body = $("#b-chat-body");
      if (body) body.scrollTop = body.scrollHeight;
      event.target.scrollIntoView({ block: "nearest" });
    }, 300); // after the keyboard has finished opening
  });
}

// ------------------------------------------------------------------ start

build();
followVisibleViewport();
for (const button of document.querySelectorAll("#mode button")) {
  button.addEventListener("click", () => setMode(button.dataset.mode));
}
let saved = "chat";
try { saved = localStorage.getItem("rewind.mode") || "chat"; } catch {}
setMode(saved === "board" ? "board" : "chat");
