// The driver's page: the car's camera, the instruments, Go / Stop, and a heartbeat that keeps the
// car allowed to drive (the car stops 1.5 s after this page stops answering).
"use strict";
const $ = (id) => document.getElementById(id);
const SPEED_MAX = 16;          // cm/s at the end of the speedometer
const ARC_FROM = -120, ARC_TO = 120;
const WHEELBASE_PX = 58;       // the front-wheels widget: front axle to rear axle
let boards = [];
let connected = false;         // a session is running (connecting, stopped or driving)
let lastEventTime = 0;
let state = "idle";

// --- the speedometer's face ------------------------------------------------------------------
function polar(deg, r) {
  const a = (deg - 90) * Math.PI / 180;
  return [120 + r * Math.cos(a), 120 + r * Math.sin(a)];
}
function buildSpeedo() {
  let html = "";
  for (let v = 0; v <= SPEED_MAX; v += 1) {
    const deg = ARC_FROM + (ARC_TO - ARC_FROM) * v / SPEED_MAX;
    const major = v % 4 === 0;
    const [x1, y1] = polar(deg, major ? 84 : 89);
    const [x2, y2] = polar(deg, 96);
    html += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke-width="${major ? 3 : 1.4}"/>`;
    if (major) {
      const [tx, ty] = polar(deg, 70);
      html += `<text x="${tx}" y="${ty}">${v}</text>`;
    }
  }
  $("speedo-ticks").innerHTML = html;
}
function arcPath(toDeg) {
  const [x1, y1] = polar(ARC_FROM, 104);
  const [x2, y2] = polar(toDeg, 104);
  return `M${x1} ${y1} A104 104 0 ${toDeg - ARC_FROM > 180 ? 1 : 0} 1 ${x2} ${y2}`;
}

// --- talking to the program on this laptop ------------------------------------------------------
async function post(url, body) {
  try {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
    return await r.json();
  } catch (e) {
    return { ok: false, error: "The program on this laptop is not answering. Is its window still open?" };
  }
}
const key = (k) => post("/api/key", { key: k });

// The heartbeat runs in a worker: a page's own timers slow down when its tab is in the background.
new Worker(URL.createObjectURL(new Blob([
  `setInterval(() => fetch("${location.origin}/api/heartbeat", {method: "POST"}).catch(() => {}), 300);`
], { type: "text/javascript" })));

async function loadInfo() {
  const info = await (await fetch("/api/info")).json();
  boards = info.boards;
  $("boards").innerHTML = boards.map((b) =>
    `<label><input type="radio" name="board" value="${b.id}" ${b.id === info.board ? "checked" : ""}>` +
    `<span><i class="swatch swatch-${b.id}"></i>${b.name}</span></label>`).join("");
  $("trial").hidden = !info.trial;
}
const picked = (name) => (document.querySelector(`input[name="${name}"]:checked`) || {}).value;
const boardOf = (id) => boards.find((b) => b.id === id) || { name: id || "board", direction: "clockwise" };

$("setup").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("btn-connect").disabled = true;
  const r = await post("/api/session", { board: picked("board"), mode: picked("mode"), duration: picked("dur"), reverse: $("reverse").checked });
  if (!r.ok) {
    $("btn-connect").disabled = false;
    addEvent("error", r.error || "Couldn't connect.");
    return;
  }
  $("fpv").src = "/stream.mjpg?" + Date.now();
});
$("btn-go").onclick = () => key("g");
$("btn-stop").onclick = () => key("space");
$("btn-finish").onclick = () => key("q");
$("btn-folder").onclick = async () => {
  const r = await post("/api/open-folder");
  if (!r.ok) addEvent("error", "Couldn't open the folder: " + (r.error || ""));
};

const MANUAL = new Set(["x", "c"]);
// Game-style manual driving (24 Dec.): keys HELD. W / Up: gas; S / Down: brake, then backward;
// A D / Left Right: steer. Let go: gas off, wheel back to straight. Sent 10 times a second; the
// car lets go by itself when nothing has come for half a second.
const PAD = { w: "gas", arrowup: "gas", s: "brake", arrowdown: "brake", a: "left", arrowleft: "left", d: "right", arrowright: "right" };
const held = new Set();
const manualOn = () => connected && picked("mode") === "manual";
function sendPad() {
  if (!manualOn()) return;
  post("/api/pad", { gas: held.has("gas"), brake: held.has("brake"),
                     steer: (held.has("right") ? 1 : 0) - (held.has("left") ? 1 : 0) });
}
setInterval(sendPad, 100);
document.addEventListener("keyup", (e) => {
  const p = PAD[e.key.toLowerCase()];
  if (p) { held.delete(p); sendPad(); }
});
window.addEventListener("blur", () => { held.clear(); sendPad(); });
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (PAD[k] && manualOn()) {
    e.preventDefault();
    if (!held.has(PAD[k])) { held.add(PAD[k]); sendPad(); }
    return;
  }
  if (k === " ") {                         // Space always stops, wherever the focus is
    e.preventDefault();
    if (connected) key("space");
    return;
  }
  if (!connected || e.repeat) return;
  if (k === "g") key("g");
  else if (k === "q" || k === "escape") key("q");
  else if (picked("mode") === "manual" && MANUAL.has(k)) key(k);
});

// --- drawing what came ---------------------------------------------------------------------
const STATE_TEXT = {
  idle: "Not connected", connecting: "Connecting to the car…", stopped: "Connected, stopped",
  driving: "Driving", error: "Problem",
};
const LIMITS = {
  "floor stop": "Stopped: the board's edge is ahead", "border stop": "Stopped: the board's edge is ahead",
  "lost line": "Can't see the road", "lane_switch": "Changed lane",
  "escape: stop": "Backing up to try the turn again", "escape: back": "Backing up to try the turn again",
};

function guide(s) {
  const b = boardOf((s.session && s.session.board) || picked("board"));
  switch (s.state) {
    case "connecting": return ["Connecting to the car…", "This takes a few seconds."];
    case "stopped": return [`Place the car on the ${b.name.toLowerCase()}, facing ${b.direction}.`,
      (s.mode === "manual" ? "Hold W to drive (no need for Go), A and D to steer, S to brake." : "Then press Go. It drives by itself; Space stops it.")];
    case "error": return ["Something went wrong.", s.error || "See the list below."];
    case "driving": return null;
    default: return ["Choose a board below and press Connect.", "The car won't move until you press Go."];
  }
}

function draw(s) {
  state = s.state || "idle";
  connected = ["connecting", "stopped", "driving"].includes(state);
  $("state").dataset.state = state;
  $("state-text").textContent = STATE_TEXT[state] || state;

  $("setup").hidden = connected;
  $("drive").hidden = !connected;
  $("btn-connect").disabled = connected;
  $("btn-go").disabled = state !== "stopped";
  $("btn-stop").disabled = state !== "driving";
  $("manual-help").hidden = !(connected && s.mode === "manual");

  const g = guide(s);
  $("guide").hidden = !g;
  $("guide").dataset.kind = state;
  if (g) { $("guide-title").textContent = g[0]; $("guide-text").textContent = g[1]; }
  $("fpv").classList.toggle("dim", state !== "driving");

  const t = s.run_time || 0;
  $("f-time").textContent = t.toFixed(1) + " s";
  const dur = s.session && s.session.duration;
  $("f-left-wrap").hidden = !(connected && dur);
  if (dur) $("f-left").textContent = Math.max(0, dur - t).toFixed(0) + " s";

  const live = state === "driving" || state === "stopped";
  const v = state === "driving" ? (s.speed_cm_s || 0) : 0;
  const deg = ARC_FROM + (ARC_TO - ARC_FROM) * Math.min(v, SPEED_MAX) / SPEED_MAX;
  $("needle").style.transform = `rotate(${deg}deg)`;
  $("speedo-arc").setAttribute("d", v > 0.05 ? arcPath(deg) : "");
  $("speed-num").textContent = v.toFixed(1);
  $("throttle").textContent = live ? Math.round(Math.abs(s.speed || 0)) : 0;

  const wheel = live ? (s.wheel ?? 50) : 50;
  $("wheel").style.transform = `rotate(${(wheel - 50) / 50 * 135}deg)`;
  const sd = live ? (s.steer_deg || 0) : 0;
  $("steer-deg").textContent = Math.abs(sd) < 0.5 ? "Straight" : `${Math.abs(sd).toFixed(0)}° ${sd > 0 ? "right" : "left"}`;
  $("fl").style.transform = $("fr").style.transform = `rotate(${sd}deg)`;
  drawPath(sd);

  meter("m-clear", "v-clear", live ? s.clearance : null, (x) => Math.min(1, x / 1.5),
    (x) => x < 0.3 ? "bad" : x < 0.6 ? "warn" : "ok", (x) => (x * 3.2).toFixed(1) + " cm");
  meter("m-floor", "v-floor", live ? s.floor : null, (x) => Math.min(1, x),
    (x) => x > 0.3 ? "bad" : x > 0.1 ? "warn" : "ok", (x) => Math.round(x * 100) + "%");
  $("r-limit").textContent = s.limit || "—";
  $("r-source").textContent = s.source || "—";
  $("r-walls").textContent = s.walls ?? "—";
  $("r-fps").textContent = s.fps ? s.fps.toFixed(0) : "—";
  $("r-lost").textContent = s.lost_frames ?? 0;
  $("r-cmd").textContent = s.wheel !== undefined ? `${Math.round(s.wheel)}% / ${Math.round(s.speed || 0)}%` : "—";

  const msg = LIMITS[s.limit];
  $("limit").hidden = !(connected && msg);
  if (msg) $("limit").textContent = msg;

  $("folder").textContent = s.folder || "A folder is made for each run when you connect.";
  $("btn-folder").disabled = !s.folder;
  drawEvents(s.events || []);
}

function meter(barId, valId, v, fill, level, text) {
  const bar = $(barId);
  if (v === null || v === undefined) { bar.style.width = "0"; $(valId).textContent = "—"; return; }
  bar.style.width = fill(v) * 100 + "%";
  bar.dataset.level = level(v);
  $(valId).textContent = text(v);
}

// The path the front wheels point along: a circle through the rear axle (the bicycle model).
function drawPath(deg) {
  const rear = [60, 119], front = [60, 61];
  const el = $("path-arc");
  if (Math.abs(deg) < 0.5) { el.setAttribute("d", "M60 61 L60 0"); return; }
  const R = WHEELBASE_PX / Math.tan(Math.abs(deg) * Math.PI / 180);
  const side = deg > 0 ? 1 : -1;
  const cx = rear[0] + side * R, cy = rear[1];
  const r0 = Math.hypot(front[0] - cx, front[1] - cy);
  const a1 = Math.atan2(front[1] - cy, front[0] - cx) + side * Math.min(1.6, 70 / R);
  el.setAttribute("d", `M${front[0]} ${front[1]} A${r0} ${r0} 0 0 ${side > 0 ? 1 : 0} ${cx + r0 * Math.cos(a1)} ${cy + r0 * Math.sin(a1)}`);
}

const EVENT_TEXT = { go: "Go", stop: "Stopped", end: "Run over", session: "Connected", error: "Problem" };
const STOP_TEXT = {
  "the board's border is ahead": "the board's edge was ahead",
  "the web page stopped answering": "this page stopped answering",
  "SPACE": "you pressed Stop",
};
function drawEvents(events) {
  for (const e of events) {
    if (e.time <= lastEventTime || e.kind === "run folder") continue;
    lastEventTime = e.time;
    addEvent(e.kind, STOP_TEXT[e.text] || e.text, e.time);
  }
}
function addEvent(kind, text, t) {
  const list = $("events");
  const empty = list.querySelector(".empty");
  if (empty) empty.remove();
  const li = document.createElement("li");
  li.dataset.kind = kind;
  li.innerHTML = "<time></time><span></span>";
  li.querySelector("time").textContent = new Date((t || Date.now() / 1000) * 1000).toLocaleTimeString("en-GB");
  const label = EVENT_TEXT[kind] || kind;
  li.querySelector("span").textContent = text ? `${label}: ${text}` : label;
  list.prepend(li);
}

function listen() {
  const es = new EventSource("/events");
  es.onmessage = (m) => draw(JSON.parse(m.data));
  es.onerror = () => {
    $("state").dataset.state = "error";
    $("state-text").textContent = "The program on this laptop is not answering";
  };
}

buildSpeedo();
loadInfo().then(listen);
$("fpv").src = "/stream.mjpg";
