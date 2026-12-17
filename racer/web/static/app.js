// The driver's page: the car's camera, the instruments, GO / STOP, and a heartbeat that keeps the
// car allowed to drive (the car stops 1.5 s after this page stops answering).
"use strict";
const $ = (id) => document.getElementById(id);
const SPEED_MAX = 16;          // cm/s at the end of the speedometer
const ARC_FROM = -120, ARC_TO = 120;
const WHEELBASE_PX = 58;       // the front-wheels widget: front axle to rear axle
let info = {};
let active = false;            // a session is running
let lastEventTime = 0;

// --- the speedometer's face ------------------------------------------------------------------
function polar(deg, r) {
  const a = (deg - 90) * Math.PI / 180;
  return [120 + r * Math.cos(a), 120 + r * Math.sin(a)];
}
function buildSpeedo() {
  const g = $("speedo-ticks");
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
  g.innerHTML = html;
}
function arcPath(toDeg) {
  const [x1, y1] = polar(ARC_FROM, 104);
  const [x2, y2] = polar(toDeg, 104);
  const large = toDeg - ARC_FROM > 180 ? 1 : 0;
  return `M${x1} ${y1} A104 104 0 ${large} 1 ${x2} ${y2}`;
}

// --- talking to the laptop's program ---------------------------------------------------------
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  return r.json().catch(() => ({}));
}
const key = (k) => post("/api/key", { key: k });

// The heartbeat runs in a worker: a page's own timers slow down when its tab is in the background.
const beat = new Worker(URL.createObjectURL(new Blob([
  `setInterval(() => fetch("${location.origin}/api/heartbeat", {method: "POST"}).catch(() => {}), 300);`
], { type: "text/javascript" })));

async function loadInfo() {
  info = await (await fetch("/api/info")).json();
  const sel = $("board");
  sel.innerHTML = info.boards.filter((b) => !b.endsWith("_race") && b !== "race")
    .concat(info.boards.filter((b) => b.endsWith("_race") || b === "race"))
    .map((b) => `<option ${b === info.board ? "selected" : ""}>${b}</option>`).join("");
  $("phone-urls").innerHTML = (info.ips.length ? info.ips : ["<כתובת המחשב>"])
    .map((ip) => `<li>https://${ip}:${info.https_port}/phone</li>`).join("");
  if (info.dry_run || info.video) {
    $("state-text").textContent = info.video ? "ניסיון על סרטון" : "ניסיון בלי לשלוח לרכב";
  }
}

$("setup").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("btn-start").disabled = true;
  const r = await post("/api/session", { board: $("board").value, mode: $("mode").value, duration: $("duration").value });
  if (!r.ok) { $("btn-start").disabled = false; addLocalEvent("error", r.error || "הסשן לא התחיל"); }
  $("fpv").src = "/stream.mjpg?" + Date.now();
});
$("btn-go").onclick = () => key("g");
$("btn-stop").onclick = () => key("space");
$("btn-end").onclick = () => key("q");

const MANUAL = { w: "w", s: "s", a: "a", d: "d", x: "x", c: "c" };
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select") || e.repeat && e.key !== " ") return;
  const k = e.key.toLowerCase();
  if (k === " ") { e.preventDefault(); if (active) key("space"); return; }
  if (!active) return;
  if (k === "g") key("g");
  else if (k === "q" || k === "escape") key("q");
  else if ($("mode").value === "manual" && MANUAL[k]) key(MANUAL[k]);
});

// --- drawing what came --------------------------------------------------------------------
function setMeter(id, valId, v, full, warn, bad) {
  const bar = $(id);
  if (v === null || v === undefined) { bar.style.width = "0"; $(valId).textContent = "—"; return; }
  bar.style.width = Math.max(0, Math.min(1, v / full)) * 100 + "%";
  bar.dataset.level = v < bad ? "bad" : v < warn ? "warn" : "ok";
  $(valId).textContent = (v * 3.2).toFixed(1) + " ס״מ";
}
// How much of the way the car is turning is floor, not board (0 = all board).
function setFloor(v) {
  const bar = $("m-floor");
  if (v === null || v === undefined) { bar.style.width = "0"; $("v-floor").textContent = "—"; return; }
  bar.style.width = Math.min(1, v) * 100 + "%";
  bar.dataset.level = v > 0.3 ? "bad" : v > 0.1 ? "warn" : "ok";
  $("v-floor").textContent = Math.round(v * 100) + "%";
}

const LIMITS = {
  "floor stop": "שפת הלוח לפניו: עצר", "border stop": "שפת הלוח לפניו: עצר",
  "lost line": "לא רואה את הדרך", "lane_switch": "עבר נתיב",
};
const STATE_TEXT = { idle: "אין סשן", stopped: "עומד, מחכה ל-G", driving: "נוסע" };

function draw(s) {
  active = s.state === "driving" || s.state === "stopped";
  $("state").dataset.state = s.state || "idle";
  $("state-text").textContent = STATE_TEXT[s.state] || s.state;
  $("btn-start").disabled = active;
  $("btn-go").disabled = !active || s.state === "driving";
  $("btn-stop").disabled = !active;
  $("btn-end").disabled = !active;
  $("screen-empty").hidden = active;
  $("manual-help").hidden = !(active && s.mode === "manual");
  $("f-board").textContent = (s.session && s.session.board) || $("board").value || "—";
  $("f-time").textContent = (s.run_time || 0).toFixed(1);
  $("f-fps").textContent = (s.fps || 0).toFixed(0);
  const ph = $("f-phone");
  ph.dataset.on = s.phone_alive ? "1" : "0";
  ph.querySelector("b").textContent = !s.phone_alive ? "לא מחובר" :
    ({ recording: "מצלם", uploading: "שולח סרטון", saved: "הסרטון נשמר" }[s.phone] || "מחובר")
    + (s.phone_pages > 1 ? ` (${s.phone_pages} דפים פתוחים)` : "");

  const v = s.state === "driving" ? (s.speed_cm_s || 0) : 0;
  const deg = ARC_FROM + (ARC_TO - ARC_FROM) * Math.min(v, SPEED_MAX) / SPEED_MAX;
  $("needle").style.transform = `rotate(${deg}deg)`;
  $("speedo-arc").setAttribute("d", v > 0.05 ? arcPath(deg) : "");
  $("speed-num").textContent = v.toFixed(1);
  $("throttle").textContent = Math.round(Math.abs(s.speed || 0));
  if (s.limits && s.limits.speed_cap !== undefined) $("cap").textContent = Math.round(s.limits.speed_cap);

  const wheel = s.wheel ?? 50;
  $("wheel").style.transform = `rotate(${(wheel - 50) / 50 * 135}deg)`;
  $("wheel-pct").textContent = Math.round(wheel);
  const sd = s.steer_deg || 0;
  $("steer-deg").textContent = (sd > 0 ? "ימינה " : sd < 0 ? "שמאלה " : "") + Math.abs(sd).toFixed(1);
  $("fl").style.transform = $("fr").style.transform = `rotate(${sd}deg)`;
  drawPath(sd);

  setMeter("m-clear", "v-clear", s.clearance, 1.5, 0.6, 0.3);
  setFloor(s.floor);
  $("r-limit").textContent = s.limit || "—";
  $("r-source").textContent = s.source || "—";
  $("r-walls").textContent = s.walls ?? "—";
  $("r-lost").textContent = s.lost_frames ?? 0;
  const lim = $("limit");
  const msg = LIMITS[s.limit];
  lim.hidden = !(active && msg);
  if (msg) lim.textContent = msg;
  $("folder").textContent = s.folder || "—";
  drawEvents(s.events || []);
}

// The path the front wheels point along: a circle through the rear axle (the bicycle model).
function drawPath(deg) {
  const rear = [60, 119], front = [60, 61];
  const el = $("path-arc");
  if (Math.abs(deg) < 0.5) { el.setAttribute("d", `M60 61 L60 0`); return; }
  const R = WHEELBASE_PX / Math.tan(Math.abs(deg) * Math.PI / 180);
  const side = deg > 0 ? 1 : -1;
  const cx = rear[0] + side * R, cy = rear[1];
  const sweep = Math.min(1.6, 70 / R);                       // how much of the circle to draw
  const a0 = Math.atan2(front[1] - cy, front[0] - cx);
  const a1 = a0 + side * sweep;
  const r0 = Math.hypot(front[0] - cx, front[1] - cy);
  el.setAttribute("d", `M${front[0]} ${front[1]} A${r0} ${r0} 0 0 ${side > 0 ? 1 : 0} ${cx + r0 * Math.cos(a1)} ${cy + r0 * Math.sin(a1)}`);
}

const EVENT_TEXT = { go: "סע", stop: "עצר", end: "סוף", session: "סשן חדש", phone: "טלפון", error: "שגיאה", "run folder": "תיקייה" };
function drawEvents(events) {
  const list = $("events");
  for (const e of events) {
    if (e.time <= lastEventTime) continue;
    lastEventTime = e.time;
    addLocalEvent(e.kind, e.text, e.time);
  }
}
function addLocalEvent(kind, text, t) {
  const li = document.createElement("li");
  li.dataset.kind = kind;
  const time = new Date((t || Date.now() / 1000) * 1000).toLocaleTimeString("he-IL");
  li.innerHTML = `<time></time><span></span>`;
  li.querySelector("time").textContent = time;
  li.querySelector("span").textContent = (EVENT_TEXT[kind] || kind) + (text ? ": " + text : "");
  $("events").prepend(li);
}

function listen() {
  const es = new EventSource("/events");
  es.onmessage = (m) => draw(JSON.parse(m.data));
  es.onerror = () => { $("state").dataset.state = "error"; $("state-text").textContent = "אין קשר לתוכנה במחשב"; };
}

buildSpeedo();
loadInfo().then(listen);
$("fpv").src = "/stream.mjpg";
