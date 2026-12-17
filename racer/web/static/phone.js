// The phone's page: films the board from above while the car drives and sends the video into
// the run's folder, with the laptop-clock time its recording started (to line it up later with
// the car's frames in telemetry.jsonl).
"use strict";
const $ = (id) => document.getElementById(id);
let stream = null, recorder = null, chunks = [], recStart = 0, recStartServer = 0;
let offset = 0;                // laptop clock - phone clock, seconds
let folder = null, recFolder = null, lastState = "idle", sawDriving = false, wakeLock = null;
let mime = "";
const pageId = Math.random().toString(36).slice(2, 10);

function now() { return Date.now() / 1000; }
function serverNow() { return now() + offset; }

async function ping(state) {
  const t0 = now();
  try {
    const r = await (await fetch("/api/phone/state", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state, id: pageId }) })).json();
    const t1 = now();
    if (t1 - t0 < 0.3) offset = r.server_time - (t0 + t1) / 2;   // only quick answers set the clock
  } catch (e) { /* the laptop is away: try again */ }
}
const phoneState = () => recorder && recorder.state === "recording" ? "recording" : (stream ? "ready" : "no camera");
setInterval(() => ping(phoneState()), 1000);

async function openCamera() {
  if (!navigator.mediaDevices || !window.MediaRecorder) { $("fallback").hidden = false; $("start").disabled = true; return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } } });
    $("preview").srcObject = stream;
    mime = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm"].find((m) => MediaRecorder.isTypeSupported(m)) || "";
  } catch (e) {
    $("hint").textContent = "אין גישה למצלמה: " + e.message;
    $("start").disabled = true;
    $("fallback").hidden = false;
  }
}

async function startRec() {
  if (!stream || (recorder && recorder.state === "recording")) return;
  chunks = [];
  recorder = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 6e6 } : { videoBitsPerSecond: 6e6 });
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = send;
  recorder.start(1000);
  recStart = now(); recStartServer = serverNow(); recFolder = folder;
  $("rec").dataset.on = "1"; $("rec-text").textContent = "מצלם";
  $("start").disabled = true; $("stop").disabled = false;
  try { wakeLock = await navigator.wakeLock.request("screen"); } catch (e) { /* not offered */ }
  ping("recording");
}
function stopRec() {
  if (recorder && recorder.state === "recording") recorder.stop();
  $("rec").dataset.on = "0"; $("rec-text").textContent = "לא מצלם";
  $("stop").disabled = true;
  if (wakeLock) { wakeLock.release().catch(() => {}); wakeLock = null; }
}

async function send() {
  const type = (recorder && recorder.mimeType) || mime || "video/webm";
  const blob = new Blob(chunks, { type });
  await upload(blob, type, { start_server_time: recStartServer, end_server_time: serverNow(),
    seconds: now() - recStart, clock_offset: offset });
}
// Sent in pieces of 1 MB, each tried again a few times: the car's Wi-Fi is weak and busy with
// the car's own video. The video stays on the phone until the laptop says it is saved.
let pending = null;            // the last video not yet saved on the laptop
const PIECE = 1 << 20;

async function upload(blob, type, extra) {
  pending = { blob, type, extra, folder: recFolder || folder };
  $("again").hidden = true; $("keep").hidden = false;
  const id = Date.now().toString(36) + pageId;
  ping("uploading");
  try {
    for (let off = 0; off < blob.size; off += PIECE) {
      $("rec-text").textContent = `שולח ${Math.round(100 * off / blob.size)}%`;
      let ok = false;
      for (let tryNo = 0; tryNo < 6 && !ok; tryNo++) {
        try {
          const r = await fetch(`/api/phone/chunk?id=${id}&offset=${off}`, { method: "POST", body: blob.slice(off, off + PIECE) });
          ok = r.ok;
        } catch (e) { /* try again */ }
        if (!ok) await new Promise((res) => setTimeout(res, 1000 * (tryNo + 1)));
      }
      if (!ok) throw new Error("piece at " + off);
    }
    const meta = { folder: pending.folder, mime: type, user_agent: navigator.userAgent,
      width: stream ? stream.getVideoTracks()[0].getSettings().width : null,
      height: stream ? stream.getVideoTracks()[0].getSettings().height : null, ...extra };
    const r = await (await fetch("/api/phone/done", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, size: blob.size, meta }) })).json();
    if (!r.ok) throw new Error(r.error);
    $("rec-text").textContent = "נשמר במחשב: " + r.file;
    pending = null; $("keep").hidden = true;
  } catch (e) {
    $("rec-text").textContent = "השליחה נכשלה. הסרטון עדיין בטלפון.";
    $("again").hidden = false;
    ping("ready");
  }
  $("start").disabled = !stream;
}
function keepOnPhone() {
  if (!pending) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(pending.blob);
  a.download = `topdown_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.${pending.type.includes("mp4") ? "mp4" : "webm"}`;
  a.click();
}
$("again").onclick = () => pending && upload(pending.blob, pending.type, pending.extra);
$("keep").onclick = keepOnPhone;
window.addEventListener("beforeunload", (e) => { if (pending || (recorder && recorder.state === "recording")) e.preventDefault(); });

$("start").onclick = startRec;
$("stop").onclick = stopRec;
$("file").onchange = (e) => {
  const f = e.target.files[0];
  if (f) upload(f, f.type || "video/mp4", { start_server_time: null, note: "filmed in the camera app" });
};

// The car's state: start filming on the first GO, send when the session ends.
const es = new EventSource("/events");
es.onmessage = (m) => {
  const s = JSON.parse(m.data);
  if (s.folder) folder = s.folder;
  $("car").textContent = { driving: "נוסע", stopped: "עומד", idle: "אין סשן" }[s.state] || s.state;
  $("t").textContent = (s.run_time || 0).toFixed(1);
  if ($("auto").checked) {
    if (s.state === "driving" && !sawDriving) { sawDriving = true; startRec(); }
    if (s.state === "idle" && lastState !== "idle" && sawDriving) { sawDriving = false; stopRec(); }
  }
  lastState = s.state;
};
setInterval(() => {
  if (recorder && recorder.state === "recording") {
    const s = Math.floor(now() - recStart);
    $("dur").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }
}, 500);

openCamera();
