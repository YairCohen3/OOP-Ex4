// The phone's page: films the board from above while the car drives and sends the video into
// the run's folder, with the laptop-clock time its recording started (to line it up later with
// the car's frames in telemetry.jsonl).
"use strict";
const $ = (id) => document.getElementById(id);
let stream = null, recorder = null, chunks = [], recStart = 0, recStartServer = 0;
let offset = 0;                // laptop clock - phone clock, seconds
let folder = null, lastState = "idle", sawDriving = false, wakeLock = null;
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
  recStart = now(); recStartServer = serverNow();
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
async function upload(blob, type, extra) {
  $("rec-text").textContent = "שולח...";
  ping("uploading");
  const fd = new FormData();
  fd.append("video", new File([blob], type.includes("mp4") ? "topdown.mp4" : "topdown.webm", { type }));
  fd.append("meta", JSON.stringify({ folder, mime: type, user_agent: navigator.userAgent,
    width: stream ? stream.getVideoTracks()[0].getSettings().width : null,
    height: stream ? stream.getVideoTracks()[0].getSettings().height : null, ...extra }));
  try {
    const r = await (await fetch("/api/phone/upload", { method: "POST", body: fd })).json();
    $("rec-text").textContent = r.ok ? "נשמר במחשב" : "השליחה נכשלה";
  } catch (e) {
    $("rec-text").textContent = "השליחה נכשלה, נסה שוב";
  }
  $("start").disabled = !stream;
}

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
