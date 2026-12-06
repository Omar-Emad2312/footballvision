/* ============ CONFIG ============ */
const DEFAULT_API_BASE = "http://localhost:8000";
const API_BASE = (new URLSearchParams(location.search).get("api") || DEFAULT_API_BASE).replace(/\/+$/, "");
const REQUEST_TIMEOUT_MS = 0;   // 0 = no timeout (allows full matches / long videos)
const MAX_FILE_MB = 2000;       // 2 GB max file size
const VIDEO_EXTENSIONS = new Set(["mp4", "mov", "avi", "mkv", "webm", "m4v", "mpg", "mpeg", "mts", "m2ts", "ts", "wmv", "3gp", "flv", "ogv", "mxf"]);
const $ = (id) => document.getElementById(id);
const el = {
  dropzone: $("dropzone"), fileInput: $("fileInput"), previewWrap: $("previewWrap"),
  previewVideo: $("previewVideo"), fileMeta: $("fileMeta"), analyzeBtn: $("analyzeBtn"),
  strideSelect: $("strideSelect"), banner: $("banner"), bannerTitle: $("bannerTitle"),
  bannerText: $("bannerText"), barFill: $("barFill"), errorBox: $("errorBox"),
  results: $("results"), resultVideo: $("resultVideo"), downloadBtn: $("downloadBtn"),
  classCards: $("classCards"), apiStatus: $("apiStatus"),
  statusText: document.querySelector(".status-text"), progressLabel: $("progressLabel"),
  team1Color: $("team1Color"), team2Color: $("team2Color"),
  team1Possession: $("team1Possession"), team2Possession: $("team2Possession"),
  team1PossessionBar: $("team1PossessionBar"), team2PossessionBar: $("team2PossessionBar"),
  possessionNote: $("possessionNote"),
  statFps: $("statFps"), statFrames: $("statFrames"), statRes: $("statRes"), statTime: $("statTime"),
};

let selectedFile = null;
let previewUrl = null;
let resultUrl = null;
let busy = false;

/* ---------- API status / GPU check ---------- */
async function pingHealth() {
  setStatus("wait", "Checking service");
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 30000);
    const r = await fetch(`${API_BASE}/health`, { signal: ctrl.signal });
    clearTimeout(t);
    const j = await r.json();
    if (j.status === "ok") {
      const hw = j.gpu_name ? ` · ${j.gpu_name}` : "";
      setStatus("ok", `Service online${hw}`);
    } else {
      setStatus("bad", "Model unavailable");
      showError(`Backend reports: ${j.error || "model not loaded"}`);
    }
  } catch {
    setStatus("bad", "Service unavailable");
  }
}
function setStatus(kind, text) {
  el.apiStatus.className = `status status-${kind}`;
  el.statusText.textContent = text;
}

/* ---------- File selection ---------- */
el.dropzone.addEventListener("click", () => el.fileInput.click());
el.dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") el.fileInput.click(); });
el.fileInput.addEventListener("change", () => el.fileInput.files[0] && selectFile(el.fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.remove("drag"); }));
el.dropzone.addEventListener("drop", (e) => e.dataTransfer.files[0] && selectFile(e.dataTransfer.files[0]));

function selectFile(file) {
  hideError();
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  if (!file.type.startsWith("video/") && !VIDEO_EXTENSIONS.has(ext)) return showError("Please choose a video file in a supported format.");
  if (file.size > MAX_FILE_MB * 1024 * 1024) return showError(`File is too large (max ${MAX_FILE_MB} MB).`);
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  el.previewVideo.src = previewUrl;
  el.fileMeta.textContent = `· ${file.name} (${(file.size / 1048576).toFixed(1)} MB)`;
  el.previewWrap.classList.remove("hidden");
  el.analyzeBtn.disabled = false;
}

/* ---------- Analyze ---------- */
el.analyzeBtn.addEventListener("click", analyze);

function analyze() {
  if (!selectedFile || busy) return;
  busy = true;
  el.analyzeBtn.disabled = true;
  hideError();
  el.results.classList.add("hidden");

  const form = new FormData();
  form.append("file", selectedFile);
  form.append("frame_stride", el.strideSelect.value);
  form.append("team1_color", el.team1Color.value);
  form.append("team2_color", el.team2Color.value);

  const xhr = new XMLHttpRequest();
  xhr.open("POST", `${API_BASE}/predict/video`);
  xhr.timeout = REQUEST_TIMEOUT_MS;

  showBanner("Uploading video…", "Sending video to backend…", 0);

  let timer = null;
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) setBar((e.loaded / e.total) * 100);
  };
  xhr.upload.onload = () => {
    const t0 = Date.now();
    showBanner("Analyzing video…", "Detecting and tracking match objects…", null);
    timer = setInterval(() => {
      el.bannerText.textContent =
        `Detecting and tracking players, officials and ball… ${Math.round((Date.now() - t0) / 1000)}s elapsed.`;
    }, 1000);
  };
  const finish = () => { clearInterval(timer); busy = false; el.analyzeBtn.disabled = !selectedFile; hideBanner(); };

  xhr.onload = () => {
    finish();
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch { /* non-JSON error */ }
    if (xhr.status >= 200 && xhr.status < 300) return renderResults(data);
    const detail = typeof data.detail === "string" ? data.detail : `Server error (${xhr.status}).`;
    showError(detail);
  };
  xhr.onerror = () => { finish(); showError("Could not reach the backend. Check that uvicorn is running on port 8000."); };
  xhr.ontimeout = () => { finish(); showError("The request timed out."); };
  xhr.send(form);
}

/* ---------- Results ---------- */
function renderResults(d) {
  resultUrl = `${API_BASE}${d.video_url}`;
  el.resultVideo.src = resultUrl;
  el.resultVideo.load();

  el.classCards.replaceChildren();
  Object.entries(d.counts || {}).forEach(([name, count]) => {
    const card = document.createElement("div");
    const typeClass = name.toLowerCase().replace(/[^a-z0-9-]/g, "-");
    card.className = `stat cls type-${typeClass}`;
    const l = document.createElement("span"); l.className = "stat-label"; l.textContent = name;
    const v = document.createElement("span"); v.className = "stat-value"; v.textContent = count;
    const s = document.createElement("span"); s.className = "stat-sub";
    s.textContent = `${(d.unique_tracks || {})[name] ?? 0} unique IDs`;
    card.append(l, v, s);
    el.classCards.appendChild(card);
  });

  el.statFps.textContent = d.fps;
  el.statFrames.textContent = d.frames_processed;
  el.statRes.textContent = d.resolution || "–";
  el.statTime.textContent = `${d.processing_seconds}s`;
  renderPossession(d.possession, d.team_assignment);
  el.results.classList.remove("hidden");
  el.results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderPossession(possession, assignment) {
  const team1 = el.team1Color.value;
  const team2 = el.team2Color.value;
  document.documentElement.style.setProperty("--team1", team1);
  document.documentElement.style.setProperty("--team2", team2);
  el.team1PossessionBar.style.width = "0%";
  el.team2PossessionBar.style.width = "0%";
  el.team1Possession.textContent = "—";
  el.team2Possession.textContent = "—";

  if (!assignment?.available) {
    el.possessionNote.textContent = "Teams could not be separated by kit color in this clip; use contrasting kits for an estimate";
    return;
  }
  if (!possession?.available) {
    el.possessionNote.textContent = "No close ball-to-player detections were available to estimate possession";
    return;
  }

  const first = Number(possession.team1_percent) || 0;
  const second = Number(possession.team2_percent) || 0;
  el.team1Possession.textContent = `${first.toFixed(1)}%`;
  el.team2Possession.textContent = `${second.toFixed(1)}%`;
  el.team1PossessionBar.style.width = `${first}%`;
  el.team2PossessionBar.style.width = `${second}%`;
  el.possessionNote.textContent = `Estimated from ${Number(possession.observed_frames).toLocaleString()} frames with a detected ball near a tracked player`;
}

el.downloadBtn.addEventListener("click", async () => {
  if (!resultUrl) return;
  el.downloadBtn.disabled = true;
  try {
    const blob = await (await fetch(resultUrl)).blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `football-analysis-${Date.now()}.mp4`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  } catch {
    window.open(resultUrl, "_blank");
  } finally {
    el.downloadBtn.disabled = false;
  }
});

/* ---------- UI helpers ---------- */
function showBanner(title, text, pct) {
  el.banner.classList.remove("hidden");
  el.bannerTitle.textContent = title;
  el.bannerText.textContent = text;
  el.progressLabel.textContent = "";
  setBar(pct);
}
function setBar(pct) {
  if (pct === null) { el.barFill.classList.add("indeterminate"); el.barFill.style.width = ""; el.progressLabel.textContent = ""; }
  else { el.barFill.classList.remove("indeterminate"); el.barFill.style.width = `${pct}%`; el.progressLabel.textContent = `${Math.round(pct)}%`; }
}
function hideBanner() { el.banner.classList.add("hidden"); }
function showError(msg) { el.errorBox.textContent = msg; el.errorBox.classList.remove("hidden"); }
function hideError() { el.errorBox.classList.add("hidden"); }

pingHealth();
