/* ============ CONFIG ============ */
const DEFAULT_API_BASE = "http://localhost:8000";
const API_BASE = (new URLSearchParams(location.search).get("api") || DEFAULT_API_BASE).replace(/\/+$/, "");
const REQUEST_TIMEOUT_MS = 0;   // 0 = no timeout (allows full matches / long videos)
const MAX_FILE_MB = 2000;       // 2 GB max file size
const CLASS_COLORS = { player: "#3cc83c", goalkeeper: "#ffd700", referee: "#ff3c3c", ball: "#ffffff" };

const $ = (id) => document.getElementById(id);
const el = {
  dropzone: $("dropzone"), fileInput: $("fileInput"), previewWrap: $("previewWrap"),
  previewVideo: $("previewVideo"), fileMeta: $("fileMeta"), analyzeBtn: $("analyzeBtn"),
  strideSelect: $("strideSelect"), banner: $("banner"), bannerTitle: $("bannerTitle"),
  bannerText: $("bannerText"), barFill: $("barFill"), errorBox: $("errorBox"),
  results: $("results"), resultVideo: $("resultVideo"), downloadBtn: $("downloadBtn"),
  classCards: $("classCards"), apiStatus: $("apiStatus"),
  statFps: $("statFps"), statFrames: $("statFrames"), statRes: $("statRes"), statTime: $("statTime"),
};

let selectedFile = null;
let previewUrl = null;
let resultUrl = null;
let busy = false;

/* ---------- API status / GPU check ---------- */
async function pingHealth() {
  setStatus("wait", "API: checking…");
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 30000);
    const r = await fetch(`${API_BASE}/health`, { signal: ctrl.signal });
    clearTimeout(t);
    const j = await r.json();
    if (j.status === "ok") {
      const hw = j.gpu_name ? ` · ${j.gpu_name}` : "";
      setStatus("ok", `API online${hw}`);
    } else {
      setStatus("bad", "API up, model not loaded");
      showError(`Backend reports: ${j.error || "model not loaded"}`);
    }
  } catch {
    setStatus("bad", "API unreachable");
  }
}
function setStatus(kind, text) {
  el.apiStatus.className = `pill pill-${kind}`;
  el.apiStatus.textContent = text;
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
  if (!["mp4", "mov", "avi"].includes(ext)) return showError("Please choose an .mp4, .mov or .avi file.");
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
    showBanner("Analyzing video…", "Running YOLO tracking on GPU…", null);
    timer = setInterval(() => {
      el.bannerText.textContent =
        `Detecting and tracking players, goalkeeper, referee and ball… ${Math.round((Date.now() - t0) / 1000)}s elapsed.`;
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
    card.className = "stat cls";
    card.style.setProperty("--c", CLASS_COLORS[name.toLowerCase()] || "#3b82f6");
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
  el.results.classList.remove("hidden");
  el.results.scrollIntoView({ behavior: "smooth", block: "start" });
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
  setBar(pct);
}
function setBar(pct) {
  if (pct === null) { el.barFill.classList.add("indeterminate"); el.barFill.style.width = ""; }
  else { el.barFill.classList.remove("indeterminate"); el.barFill.style.width = `${pct}%`; }
}
function hideBanner() { el.banner.classList.add("hidden"); }
function showError(msg) { el.errorBox.textContent = msg; el.errorBox.classList.remove("hidden"); }
function hideError() { el.errorBox.classList.add("hidden"); }

pingHealth();