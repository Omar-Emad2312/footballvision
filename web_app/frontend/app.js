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
  team1Passes: $("team1Passes"), team2Passes: $("team2Passes"),
  team1PassesBar: $("team1PassesBar"), team2PassesBar: $("team2PassesBar"),
  passesNote: $("passesNote"),
  heatmapsPanel: $("heatmapsPanel"), team1Heatmap: $("team1Heatmap"),
  team2Heatmap: $("team2Heatmap"), team1HeatmapCount: $("team1HeatmapCount"),
  team2HeatmapCount: $("team2HeatmapCount"), heatmapsNote: $("heatmapsNote"),
  heatmapRange: $("heatmapRange"), heatmapWindow: $("heatmapWindow"),
  heatmapCoordTag: $("heatmapCoordTag"),
  statFps: $("statFps"), statFrames: $("statFrames"), statRes: $("statRes"), statTime: $("statTime"),
};

let selectedFile = null;
let previewUrl = null;
let resultUrl = null;
let busy = false;
let heatmapState = null;
let lastHeatmapDraw = 0;
let lastHeatmapKey = null;
const heatmapBuffers = new WeakMap();

el.resultVideo.addEventListener("timeupdate", () => scheduleHeatmapRender());
el.resultVideo.addEventListener("seeking", () => scheduleHeatmapRender());
el.resultVideo.addEventListener("seeked", () => scheduleHeatmapRender(true));
el.resultVideo.addEventListener("loadedmetadata", () => scheduleHeatmapRender(true));
el.resultVideo.addEventListener("play", () => scheduleHeatmapRender(true));
el.resultVideo.addEventListener("pause", () => scheduleHeatmapRender(true));
el.heatmapWindow.addEventListener("change", () => scheduleHeatmapRender(true));
el.team1Color.addEventListener("input", () => scheduleHeatmapRender(true));
el.team2Color.addEventListener("input", () => scheduleHeatmapRender(true));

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
el.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.fileInput.click();
  }
});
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
  el.resultVideo.pause();
  heatmapState = null;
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
    if (name.toLowerCase() === "ball") {
      const rate = (d.detection_rate_percent || {})[name];
      const frames = (d.frames_with_detection || {})[name] ?? 0;
      s.textContent = rate != null ? `seen in ${Number(rate).toFixed(0)}% of frames` : `${frames} frames`;
    } else {
      const uniq = (d.unique_tracks || {})[name] ?? 0;
      const avg = (d.avg_counts || {})[name];
      s.textContent = avg != null ? `${uniq} unique IDs · avg ${avg}/frame` : `${uniq} unique IDs`;
    }
    card.append(l, v, s);
    el.classCards.appendChild(card);
  });

  el.statFps.textContent = d.fps ?? "–";
  el.statFrames.textContent = d.frames_processed ?? "–";
  el.statRes.textContent = d.resolution || "–";
  el.statTime.textContent = d.processing_seconds != null ? `${d.processing_seconds}s` : "–";
  renderPossession(d.possession, d.team_assignment);
  renderPasses(d.passes, d.team_assignment);
  renderHeatmaps(d.heatmaps);
  el.results.classList.remove("hidden");
  el.results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderHeatmaps(heatmaps) {
  if (!heatmaps?.available) {
    el.heatmapsPanel.classList.add("hidden");
    heatmapState = null;
    return;
  }

  if (!heatmaps.team1 && !heatmaps.team2) {
    heatmapState = null;
    clearHeatmapCanvases("Restart backend");
    el.heatmapsPanel.classList.remove("hidden");
    el.heatmapRange.textContent = "Sync unavailable";
    el.heatmapsNote.textContent =
      "Playback-synced heatmap data is not available from this backend yet. Restart the backend and analyze the clip again.";
    return;
  }

  try {
    heatmapState = {
      duration: Number(heatmaps.duration_seconds) || 1,
      slots: Number(heatmaps.max_players_per_team) || 24,
      pitchCalibrated: Boolean(heatmaps.pitch_calibrated),
      team1: heatmaps.team1 ? decodeHeatmapBytes(heatmaps.team1) : null,
      team2: heatmaps.team2 ? decodeHeatmapBytes(heatmaps.team2) : null,
    };
    const expectedBytes = heatmapState.duration * heatmapState.slots * 2;
    if ([heatmapState.team1, heatmapState.team2].some((bytes) => bytes && bytes.length !== expectedBytes)) {
      throw new Error("Invalid heatmap data length");
    }
    const frameWidth = heatmapState.pitchCalibrated ? 1200 : Math.max(1, Number(heatmaps.frame_width) || 16);
    const frameHeight = heatmapState.pitchCalibrated ? 700 : Math.max(1, Number(heatmaps.frame_height) || 9);
    const scale = Math.min(1, 720 / frameWidth, 420 / frameHeight);
    for (const canvas of [el.team1Heatmap, el.team2Heatmap]) {
      canvas.width = Math.max(1, Math.round(frameWidth * scale));
      canvas.height = Math.max(1, Math.round(frameHeight * scale));
    }
  } catch {
    heatmapState = null;
    clearHeatmapCanvases("Data unavailable");
    el.heatmapsPanel.classList.remove("hidden");
    el.heatmapRange.textContent = "Sync unavailable";
    el.heatmapsNote.textContent = "The playback heatmap data could not be read. Restart the backend and analyze the clip again.";
    return;
  }

  if (el.heatmapCoordTag) {
    el.heatmapCoordTag.textContent = heatmapState.pitchCalibrated
      ? "Pitch calibrated · 120×70 m"
      : "Screen space";
  }
  el.heatmapsNote.textContent = heatmapState.pitchCalibrated
    ? "Homography-calibrated player positions mapped onto a standard 120×70 m pitch. Camera pans and zooms are compensated automatically."
    : "Screen-space player positions (pitch calibration was unavailable for this clip).";
  el.heatmapsPanel.classList.remove("hidden");
  lastHeatmapKey = null;
  scheduleHeatmapRender(true);
}

function clearHeatmapCanvases(message) {
  for (const [canvas, count] of [
    [el.team1Heatmap, el.team1HeatmapCount],
    [el.team2Heatmap, el.team2HeatmapCount],
  ]) {
    const context = canvas.getContext("2d");
    if (context) {
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.fillStyle = "#1a2119";
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.fillStyle = "rgba(220, 226, 210, .48)";
      context.font = "11px sans-serif";
      context.textAlign = "center";
      context.fillText(message, canvas.width / 2, canvas.height / 2);
    }
    count.textContent = "—";
  }
}

function decodeHeatmapBytes(encoded) {
  const raw = atob(encoded);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

function scheduleHeatmapRender(force = false) {
  if (!heatmapState) return;
  const now = performance.now();
  const windowValue = Number(el.heatmapWindow.value);
  const fullClip = !Number.isFinite(windowValue) || windowValue <= 0;
  const playhead = Math.max(0, Number(el.resultVideo.currentTime) || 0);
  const key = [
    fullClip ? "full" : Math.floor(playhead),
    fullClip ? 0 : windowValue,
    el.team1Color.value, el.team2Color.value,
    el.resultVideo.paused,
  ].join("|");
  if (!force && key === lastHeatmapKey) return;
  if (!force && now - lastHeatmapDraw < 220) return;
  lastHeatmapDraw = now;
  lastHeatmapKey = key;

  const end = fullClip
    ? heatmapState.duration - 1
    : Math.min(heatmapState.duration - 1, Math.floor(playhead));
  const start = fullClip ? 0 : Math.max(0, end - windowValue + 1);
  const windowLength = end - start + 1;

  const team1Count = paintDynamicHeatmap(
    el.team1Heatmap, heatmapState.team1, start, end, windowLength, fullClip
  );
  const team2Count = paintDynamicHeatmap(
    el.team2Heatmap, heatmapState.team2, start, end, windowLength, fullClip
  );
  el.team1HeatmapCount.textContent = team1Count + " positions";
  el.team2HeatmapCount.textContent = team2Count + " positions";
  el.heatmapRange.textContent = fullClip
    ? `Full clip · 00:00 – ${formatMatchTime(heatmapState.duration)}`
    : `${el.resultVideo.paused ? "Paused" : "Playing"} · ${formatMatchTime(playhead)} · last ${windowLength}s`;
}

function drawPitchBackground(context, width, height, padX, padY) {
  const pw = width - padX * 2;
  const ph = height - padY * 2;
  context.fillStyle = "#162618";
  context.fillRect(0, 0, width, height);

  // Mowed turf stripes
  const stripes = 12;
  const sw = pw / stripes;
  for (let i = 0; i < stripes; i++) {
    context.fillStyle = i % 2 === 0 ? "#1b311e" : "#172a1a";
    context.fillRect(padX + i * sw, padY, sw + 0.5, ph);
  }
}

function drawPitchMarkings(context, width, height, padX, padY) {
  const pw = width - padX * 2;
  const ph = height - padY * 2;
  const sx = pw / 120;
  const sy = ph / 70;
  const x = (m) => padX + m * sx;
  const y = (m) => padY + m * sy;

  context.save();
  context.strokeStyle = "rgba(242, 248, 238, 0.55)";
  context.fillStyle = "rgba(242, 248, 238, 0.65)";
  context.lineWidth = Math.max(1, Math.min(width, height) * 0.0045);

  // Outer pitch boundary & halfway line
  context.strokeRect(x(0), y(0), pw, ph);
  context.beginPath(); context.moveTo(x(60), y(0)); context.lineTo(x(60), y(70)); context.stroke();

  // Centre circle & spot (radius 9.15 m)
  context.beginPath();
  context.ellipse(x(60), y(35), 9.15 * sx, 9.15 * sy, 0, 0, Math.PI * 2);
  context.stroke();
  context.beginPath(); context.arc(x(60), y(35), 2.2, 0, Math.PI * 2); context.fill();

  // Penalty boxes (20.15 m x 41 m) & 6-yard goal boxes (5.5 m x 18.32 m)
  const pbTop = (70 - 41) / 2;
  const gbTop = (70 - 18.32) / 2;
  context.strokeRect(x(0), y(pbTop), 20.15 * sx, 41 * sy);
  context.strokeRect(x(120 - 20.15), y(pbTop), 20.15 * sx, 41 * sy);
  context.strokeRect(x(0), y(gbTop), 5.5 * sx, 18.32 * sy);
  context.strokeRect(x(120 - 5.5), y(gbTop), 5.5 * sx, 18.32 * sy);

  // Penalty spots (11 m) & penalty arcs
  context.beginPath(); context.arc(x(11), y(35), 2, 0, Math.PI * 2); context.fill();
  context.beginPath(); context.arc(x(109), y(35), 2, 0, Math.PI * 2); context.fill();
  context.beginPath();
  context.ellipse(x(11), y(35), 9.15 * sx, 9.15 * sy, 0, -0.68, 0.68);
  context.stroke();
  context.beginPath();
  context.ellipse(x(109), y(35), 9.15 * sx, 9.15 * sy, 0, Math.PI - 0.68, Math.PI + 0.68);
  context.stroke();

  // Goals (7.32 m wide)
  const goalTop = (70 - 7.32) / 2;
  const goalDepth = Math.max(3, padX * 0.55);
  context.strokeRect(x(0) - goalDepth, y(goalTop), goalDepth, 7.32 * sy);
  context.strokeRect(x(120), y(goalTop), goalDepth, 7.32 * sy);
  context.restore();
}

function paintDynamicHeatmap(canvas, data, startSecond, endSecond, windowLength, fullClip = false) {
  const context = canvas.getContext("2d");
  if (!context) return 0;
  const width = canvas.width;
  const height = canvas.height;
  const calibrated = Boolean(heatmapState?.pitchCalibrated);
  const padX = calibrated ? Math.round(width * 0.035) : 0;
  const padY = calibrated ? Math.round(height * 0.05) : 0;
  const pw = width - padX * 2;
  const ph = height - padY * 2;

  context.clearRect(0, 0, width, height);
  if (calibrated) {
    drawPitchBackground(context, width, height, padX, padY);
  } else {
    context.fillStyle = "#172719";
    context.fillRect(0, 0, width, height);
  }

  if (!data) {
    if (calibrated) drawPitchMarkings(context, width, height, padX, padY);
    context.fillStyle = "rgba(220, 226, 210, .55)";
    context.font = "11px sans-serif";
    context.textAlign = "center";
    context.fillText("No team positions", width / 2, height / 2);
    return 0;
  }

  let buffer = heatmapBuffers.get(canvas);
  if (!buffer || buffer.width !== width || buffer.height !== height) {
    buffer = document.createElement("canvas");
    buffer.width = width;
    buffer.height = height;
    heatmapBuffers.set(canvas, buffer);
  }
  const densityContext = buffer.getContext("2d", { willReadFrequently: true });
  densityContext.clearRect(0, 0, width, height);
  densityContext.fillStyle = "#000";
  densityContext.fillRect(0, 0, width, height);

  const radius = Math.max(16, Math.min(pw, ph) * 0.145);
  let count = 0;

  densityContext.globalCompositeOperation = "lighter";
  for (let second = startSecond; second <= endSecond; second++) {
    const age = endSecond - second;
    const freshness = fullClip ? 1.0 : Math.max(0.28, 1 - 0.65 * age / Math.max(windowLength, 1));
    const baseOffset = second * heatmapState.slots * 2;
    for (let slot = 0; slot < heatmapState.slots; slot++) {
      const offset = baseOffset + slot * 2;
      const xByte = data[offset];
      const yByte = data[offset + 1];
      if (xByte === 255 || yByte === 255) continue;
      const px = padX + (xByte / 254) * (pw - 1);
      const py = padY + (yByte / 254) * (ph - 1);
      const glow = densityContext.createRadialGradient(px, py, 0, px, py, radius);
      glow.addColorStop(0, "rgba(255,255,255,0.85)");
      glow.addColorStop(0.42, "rgba(255,255,255,0.34)");
      glow.addColorStop(1, "rgba(255,255,255,0)");
      densityContext.globalAlpha = (fullClip ? 0.14 : 0.22) * freshness;
      densityContext.fillStyle = glow;
      densityContext.beginPath();
      densityContext.arc(px, py, radius, 0, Math.PI * 2);
      densityContext.fill();
      count++;
    }
  }

  densityContext.globalCompositeOperation = "source-over";
  densityContext.globalAlpha = 1;
  const density = densityContext.getImageData(0, 0, width, height);
  // Adaptive normalization using the 98th-percentile-like peak so sparse & dense clips both pop!
  let maxVal = 0;
  for (let i = 0; i < density.data.length; i += 4) {
    if (density.data[i] > maxVal) maxVal = density.data[i];
  }
  const norm = Math.max(45, maxVal * 0.92);

  const heatCanvas = document.createElement("canvas");
  heatCanvas.width = width;
  heatCanvas.height = height;
  const heatCtx = heatCanvas.getContext("2d");
  const heatImg = heatCtx.createImageData(width, height);
  const palette = [
    [0.00, [34, 148, 128]],
    [0.32, [145, 212, 68]],
    [0.60, [248, 196, 44]],
    [0.82, [242, 102, 34]],
    [1.00, [218, 30, 48]],
  ];
  for (let p = 0; p < density.data.length; p += 4) {
    const raw = density.data[p];
    if (raw < 4) continue;
    const t = Math.min(1, raw / norm);
    let upper = palette.findIndex((stop) => stop[0] >= t);
    if (upper < 1) upper = 1;
    const low = palette[upper - 1];
    const high = palette[upper];
    const blend = (t - low[0]) / Math.max(1e-6, high[0] - low[0]);
    heatImg.data[p] = Math.round(low[1][0] + (high[1][0] - low[1][0]) * blend);
    heatImg.data[p + 1] = Math.round(low[1][1] + (high[1][1] - low[1][1]) * blend);
    heatImg.data[p + 2] = Math.round(low[1][2] + (high[1][2] - low[1][2]) * blend);
    heatImg.data[p + 3] = Math.round(Math.min(220, Math.pow(t, 0.72) * 215));
  }
  heatCtx.putImageData(heatImg, 0, 0);
  context.drawImage(heatCanvas, 0, 0);

  if (calibrated) {
    drawPitchMarkings(context, width, height, padX, padY);
  } else {
    context.strokeStyle = "rgba(235, 240, 225, .14)";
    context.lineWidth = 1;
    for (let divider = 1; divider < 4; divider++) {
      const gx = Math.round(width * divider / 4);
      const gy = Math.round(height * divider / 4);
      context.beginPath(); context.moveTo(gx, 0); context.lineTo(gx, height); context.stroke();
      context.beginPath(); context.moveTo(0, gy); context.lineTo(width, gy); context.stroke();
    }
  }
  return count;
}

function formatMatchTime(seconds) {
  const safeSeconds = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(safeSeconds / 3600);
  const minutes = Math.floor((safeSeconds % 3600) / 60);
  const remainder = safeSeconds % 60;
  const twoDigits = (value) => String(value).padStart(2, "0");
  return hours > 0
    ? twoDigits(hours) + ":" + twoDigits(minutes) + ":" + twoDigits(remainder)
    : twoDigits(minutes) + ":" + twoDigits(remainder);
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
    el.possessionNote.textContent = "No reliable ball-to-player contacts were available to estimate possession";
    return;
  }

  const first = Number(possession.team1_percent) || 0;
  const second = Number(possession.team2_percent) || 0;
  el.team1Possession.textContent = `${first.toFixed(1)}%`;
  el.team2Possession.textContent = `${second.toFixed(1)}%`;
  el.team1PossessionBar.style.width = `${first}%`;
  el.team2PossessionBar.style.width = `${second}%`;
  const coverage = Number(possession.coverage_percent);
  const coverageText = Number.isFinite(coverage) ? ` (${coverage.toFixed(1)}% of the clip)` : "";
  const timeText = (possession.team1_seconds != null && possession.team2_seconds != null)
    ? ` · Team 1: ${Number(possession.team1_seconds).toFixed(1)}s, Team 2: ${Number(possession.team2_seconds).toFixed(1)}s`
    : "";
  el.possessionNote.textContent =
    `Share of estimated control across ${Number(possession.observed_frames).toLocaleString()} assigned frames${coverageText}${timeText}.`;
}

function renderPasses(passes, assignment) {
  el.team1PassesBar.style.width = "0%";
  el.team2PassesBar.style.width = "0%";
  el.team1Passes.textContent = "—";
  el.team2Passes.textContent = "—";

  if (!assignment?.available) {
    el.passesNote.textContent = "Teams could not be separated by kit color in this clip; use contrasting kits to count passes.";
    return;
  }
  if (!passes?.available) {
    el.passesNote.textContent = "No reliable ball and player contacts were available to count passes.";
    return;
  }

  const team1 = Math.max(0, Number(passes.team1_passes) || 0);
  const team2 = Math.max(0, Number(passes.team2_passes) || 0);
  const total = team1 + team2;
  el.team1Passes.textContent = team1.toLocaleString();
  el.team2Passes.textContent = team2.toLocaleString();

  if (total > 0) {
    const team1Share = passes.team1_percent != null ? Number(passes.team1_percent) : (team1 / total) * 100;
    const team2Share = passes.team2_percent != null ? Number(passes.team2_percent) : (team2 / total) * 100;
    el.team1PassesBar.style.width = `${team1Share}%`;
    el.team2PassesBar.style.width = `${team2Share}%`;
    el.passesNote.textContent =
      `${total.toLocaleString()} total passes detected (${team1Share.toFixed(1)}% Team 1 · ${team2Share.toFixed(1)}% Team 2) from ball-to-player control transfers between teammates.`;
  } else {
    el.passesNote.textContent =
      "0 passes detected in this clip. Passes require confirmed ball control transferring between two distinct teammates.";
  }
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
