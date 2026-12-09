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
  tacticsNote: $("tacticsNote"),
  tacticValues: {
    team1: [$("team1Defense"), $("team1Midfield"), $("team1Forward")],
    team2: [$("team2Defense"), $("team2Midfield"), $("team2Forward")],
  },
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
    s.textContent = `${(d.unique_tracks || {})[name] ?? 0} unique IDs`;
    card.append(l, v, s);
    el.classCards.appendChild(card);
  });

  el.statFps.textContent = d.fps ?? "–";
  el.statFrames.textContent = d.frames_processed ?? "–";
  el.statRes.textContent = d.resolution || "–";
  el.statTime.textContent = d.processing_seconds != null ? `${d.processing_seconds}s` : "–";
  renderPossession(d.possession, d.team_assignment);
  renderPasses(d.passes, d.team_assignment);
  renderTactics(d.tactics);
  renderHeatmaps(d.heatmaps);
  el.results.classList.remove("hidden");
  el.results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderTactics(tactics) {
  const zones = ["def", "mid", "fwd"];
  if (!tactics?.available) {
    el.tacticsNote.textContent = "No team-assigned player positions were available for this clip.";
    for (const team of ["team1", "team2"]) {
      for (const value of el.tacticValues[team]) value.textContent = "—";
    }
    return;
  }
  for (const team of ["team1", "team2"]) {
    const summary = tactics[team] || {};
    zones.forEach((zone, index) => {
      const amount = summary[zone];
      el.tacticValues[team][index].textContent =
        amount == null ? "—" : `${Number(amount).toFixed(0)}%`;
    });
  }
  el.tacticsNote.textContent =
    "Share of each team's tracked player observations in image-space thirds; not a calibrated field map.";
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
      team1: heatmaps.team1 ? decodeHeatmapBytes(heatmaps.team1) : null,
      team2: heatmaps.team2 ? decodeHeatmapBytes(heatmaps.team2) : null,
    };
    const expectedBytes = heatmapState.duration * heatmapState.slots * 2;
    if ([heatmapState.team1, heatmapState.team2].some((bytes) => bytes && bytes.length !== expectedBytes)) {
      throw new Error("Invalid heatmap data length");
    }
    const frameWidth = Math.max(1, Number(heatmaps.frame_width) || 16);
    const frameHeight = Math.max(1, Number(heatmaps.frame_height) || 9);
    const scale = Math.min(1, 480 / frameWidth, 360 / frameHeight);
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

  el.heatmapsNote.textContent =
    "Source: optical player tracking. One tracked position per player per second estimates time present, including off-ball movement. Touch maps need pass/touch event data; ball-territory maps need ball coordinates. These maps use screen coordinates, not a calibrated pitch, so camera pans or zooms can shift the pattern.";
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
  const windowSize = Math.max(1, Number(el.heatmapWindow.value) || 30);
  const playhead = Math.max(0, Number(el.resultVideo.currentTime) || 0);
  const key = [
    Math.floor(playhead), windowSize, el.team1Color.value, el.team2Color.value,
    el.resultVideo.paused,
  ].join("|");
  if (!force && key === lastHeatmapKey) return;
  if (!force && now - lastHeatmapDraw < 220) return;
  lastHeatmapDraw = now;
  lastHeatmapKey = key;

  const end = Math.min(heatmapState.duration - 1, Math.floor(playhead));
  const start = Math.max(0, end - windowSize + 1);
  const windowLength = end - start + 1;

  const team1Count = paintDynamicHeatmap(
    el.team1Heatmap, heatmapState.team1, start, end, windowLength
  );
  const team2Count = paintDynamicHeatmap(
    el.team2Heatmap, heatmapState.team2, start, end, windowLength
  );
  el.team1HeatmapCount.textContent = team1Count + " tracked samples";
  el.team2HeatmapCount.textContent = team2Count + " tracked samples";
  el.heatmapRange.textContent =
    (el.resultVideo.paused ? "Paused" : "Playing") + " · " +
    formatMatchTime(playhead) + " · previous " + windowLength + " sec";
}

function paintDynamicHeatmap(canvas, data, startSecond, endSecond, windowLength) {
  const context = canvas.getContext("2d");
  if (!context) return 0;
  const width = canvas.width;
  const height = canvas.height;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#192219";
  context.fillRect(0, 0, width, height);

  if (!data) {
    context.fillStyle = "rgba(220, 226, 210, .48)";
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
  const radius = Math.max(14, Math.min(width, height) * 0.13);
  let count = 0;

  densityContext.globalCompositeOperation = "lighter";
  for (let second = startSecond; second <= endSecond; second++) {
    const age = endSecond - second;
    const freshness = Math.max(0.22, 1 - 0.72 * age / Math.max(windowLength, 1));
    const baseOffset = second * heatmapState.slots * 2;
    for (let slot = 0; slot < heatmapState.slots; slot++) {
      const offset = baseOffset + slot * 2;
      const xByte = data[offset];
      const yByte = data[offset + 1];
      if (xByte === 255 || yByte === 255) continue;
      const x = xByte / 254 * (width - 1);
      const y = yByte / 254 * (height - 1);
      const glow = densityContext.createRadialGradient(x, y, 0, x, y, radius);
      glow.addColorStop(0, "rgba(255,255,255,.74)");
      glow.addColorStop(0.36, "rgba(255,255,255,.27)");
      glow.addColorStop(1, "rgba(255,255,255,0)");
      densityContext.globalAlpha = 0.16 * freshness;
      densityContext.fillStyle = glow;
      densityContext.beginPath();
      densityContext.arc(x, y, radius, 0, Math.PI * 2);
      densityContext.fill();
      count++;
    }
  }

  densityContext.globalCompositeOperation = "source-over";
  densityContext.globalAlpha = 1;
  const density = densityContext.getImageData(0, 0, width, height);
  const output = context.createImageData(width, height);
  const palette = [
    [0.00, [37, 79, 102]],
    [0.25, [44, 154, 125]],
    [0.50, [205, 198, 63]],
    [0.75, [241, 129, 42]],
    [1.00, [221, 48, 54]],
  ];
  for (let pixel = 0; pixel < density.data.length; pixel += 4) {
    const intensity = Math.min(1, density.data[pixel] / 150);
    let red = 25, green = 34, blue = 24;
    if (intensity > 0.015) {
      let upper = palette.findIndex((stop) => stop[0] >= intensity);
      if (upper < 1) upper = 1;
      const lowStop = palette[upper - 1];
      const highStop = palette[upper];
      const blend = (intensity - lowStop[0]) / (highStop[0] - lowStop[0]);
      red = Math.round(lowStop[1][0] + (highStop[1][0] - lowStop[1][0]) * blend);
      green = Math.round(lowStop[1][1] + (highStop[1][1] - lowStop[1][1]) * blend);
      blue = Math.round(lowStop[1][2] + (highStop[1][2] - lowStop[1][2]) * blend);
    }
    output.data[pixel] = red;
    output.data[pixel + 1] = green;
    output.data[pixel + 2] = blue;
    output.data[pixel + 3] = 255;
  }
  context.putImageData(output, 0, 0);
  context.strokeStyle = "rgba(235, 240, 225, .12)";
  context.lineWidth = 1;
  for (let divider = 1; divider < 4; divider++) {
    const x = Math.round(width * divider / 4);
    const y = Math.round(height * divider / 4);
    context.beginPath(); context.moveTo(x, 0); context.lineTo(x, height); context.stroke();
    context.beginPath(); context.moveTo(0, y); context.lineTo(width, y); context.stroke();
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
  el.possessionNote.textContent =
    `Share of estimated control across ${Number(possession.observed_frames).toLocaleString()} assigned frames${coverageText}. Brief loose-ball holds are included; longer gaps can remain unassigned.`;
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
    const team1Share = (team1 / total) * 100;
    const team2Share = (team2 / total) * 100;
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
