import { analyzeVideo, getDetectors } from "./api.js";

const $ = (selector) => document.querySelector(selector);
const VIDEO_TYPES = ["video/mp4", "video/quicktime", "video/webm"];
let file = null;
let busy = false;
let ready = false;
let maxBytes = 100 * 1024 * 1024;
let previewURL = null;
let metadataURL = null;
let revision = 0;

function setMode(mode) {
  const video = mode === "video";
  $("#image-mode").hidden = video;
  $("#video-mode").hidden = !video;
  $("#tab-image").setAttribute("aria-selected", String(!video));
  $("#tab-video").setAttribute("aria-selected", String(video));
}
$("#tab-image").addEventListener("click", () => setMode("image"));
$("#tab-video").addEventListener("click", () => setMode("video"));

function selectedDetector() {
  const checked = document.querySelector("#v-detectors input:checked");
  return checked ? checked.value : null;
}

function updateControls() {
  $("#v-analyze").disabled = !ready || !file || !selectedDetector() || busy;
  $("#v-detector-controls").disabled = !ready || busy;
  $("#v-choose").disabled = busy;
  $("#v-replace").disabled = busy;
  $("#v-analyze").textContent = busy ? "Analyzing…" : "Analyze video";
  $("#video-mode .workspace").setAttribute("aria-busy", String(busy));
}

function clearResults() {
  $("#v-results").hidden = true;
  $("#v-timeline").replaceChildren();
  $("#v-warnings").replaceChildren();
  if (metadataURL) URL.revokeObjectURL(metadataURL);
  metadataURL = null;
}

function showError(message) {
  $("#v-error").textContent = message;
  $("#v-error").hidden = false;
}

function formatTime(seconds) {
  const whole = Math.floor(seconds);
  const tenths = Math.round((seconds - whole) * 10);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}.${tenths === 10 ? 9 : tenths}`;
}

function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function chooseFile(candidate) {
  if (!candidate || busy) return;
  $("#v-error").hidden = true;
  if (candidate.size > maxBytes) {
    showError(`Choose a video that is ${Math.round(maxBytes / 1048576)} MB or smaller.`);
    return;
  }
  if (!/\.(mp4|mov|webm)$/i.test(candidate.name) && !VIDEO_TYPES.includes(candidate.type)) {
    showError("Choose an MP4, MOV or WebM video.");
    return;
  }
  revision += 1;
  const version = revision;
  clearResults();
  file = null;
  $("#v-preview").hidden = true;
  $("#v-empty").hidden = false;
  $("#v-drop-zone").classList.remove("has-image");
  $("#v-filename").textContent = "Opening video…";
  $("#v-filesize").textContent = "";
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = URL.createObjectURL(candidate);
  const preview = $("#v-preview");
  preview.onloadedmetadata = () => {
    if (version !== revision) return;
    file = candidate;
    $("#v-empty").hidden = true;
    preview.hidden = false;
    $("#v-drop-zone").classList.add("has-image");
    $("#v-replace").hidden = false;
    $("#v-filename").textContent = file.name;
    $("#v-filesize").textContent = `${(file.size / 1048576).toFixed(1)} MB`;
    $("#v-status").textContent = "Ready to analyze.";
    updateControls();
  };
  preview.onerror = () => {
    if (version !== revision) return;
    // The browser may not decode every codec the server can; let the server decide.
    file = candidate;
    $("#v-empty").hidden = true;
    $("#v-drop-zone").classList.add("has-image");
    $("#v-replace").hidden = false;
    $("#v-filename").textContent = candidate.name;
    $("#v-filesize").textContent = `${(candidate.size / 1048576).toFixed(1)} MB`;
    $("#v-status").textContent = "Ready to analyze. The preview is unavailable in this browser.";
    updateControls();
  };
  preview.src = previewURL;
  updateControls();
}

function renderResults(result) {
  const verdict = $("#v-verdict");
  verdict.textContent = result.label === "fake" ? "Likely fake" : "Likely real";
  verdict.className = `verdict ${result.label}`;
  $("#v-confidence").textContent = `${percent(result.confidence)} confident`;
  $("#v-gauge-fill").style.width = `${(result.p_fake * 100).toFixed(1)}%`;
  $("#v-gauge-cutoff").style.left = `${(result.threshold * 100).toFixed(1)}%`;
  $("#v-score-detail").textContent =
    `Fake score ${percent(result.p_fake)} against a cutoff of ${percent(result.threshold)} ` +
    `(${result.aggregation} of ${result.frames.length} frames).`;
  const warnings = $("#v-warnings");
  warnings.hidden = result.warnings.length === 0;
  for (const text of result.warnings) {
    const item = document.createElement("li");
    item.textContent = text;
    warnings.append(item);
  }
  const rank = new Map(result.most_suspicious.map((index, place) => [index, place + 1]));
  for (const frame of result.frames) {
    const card = document.createElement("li");
    card.className = `frame-card${frame.flagged ? " flagged" : ""}`;
    const image = document.createElement("img");
    image.src = frame.thumbnail;
    image.alt = `Frame at ${formatTime(frame.timestamp)}, fake score ${percent(frame.score)}`;
    const meta = document.createElement("div");
    meta.className = "frame-meta";
    const row = document.createElement("div");
    row.className = "row";
    const time = document.createElement("span");
    time.textContent = formatTime(frame.timestamp);
    const score = document.createElement("strong");
    score.textContent = percent(frame.score);
    row.append(time, score);
    const bar = document.createElement("div");
    bar.className = "frame-bar";
    const fill = document.createElement("div");
    fill.style.width = `${(frame.score * 100).toFixed(1)}%`;
    const tick = document.createElement("i");
    tick.style.left = `${(result.threshold * 100).toFixed(1)}%`;
    bar.append(fill, tick);
    meta.append(row, bar);
    card.append(image, meta);
    if (rank.has(frame.index)) {
      const badge = document.createElement("span");
      badge.className = "rank-badge";
      badge.textContent = String(rank.get(frame.index));
      badge.title = "Highest fake score";
      card.append(badge);
    }
    $("#v-timeline").append(card);
  }
  const detector = result.detector;
  $("#v-detector-name").textContent = detector.name;
  $("#v-detector-kind").textContent = detector.kind === "external" ? "Third-party weights" : "Trained here";
  $("#v-detector-notes").textContent = detector.notes;
  $("#v-detector-license").textContent = detector.license ? `License: ${detector.license}` : "";
  const limits = $("#v-detector-limits");
  limits.replaceChildren();
  for (const text of detector.limits) {
    const item = document.createElement("li");
    item.textContent = text;
    limits.append(item);
  }
  $("#v-device").textContent =
    `${result.source.width}×${result.source.height} · ${result.source.duration}s · ${result.effective_device.toUpperCase()}`;
  const { frames, ...metadata } = result;
  metadata.source_file = file.name;
  metadata.frames = frames.map(({ thumbnail, ...rest }) => rest);
  metadataURL = URL.createObjectURL(new Blob([JSON.stringify(metadata, null, 2)], { type: "application/json" }));
  $("#v-download-json").href = metadataURL;
  $("#v-download-json").download = `video_${result.id}.json`;
  $("#v-results").hidden = false;
}

$("#v-choose").addEventListener("click", () => $("#v-file").click());
$("#v-replace").addEventListener("click", () => $("#v-file").click());
$("#v-file").addEventListener("change", (event) => {
  chooseFile(event.target.files[0]);
  event.target.value = "";
});
$("#v-detectors").addEventListener("change", () => {
  clearResults();
  updateControls();
});
const dropZone = $("#v-drop-zone");
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  chooseFile(event.dataTransfer.files[0]);
});
$("#v-analyze").addEventListener("click", async () => {
  if (!file || busy || !ready || !selectedDetector()) return;
  busy = true;
  const version = revision;
  clearResults();
  $("#v-error").hidden = true;
  $("#v-status").textContent = "Running locally. Long or large videos can take a minute.";
  updateControls();
  try {
    const result = await analyzeVideo(file, selectedDetector());
    if (version === revision) {
      renderResults(result);
      $("#v-status").textContent = "Analysis complete. Your result is below.";
    }
  } catch (error) {
    showError(error.message);
    $("#v-status").textContent = "Analysis did not finish. You can try again.";
  } finally {
    busy = false;
    updateControls();
  }
});

try {
  const config = await getDetectors();
  maxBytes = config.max_video_bytes;
  $("#v-hint").textContent = `MP4, MOV or WebM · Up to ${Math.round(maxBytes / 1048576)} MB and ${config.max_video_seconds} seconds`;
  $("#v-detectors").replaceChildren();
  for (const detector of config.detectors) {
    const label = document.createElement("label");
    label.className = "detector-option";
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "detector";
    radio.value = detector.name;
    radio.checked = detector.name === config.default;
    const text = document.createElement("span");
    text.textContent = detector.name;
    const small = document.createElement("small");
    small.textContent = detector.kind === "external" ? "Third-party weights" : "Trained in this project";
    text.append(small);
    label.append(radio, text);
    $("#v-detectors").append(label);
  }
  ready = true;
} catch {
  showError("Could not load the detector list. Check the server and reload this page.");
}
updateControls();
