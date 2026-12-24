import { analyze, getModels } from "./api.js";

const $ = (selector) => document.querySelector(selector);
let file = null;
let busy = false;
let ready = false;
let maxBytes = 10 * 1024 * 1024;
let previewURL = null;
let metadataURL = null;
let revision = 0;

function selectedModels() {
  return [...document.querySelectorAll("#models input:checked")].map((input) => input.value);
}

function updateControls() {
  $("#analyze").disabled = !ready || !file || !selectedModels().length || busy;
  $("#model-controls").disabled = !ready || busy;
  $("#choose").disabled = busy;
  $("#replace").disabled = busy;
  $("#analyze").textContent = busy ? "Analyzing…" : "Analyze image";
  $(".workspace").setAttribute("aria-busy", String(busy));
}

function clearResults() {
  $("#results").hidden = true;
  $("#result-cards").replaceChildren();
  if (metadataURL) URL.revokeObjectURL(metadataURL);
  metadataURL = null;
}

function showError(message) {
  $("#error").textContent = message;
  $("#error").hidden = false;
}

function chooseFile(candidate) {
  if (!candidate || busy) return;
  $("#error").hidden = true;
  if (candidate.size > maxBytes) {
    showError("Choose an image that is 10 MB or smaller.");
    return;
  }
  if (!/\.(jpe?g|png|webp)$/i.test(candidate.name) && !["image/jpeg", "image/png", "image/webp"].includes(candidate.type)) {
    showError("Choose a JPEG, PNG or WebP image.");
    return;
  }
  revision += 1;
  const version = revision;
  clearResults();
  file = null;
  $("#preview").hidden = true;
  $("#empty-image").hidden = false;
  $("#drop-zone").classList.remove("has-image");
  $("#filename").textContent = "Opening image…";
  $("#filesize").textContent = "";
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = URL.createObjectURL(candidate);
  const preview = $("#preview");
  preview.onload = () => {
    if (version !== revision) return;
    if (preview.naturalWidth * preview.naturalHeight > 20000000) {
      showError("Choose an image up to 20 megapixels.");
      return;
    }
    file = candidate;
    $("#empty-image").hidden = true;
    preview.hidden = false;
    $("#drop-zone").classList.add("has-image");
    $("#replace").hidden = false;
    $("#filename").textContent = file.name;
    $("#filesize").textContent = `${(file.size / 1024).toFixed(0)} KB`;
    $("#status").textContent = "Ready to analyze.";
    updateControls();
  };
  preview.onerror = () => {
    if (version !== revision) return;
    showError("This image could not be opened. Try another JPEG, PNG or WebP.");
    updateControls();
  };
  preview.src = previewURL;
  updateControls();
}

function renderResults(result) {
  const cards = $("#result-cards");
  for (const prediction of result.predictions) {
    const fragment = $("#result-template").content.cloneNode(true);
    fragment.querySelector(".model-name").textContent = prediction.display_name;
    fragment.querySelector(".result-label").textContent = prediction.label;
    const overlay = fragment.querySelector(".overlay");
    overlay.src = prediction.overlay;
    overlay.alt = `Grad-CAM input-crop overlay for ${prediction.display_name}`;
    for (const score of prediction.scores) {
      const row = document.createElement("div");
      row.className = "score-row";
      const heading = document.createElement("div");
      heading.className = "score-heading";
      const label = document.createElement("span");
      label.textContent = score.label;
      const value = document.createElement("span");
      value.textContent = `${(score.probability * 100).toFixed(1)}%`;
      heading.append(label, value);
      const bar = document.createElement("progress");
      bar.max = 1;
      bar.value = score.probability;
      bar.setAttribute("aria-label", `${prediction.display_name}: ${score.label}`);
      row.append(heading, bar);
      fragment.querySelector(".score-list").append(row);
    }
    cards.append(fragment);
  }
  $("#device").textContent = `${result.predictions.length} model${result.predictions.length === 1 ? "" : "s"} · ${result.effective_device.toUpperCase()}`;
  $("#download-image").href = result.comparison;
  $("#download-image").download = `prediction_${result.id}.png`;
  const { comparison, predictions, ...metadata } = result;
  metadata.source = file.name;
  metadata.predictions = predictions.map(({ overlay, ...prediction }) => prediction);
  metadataURL = URL.createObjectURL(new Blob([JSON.stringify(metadata, null, 2)], { type: "application/json" }));
  $("#download-json").href = metadataURL;
  $("#download-json").download = `prediction_${result.id}.json`;
  $("#results").hidden = false;
}

$("#choose").addEventListener("click", () => $("#file").click());
$("#replace").addEventListener("click", () => $("#file").click());
$("#file").addEventListener("change", (event) => {
  chooseFile(event.target.files[0]);
  event.target.value = "";
});
$("#models").addEventListener("change", () => {
  clearResults();
  updateControls();
});
const dropZone = $("#drop-zone");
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
$("#analyze").addEventListener("click", async () => {
  if (!file || busy || !ready || !selectedModels().length) return;
  busy = true;
  const version = revision;
  clearResults();
  $("#error").hidden = true;
  $("#status").textContent = "Running locally. First use may take longer while models load.";
  updateControls();
  try {
    const result = await analyze(file, selectedModels());
    if (version === revision) {
      renderResults(result);
      $("#status").textContent = "Analysis complete. Your results are below.";
    }
  } catch (error) {
    showError(error.message);
    $("#status").textContent = "Analysis did not finish. You can try again.";
  } finally {
    busy = false;
    updateControls();
  }
});

try {
  const config = await getModels();
  maxBytes = config.max_upload_bytes;
  $("#models").replaceChildren();
  for (const model of config.models) {
    const label = document.createElement("label");
    label.className = "model-option";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = model.name;
    checkbox.checked = config.selection.includes(model.name);
    const text = document.createElement("span");
    text.textContent = model.display_name;
    label.append(checkbox, text);
    $("#models").append(label);
  }
  ready = true;
} catch {
  showError("Could not load the model list. Check the server and reload this page.");
}
updateControls();
