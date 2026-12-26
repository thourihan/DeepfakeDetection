async function responseJSON(response) {
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error("The server is unavailable. Please try again.");
  }
  if (!response.ok) throw new Error(payload.detail || "The request failed. Please try again.");
  return payload;
}

export function getModels() {
  return fetch("/api/models").then(responseJSON);
}

export function analyze(file, models) {
  const query = new URLSearchParams();
  models.forEach((model) => query.append("model", model));
  return fetch(`/api/analyze?${query}`, {
    method: "POST",
    headers: { "Content-Type": file.type || "application/octet-stream", "X-Studio-Request": "1" },
    body: file,
  }).then(responseJSON);
}

export function getDetectors() {
  return fetch("/api/detectors").then(responseJSON);
}

export function analyzeVideo(file, detector) {
  const query = new URLSearchParams({ detector });
  return fetch(`/api/analyze-video?${query}`, {
    method: "POST",
    headers: { "Content-Type": file.type || "application/octet-stream", "X-Studio-Request": "1" },
    body: file,
  }).then(responseJSON);
}
