const API_BASE = "";

async function handleResponse(res) {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      // ignore parse error
    }
    throw new Error(msg);
  }
  return res.json();
}

export async function fetchModels() {
  const res = await fetch(`${API_BASE}/api/models`);
  return handleResponse(res);
}

export async function uploadDatasets(trainFile, testFile = null) {
  const form = new FormData();
  form.append("train_file", trainFile);
  if (testFile) {
    form.append("test_file", testFile);
  }
  const res = await fetch(`${API_BASE}/api/datasets/upload`, {
    method: "POST",
    body: form,
  });
  return handleResponse(res);
}

export async function loadSampleDataset(name, dualSplit = false) {
  const res = await fetch(`${API_BASE}/api/datasets/sample/${encodeURIComponent(name)}?dual_split=${dualSplit}`, {
    method: "POST",
  });
  return handleResponse(res);
}

export async function runEDA(payload) {
  const res = await fetch(`${API_BASE}/api/eda`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}

export async function trainCustomModel(payload) {
  const res = await fetch(`${API_BASE}/api/train/custom`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}

export async function startAutoML(payload) {
  const res = await fetch(`${API_BASE}/api/train/automl`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}

export async function startDeepAutoTune(payload) {
  const res = await fetch(`${API_BASE}/api/train/autotune`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}

export async function getJobStatus(jobId) {
  const res = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`);
  return handleResponse(res);
}

export async function predictSingleRow(runId, row) {
  const res = await fetch(`${API_BASE}/api/runs/${encodeURIComponent(runId)}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ row }),
  });
  return handleResponse(res);
}

export function getDownloadModelUrl(runId) {
  return `${API_BASE}/api/runs/${encodeURIComponent(runId)}/download-model`;
}

export function getDownloadPredictionsUrl(runId) {
  return `${API_BASE}/api/runs/${encodeURIComponent(runId)}/download-predictions`;
}

