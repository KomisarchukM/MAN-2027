export class ApiError extends Error {
  constructor(status, message, code = "", retryAfter = "") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.retryAfter = retryAfter;
  }
}

export const PASSCODE_KEY = "vpi.passcode";

function baseUrl() {
  const value = import.meta.env.VITE_API_URL;
  if (!value) {
    throw new Error("VITE_API_URL is not configured.");
  }
  return value.replace(/\/+$/, "");
}

async function responsePayload(response) {
  const text = await response.text();
  if (!text) {
    return {};
  }
  try {
    return JSON.parse(text);
  } catch {
    return { text };
  }
}

function errorMessage(payload, status) {
  if (payload && typeof payload.error === "string") {
    return payload.error;
  }
  if (payload && typeof payload.message === "string") {
    return payload.message;
  }
  if (payload && typeof payload.text === "string" && payload.text) {
    const xml = new DOMParser().parseFromString(payload.text, "application/xml");
    const message = xml.querySelector("Message");
    if (message?.textContent) {
      return message.textContent;
    }
  }
  return `Request failed with HTTP ${status}.`;
}

async function apiRequest(path, { method = "GET", passcode, body, signal } = {}) {
  const headers = { Accept: "application/json" };
  if (passcode) {
    headers["X-Demo-Passcode"] = passcode;
  }
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  const response = await fetch(`${baseUrl()}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });
  const payload = await responsePayload(response);
  if (!response.ok) {
    throw new ApiError(
      response.status,
      errorMessage(payload, response.status),
      payload && typeof payload.code === "string" ? payload.code : "",
      response.headers.get("Retry-After") || "",
    );
  }
  return payload;
}

export function createJob({ filename, contentType, sizeBytes }, passcode, signal) {
  return apiRequest("/api/jobs", {
    method: "POST",
    passcode,
    body: { filename, content_type: contentType, size_bytes: sizeBytes },
    signal,
  });
}

export async function uploadToS3(upload, file, signal) {
  const form = new FormData();
  for (const [key, value] of Object.entries(upload.fields || {})) {
    form.append(key, value);
  }
  form.append("file", file, file.name);

  const response = await fetch(upload.url, {
    method: "POST",
    body: form,
    signal,
  });
  if (!response.ok) {
    const payload = await responsePayload(response);
    throw new ApiError(
      response.status,
      errorMessage(payload, response.status),
      "s3_upload_failed",
    );
  }
}

export function getJob(date, jobId, passcode, signal) {
  return apiRequest(
    `/api/jobs/${encodeURIComponent(date)}/${encodeURIComponent(jobId)}`,
    { passcode, signal },
  );
}

function delay(milliseconds, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(resolve, milliseconds);
    if (signal) {
      signal.addEventListener(
        "abort",
        () => {
          clearTimeout(timer);
          reject(new DOMException("Aborted", "AbortError"));
        },
        { once: true },
      );
    }
  });
}

export async function pollJob({
  date,
  jobId,
  passcode,
  signal,
  onStatus,
  intervalMs = 2500,
  timeoutMs = 360000,
}) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const report = await getJob(date, jobId, passcode, signal);
    onStatus?.(report);
    if (report.status === "completed" || report.status === "failed") {
      return report;
    }
    await delay(Math.min(intervalMs, Math.max(0, deadline - Date.now())), signal);
  }
  throw new ApiError(408, "The scan did not finish within 6 minutes.", "timeout");
}

export async function scanFile({ file, passcode, signal, onStatus }) {
  onStatus?.({ status: "requesting" });
  const job = await createJob(
    {
      filename: file.name,
      contentType: file.type || "application/octet-stream",
      sizeBytes: file.size,
    },
    passcode,
    signal,
  );
  onStatus?.({ status: "uploading" });
  await uploadToS3(job.upload, file, signal);
  onStatus?.({ status: "processing" });
  return pollJob({
    date: job.date,
    jobId: job.job_id,
    passcode,
    signal,
    onStatus,
  });
}