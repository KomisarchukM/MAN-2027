import "./style.css";

import { ApiError, PASSCODE_KEY, scanFile } from "./api.js";
import { clear, renderError, renderReport } from "./render.js";
import { validateFile } from "./validation.js";

const byId = (id) => document.getElementById(id);

const themeToggle = byId("theme-toggle");
const passcodeView = byId("passcode-view");
const passcodeForm = byId("passcode-form");
const passcodeInput = byId("passcode");
const passcodeError = byId("passcode-error");
const appView = byId("app-view");
const dropzone = byId("dropzone");
const fileInput = byId("file-input");
const fileHint = byId("file-hint");
const selectedFileLabel = byId("selected-file");
const scanButton = byId("scan-button");
const resetButton = byId("reset-button");
const statusLabel = byId("status");
const results = byId("results");

let selectedFile = null;

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  themeToggle.textContent = theme === "dark" ? "Light" : "Dark";
  themeToggle.setAttribute(
    "aria-label",
    `Switch to ${theme === "dark" ? "light" : "dark"} theme`,
  );
}

const savedTheme = localStorage.getItem("vpi.theme");
const preferredTheme = window.matchMedia("(prefers-color-scheme: dark)").matches
  ? "dark"
  : "light";
applyTheme(savedTheme === "dark" || savedTheme === "light" ? savedTheme : preferredTheme);

themeToggle.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("vpi.theme", next);
  applyTheme(next);
});

function showApp() {
  passcodeView.hidden = true;
  appView.hidden = false;
  passcodeError.hidden = true;
}

function showPasscode(message = "") {
  sessionStorage.removeItem(PASSCODE_KEY);
  appView.hidden = true;
  passcodeView.hidden = false;
  passcodeError.textContent = message;
  passcodeError.hidden = !message;
  passcodeInput.focus();
}

if (sessionStorage.getItem(PASSCODE_KEY)) {
  showApp();
} else {
  showPasscode();
}

passcodeForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const value = passcodeInput.value;
  if (!value) {
    return;
  }
  sessionStorage.setItem(PASSCODE_KEY, value);
  passcodeInput.value = "";
  showApp();
});

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) {
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function selectFile(file) {
  fileHint.hidden = true;
  selectedFileLabel.textContent = "";
  selectedFile = null;
  scanButton.disabled = true;

  const result = validateFile(file);
  if (!result.ok) {
    fileHint.textContent = result.message;
    fileHint.hidden = false;
    fileInput.value = "";
    return;
  }
  selectedFile = file;
  selectedFileLabel.textContent = `${file.name} · ${formatBytes(file.size)}`;
  scanButton.disabled = false;
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => {
  const [file] = fileInput.files;
  if (file) {
    selectFile(file);
  }
});
for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragover");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragover");
  });
}
dropzone.addEventListener("drop", (event) => {
  const [file] = event.dataTransfer.files;
  if (file) {
    selectFile(file);
  }
});

const STATUS_TEXT = {
  requesting: "Requesting a secure upload slot…",
  uploading: "Uploading the file to S3…",
  processing: "Scanning the upload…",
  completed: "Scan complete.",
  failed: "Scan failed.",
};

function showStatus(status) {
  statusLabel.textContent = STATUS_TEXT[status] || status;
}

function reset() {
  selectedFile = null;
  fileInput.value = "";
  selectedFileLabel.textContent = "";
  fileHint.hidden = true;
  statusLabel.textContent = "";
  scanButton.disabled = true;
  scanButton.textContent = "Scan file";
  resetButton.hidden = true;
  clear(results);
}

resetButton.addEventListener("click", reset);

scanButton.addEventListener("click", async () => {
  if (!selectedFile) {
    return;
  }
  const passcode = sessionStorage.getItem(PASSCODE_KEY);
  if (!passcode) {
    showPasscode("Enter the demo passcode to continue.");
    return;
  }

  scanButton.disabled = true;
  scanButton.textContent = "Scanning…";
  resetButton.hidden = true;
  clear(results);
  statusLabel.textContent = "";

  try {
    const report = await scanFile({
      file: selectedFile,
      passcode,
      onStatus: ({ status }) => showStatus(status),
    });
    if (report.status === "failed") {
      showStatus("failed");
      renderError(report.error || "The scan failed.", results);
    } else {
      showStatus("completed");
      renderReport(report, results);
    }
  } catch (error) {
    if (error instanceof ApiError && error.status === 401) {
      showPasscode("The passcode was rejected. Enter it again.");
      return;
    }
    showStatus("failed");
    let message = error instanceof Error ? error.message : "The scan failed.";
    if (error instanceof ApiError && error.retryAfter) {
      message += ` Retry after ${error.retryAfter} seconds.`;
    }
    renderError(message, results);
  } finally {
    scanButton.disabled = false;
    scanButton.textContent = "Scan file";
    resetButton.hidden = false;
  }
});