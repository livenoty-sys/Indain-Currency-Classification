(() => {
  const MAX_FILE_BYTES = 10 * 1024 * 1024;
  const ALLOWED_MIME_TYPES = new Set([
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/gif",
  ]);
  const ALLOWED_EXTENSIONS = /\.(jpe?g|png|webp|bmp|gif)$/i;

  const fileInput = document.getElementById("file-input");
  const dropZone = document.getElementById("drop-zone");
  const dropZoneEmpty = document.getElementById("drop-zone-empty");
  const previewWrapper = document.getElementById("preview-wrapper");
  const previewImage = document.getElementById("preview-image");
  const previewMeta = document.getElementById("preview-meta");

  const validationError = document.getElementById("validation-error");
  const validationErrorText = document.getElementById("validation-error-text");

  const classifyBtn = document.getElementById("classify-btn");
  const classifyBtnText = document.getElementById("classify-btn-text");
  const btnSpinner = document.getElementById("btn-spinner");
  const resetBtn = document.getElementById("reset-btn");
  const tryAnotherBtn = document.getElementById("try-another-btn");
  const errorRetryBtn = document.getElementById("error-retry-btn");

  const serverStatus = document.getElementById("server-status");
  const serverStatusText = document.getElementById("server-status-text");

  const stateIdle = document.getElementById("state-idle");
  const stateLoading = document.getElementById("state-loading");
  const stateError = document.getElementById("state-error");
  const stateResult = document.getElementById("state-result");

  const predictionErrorText = document.getElementById("prediction-error-text");
  const predictedDenomination = document.getElementById("predicted-denomination");
  const predictedConfidence = document.getElementById("predicted-confidence");
  const confidenceMeterFill = document.getElementById("confidence-meter-fill");
  const probabilityList = document.getElementById("probability-list");
  const resultLive = document.getElementById("result-live");
  const denomChips = document.querySelectorAll(".denom-chip");

  let selectedFile = null;
  let previewObjectUrl = null;
  let isPredicting = false;
  let modelReady = true;

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showValidationError(message) {
    validationErrorText.textContent = message;
    validationError.hidden = false;
  }

  function clearValidationError() {
    validationError.hidden = true;
    validationErrorText.textContent = "";
  }

  function clearActiveDenomChip() {
    denomChips.forEach((chip) => chip.classList.remove("active"));
  }

  function highlightDenomChip(denom) {
    denomChips.forEach((chip) => {
      chip.classList.toggle("active", chip.dataset.denom === denom);
    });
  }

  function setResultView(mode) {
    stateIdle.hidden = mode !== "idle";
    stateLoading.hidden = mode !== "loading";
    stateError.hidden = mode !== "error";
    stateResult.hidden = mode !== "result";
  }

  function setLoading(loading) {
    isPredicting = loading;
    classifyBtn.disabled = loading || !selectedFile || !modelReady;
    resetBtn.disabled = loading;
    btnSpinner.hidden = !loading;
    classifyBtnText.textContent = loading ? "Classifying…" : "Classify";
    if (loading) {
      setResultView("loading");
      resultLive.textContent = "Analyzing banknote image.";
    }
  }

  function revokePreviewUrl() {
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
  }

  function resetAll() {
    selectedFile = null;
    fileInput.value = "";
    revokePreviewUrl();
    previewImage.removeAttribute("src");
    previewMeta.textContent = "";
    previewWrapper.hidden = true;
    dropZoneEmpty.hidden = false;
    dropZone.classList.remove("has-preview", "drag-over");
    resetBtn.hidden = true;
    classifyBtn.disabled = true;
    clearValidationError();
    clearActiveDenomChip();
    setResultView("idle");
    resultLive.textContent = "Ready for a new banknote image.";
  }

  function validateFile(file) {
    if (!file) {
      return "Please select an image file.";
    }
    if (file.size === 0) {
      return "The selected file is empty (0 bytes).";
    }
    if (file.size > MAX_FILE_BYTES) {
      return `The file (${formatBytes(file.size)}) exceeds the 10 MB limit.`;
    }
    const typeOk = file.type ? ALLOWED_MIME_TYPES.has(file.type.toLowerCase()) : false;
    const extOk = file.name ? ALLOWED_EXTENSIONS.test(file.name) : false;
    if (!typeOk && !extOk) {
      return "Unsupported file format. Please choose a JPG, PNG, WEBP, BMP, or GIF image.";
    }
    return null;
  }

  function handleSelectedFile(file) {
    clearValidationError();
    clearActiveDenomChip();

    const err = validateFile(file);
    if (err) {
      selectedFile = null;
      fileInput.value = "";
      revokePreviewUrl();
      previewWrapper.hidden = true;
      dropZoneEmpty.hidden = false;
      dropZone.classList.remove("has-preview");
      resetBtn.hidden = true;
      classifyBtn.disabled = true;
      showValidationError(err);
      setResultView("idle");
      return;
    }

    revokePreviewUrl();
    const objectUrl = URL.createObjectURL(file);
    previewObjectUrl = objectUrl;
    selectedFile = file;

    previewImage.onload = () => {
      const dims =
        previewImage.naturalWidth && previewImage.naturalHeight
          ? `${previewImage.naturalWidth}×${previewImage.naturalHeight} px · `
          : "";
      previewMeta.textContent = `${file.name || "pasted-image"} · ${dims}${formatBytes(file.size)}`;
    };

    previewImage.onerror = () => {
      revokePreviewUrl();
      selectedFile = null;
      fileInput.value = "";
      previewWrapper.hidden = true;
      dropZoneEmpty.hidden = false;
      dropZone.classList.remove("has-preview");
      resetBtn.hidden = true;
      classifyBtn.disabled = true;
      showValidationError("Could not decode image preview. Please choose a valid image file.");
    };

    previewImage.src = objectUrl;
    dropZoneEmpty.hidden = true;
    previewWrapper.hidden = false;
    dropZone.classList.add("has-preview");
    resetBtn.hidden = false;
    classifyBtn.disabled = !modelReady;
    setResultView("idle");
  }

  function renderPrediction(data) {
    const confidencePct = Math.max(0, Math.min(100, data.confidence * 100));
    predictedDenomination.textContent = data.display_label;
    predictedConfidence.textContent = `${confidencePct.toFixed(1)}%`;
    confidenceMeterFill.style.width = `${confidencePct.toFixed(1)}%`;

    highlightDenomChip(data.denomination);

    probabilityList.innerHTML = "";
    for (const item of data.probabilities || []) {
      const pct = Math.max(0, Math.min(100, item.probability * 100));
      const li = document.createElement("li");
      li.className = `prob-row${item.denomination === data.denomination ? " top" : ""}`;

      const label = document.createElement("span");
      label.className = "prob-label";
      label.textContent = item.display_label;

      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      fill.className = "prob-fill";
      fill.style.width = `${pct.toFixed(1)}%`;
      track.appendChild(fill);

      const value = document.createElement("span");
      value.className = "prob-pct";
      value.textContent = `${pct.toFixed(1)}%`;

      li.append(label, track, value);
      probabilityList.appendChild(li);
    }

    setResultView("result");
    resultLive.textContent = `Predicted denomination ${data.display_label} with ${confidencePct.toFixed(1)} percent confidence.`;
  }

  async function classifySelectedImage() {
    if (!selectedFile || isPredicting) return;
    if (!modelReady) {
      predictionErrorText.textContent =
        "The classification model is not loaded on the server. Check the server logs and restart.";
      setResultView("error");
      return;
    }

    clearValidationError();
    setLoading(true);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      let payload = null;
      try {
        payload = await response.json();
      } catch {
        payload = null;
      }

      if (!response.ok) {
        const message =
          (payload && payload.detail) ||
          `Server returned status ${response.status}.`;
        if (response.status === 400 || response.status === 413) {
          showValidationError(message);
          setResultView("idle");
        } else {
          predictionErrorText.textContent = message;
          setResultView("error");
          resultLive.textContent = `Prediction error: ${message}`;
        }
        return;
      }

      renderPrediction(payload);
    } catch {
      const msg =
        "Unable to reach the classification server. Please verify the FastAPI backend is running and try again.";
      predictionErrorText.textContent = msg;
      setResultView("error");
      resultLive.textContent = msg;
    } finally {
      setLoading(false);
    }
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (res.ok && data.model_loaded) {
        modelReady = true;
        serverStatus.classList.add("ready");
        serverStatus.classList.remove("error");
        serverStatusText.textContent = `Model ready (${data.model_directory}/)`;
      } else {
        modelReady = false;
        serverStatus.classList.add("error");
        serverStatus.classList.remove("ready");
        serverStatusText.textContent = "Model unavailable";
        predictionErrorText.textContent =
          data.error || "The saved Keras model could not be loaded by the server.";
        setResultView("error");
      }
    } catch {
      modelReady = false;
      serverStatus.classList.add("error");
      serverStatus.classList.remove("ready");
      serverStatusText.textContent = "Server unreachable";
    } finally {
      classifyBtn.disabled = isPredicting || !selectedFile || !modelReady;
    }
  }

  // Event listeners
  dropZone.addEventListener("click", () => {
    if (!isPredicting) fileInput.click();
  });

  dropZone.addEventListener("keydown", (event) => {
    if ((event.key === "Enter" || event.key === " ") && !isPredicting) {
      event.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) handleSelectedFile(file);
  });

  dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    if (!isPredicting) dropZone.classList.add("drag-over");
  });

  dropZone.addEventListener("dragleave", (event) => {
    if (!dropZone.contains(event.relatedTarget)) {
      dropZone.classList.remove("drag-over");
    }
  });

  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
    if (isPredicting) return;
    const files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length > 0) {
      handleSelectedFile(files[0]);
    }
  });

  window.addEventListener("paste", (event) => {
    if (isPredicting) return;
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          handleSelectedFile(file);
          break;
        }
      }
    }
  });

  classifyBtn.addEventListener("click", classifySelectedImage);
  resetBtn.addEventListener("click", () => {
    resetAll();
    dropZone.focus();
  });
  tryAnotherBtn.addEventListener("click", () => {
    resetAll();
    fileInput.click();
  });
  errorRetryBtn.addEventListener("click", () => {
    resetAll();
    dropZone.focus();
  });

  checkHealth();
})();
