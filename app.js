let model = null;
let isDrawing = false;
let hasDrawn = false;

const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.getElementById("preview-canvas");
const previewCtx = previewCanvas.getContext("2d", { willReadFrequently: true });

const statusBadge = document.getElementById("model-status");
const btnPredict = document.getElementById("btn-predict");
const btnClear = document.getElementById("btn-clear");
const brushSizeInput = document.getElementById("brush-size");
const fileUpload = document.getElementById("file-upload");
const predictedDigitEl = document.getElementById("predicted-digit");
const predictedConfEl = document.getElementById("predicted-confidence");
const probBarsContainer = document.getElementById("prob-bars");

// Initialize Probability Bars (0-9)
function initProbabilityBars() {
  probBarsContainer.innerHTML = "";
  for (let i = 0; i < 10; i++) {
    const row = document.createElement("div");
    row.className = "flex items-center gap-3 text-xs";
    row.innerHTML = `
      <span class="w-4 font-bold text-slate-300 text-right">${i}</span>
      <div class="flex-1 h-2.5 bg-slate-800 rounded-full overflow-hidden">
        <div id="bar-${i}" class="h-full bg-blue-500 rounded-full transition-all duration-300" style="width: 0%"></div>
      </div>
      <span id="pct-${i}" class="w-12 text-right font-mono text-slate-400">0.0%</span>
    `;
    probBarsContainer.appendChild(row);
  }
}

// Clear Canvas
function clearCanvas() {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  previewCtx.fillStyle = "#000000";
  previewCtx.fillRect(0, 0, 28, 28);
  hasDrawn = false;
  predictedDigitEl.textContent = "—";
  predictedConfEl.textContent = "Draw or upload to test";
  for (let i = 0; i < 10; i++) {
    document.getElementById(`bar-${i}`).style.width = "0%";
    document.getElementById(`bar-${i}`).className = "h-full bg-blue-500 rounded-full transition-all duration-300";
    document.getElementById(`pct-${i}`).textContent = "0.0%";
  }
}

// Load TensorFlow.js Graph Model
async function loadModel() {
  try {
    model = await tf.loadGraphModel("./tfjs_model/model.json");
    // Warm up the model with a blank tensor
    tf.tidy(() => model.predict(tf.zeros([1, 28, 28, 1])));

    statusBadge.className = "inline-flex items-center gap-2 text-xs font-medium px-3 py-1.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20";
    statusBadge.innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-400"></span> CNN Model Ready`;
    btnPredict.disabled = false;
  } catch (err) {
    console.error("Model load error:", err);
    statusBadge.className = "inline-flex items-center gap-2 text-xs font-medium px-3 py-1.5 rounded-full bg-rose-500/10 text-rose-400 border border-rose-500/20";
    statusBadge.innerHTML = `<span class="w-2 h-2 rounded-full bg-rose-400"></span> Failed to Load Model`;
  }
}

// Pointer Events (Unified Mouse + Touch + Stylus)
function getPointerPos(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (canvas.width / rect.width),
    y: (e.clientY - rect.top) * (canvas.height / rect.height)
  };
}

canvas.addEventListener("pointerdown", (e) => {
  isDrawing = true;
  hasDrawn = true;
  canvas.setPointerCapture(e.pointerId);
  const pos = getPointerPos(e);
  ctx.beginPath();
  ctx.moveTo(pos.x, pos.y);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#FFFFFF";
  ctx.lineWidth = parseInt(brushSizeInput.value, 10);
  ctx.lineTo(pos.x + 0.1, pos.y + 0.1);
  ctx.stroke();
});

canvas.addEventListener("pointermove", (e) => {
  if (!isDrawing) return;
  const pos = getPointerPos(e);
  ctx.lineTo(pos.x, pos.y);
  ctx.stroke();
});

canvas.addEventListener("pointerup", () => { isDrawing = false; });
canvas.addEventListener("pointerleave", () => { isDrawing = false; });

// Smart MNIST Preprocessing: Crop Bounding Box -> Scale to 20x20 -> Center in 28x28
function preprocessCanvasToTensor() {
  const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const { data, width, height } = imgData;

  let minX = width, minY = height, maxX = 0, maxY = 0;
  let foundInk = false;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const val = data[(y * width + x) * 4];
      if (val > 25) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        foundInk = true;
      }
    }
  }

  if (!foundInk) return null;

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;

  // Scale digit to fit inside a 20x20 box while preserving aspect ratio
  const scale = 20 / Math.max(boxW, boxH);
  const scaledW = Math.max(1, Math.round(boxW * scale));
  const scaledH = Math.max(1, Math.round(boxH * scale));
  const offsetX = Math.floor((28 - scaledW) / 2);
  const offsetY = Math.floor((28 - scaledH) / 2);

  // Draw centered 28x28 image onto the preview canvas
  previewCtx.fillStyle = "#000000";
  previewCtx.fillRect(0, 0, 28, 28);
  previewCtx.imageSmoothingEnabled = true;
  previewCtx.imageSmoothingQuality = "high";
  previewCtx.drawImage(canvas, minX, minY, boxW, boxH, offsetX, offsetY, scaledW, scaledH);

  // Convert 28x28 canvas pixels into a [1, 28, 28, 1] Float32 tensor
  const smallData = previewCtx.getImageData(0, 0, 28, 28).data;
  const normalized = new Float32Array(28 * 28);
  for (let i = 0; i < 28 * 28; i++) {
    normalized[i] = smallData[i * 4] / 255.0;
  }

  return tf.tensor4d(normalized, [1, 28, 28, 1]);
}

// Run Prediction
async function predictDigit() {
  if (!model) return;
  const inputTensor = preprocessCanvasToTensor();
  if (!inputTensor) {
    predictedDigitEl.textContent = "—";
    predictedConfEl.textContent = "Canvas is empty";
    return;
  }

  const rawOutput = model.predict(inputTensor);
  const outputTensor = Array.isArray(rawOutput) ? rawOutput[0] : rawOutput;
  const probs = await outputTensor.data();

  inputTensor.dispose();
  outputTensor.dispose();

  let topDigit = 0;
  let topProb = -1;
  for (let i = 0; i < 10; i++) {
    if (probs[i] > topProb) {
      topProb = probs[i];
      topDigit = i;
    }
  }

  predictedDigitEl.textContent = topDigit;
  predictedConfEl.textContent = `${(topProb * 100).toFixed(1)}% confidence`;

  for (let i = 0; i < 10; i++) {
    const pct = (probs[i] * 100).toFixed(1);
    const bar = document.getElementById(`bar-${i}`);
    bar.style.width = `${pct}%`;
    bar.className = i === topDigit
      ? "h-full bg-emerald-400 rounded-full transition-all duration-300"
      : "h-full bg-blue-500/50 rounded-full transition-all duration-300";
    document.getElementById(`pct-${i}`).textContent = `${pct}%`;
  }
}

// Handle Paper-Photo / Image Upload (Local Adaptive Thresholding)
fileUpload.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = (event) => {
    const img = new Image();
    img.onload = () => {
      const width = canvas.width;
      const height = canvas.height;

      // 1. Fit uploaded image into canvas
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, width, height);

      const scale = Math.min(width / img.width, height / img.height);
      const w = img.width * scale;
      const h = img.height * scale;
      const dx = (width - w) / 2;
      const dy = (height - h) / 2;
      ctx.drawImage(img, dx, dy, w, h);

      // 2. Convert to grayscale and measure average brightness
      const imgData = ctx.getImageData(0, 0, width, height);
      const d = imgData.data;
      const grays = new Float32Array(width * height);
      let sum = 0;

      for (let i = 0; i < grays.length; i++) {
        const g = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
        grays[i] = g;
        sum += g;
      }

      const avgBrightness = sum / grays.length;
      const output = new Uint8Array(width * height);

      if (avgBrightness > 120) {
        // LIGHT PAPER PHOTO: Use integral image for fast local adaptive thresholding
        const stride = width + 1;
        const integral = new Float64Array(stride * (height + 1));

        for (let y = 0; y < height; y++) {
          let rowSum = 0;
          for (let x = 0; x < width; x++) {
            rowSum += grays[y * width + x];
            integral[(y + 1) * stride + (x + 1)] = integral[y * stride + (x + 1)] + rowSum;
          }
        }

        const halfWin = 15; // 31x31 local window ignores shadows/lighting gradients
        const margin = 8;   // Ignore outer border edges
        const offsetC = 18; // Minimum darkness below local paper brightness

        const rawInk = new Uint8Array(width * height);
        for (let y = margin; y < height - margin; y++) {
          const y1 = Math.max(0, y - halfWin);
          const y2 = Math.min(height - 1, y + halfWin);
          for (let x = margin; x < width - margin; x++) {
            const x1 = Math.max(0, x - halfWin);
            const x2 = Math.min(width - 1, x + halfWin);

            const area = (x2 - x1 + 1) * (y2 - y1 + 1);
            const localSum =
              integral[(y2 + 1) * stride + (x2 + 1)] -
              integral[y1 * stride + (x2 + 1)] -
              integral[(y2 + 1) * stride + x1] +
              integral[y1 * stride + x1];

            const localMean = localSum / area;
            const diff = localMean - grays[y * width + x];

            if (diff > offsetC) {
              // Soft contrast ramp keeps smooth edges like MNIST
              rawInk[y * width + x] = Math.min(255, Math.round((diff - offsetC) * 6));
            }
          }
        }

        // Gentle 1px cross dilation (strengthens thin pen lines without closing loops)
        for (let y = 1; y < height - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const idx = y * width + x;
            const maxNeighbor = Math.max(
              rawInk[idx],
              rawInk[idx - 1],
              rawInk[idx + 1],
              rawInk[idx - width],
              rawInk[idx + width]
            );
            output[idx] = maxNeighbor;
          }
        }
      } else {
        // DARK BACKGROUND IMAGE (e.g., MNIST sample or black canvas screenshot)
        for (let i = 0; i < grays.length; i++) {
          const val = grays[i];
          output[i] = val < 45 ? 0 : Math.min(255, Math.round((val - 45) * 1.4));
        }
      }

      // 3. Write cleaned digit back to canvas and predict
      for (let i = 0; i < output.length; i++) {
        const v = output[i];
        d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = v;
        d[i * 4 + 3] = 255;
      }

      ctx.putImageData(imgData, 0, 0);
      hasDrawn = true;
      predictDigit();
    };
    img.src = event.target.result;
  };
  reader.readAsDataURL(file);
  fileUpload.value = "";
});

// Tab Switching
const tabPredict = document.getElementById("tab-predict");
const tabMetrics = document.getElementById("tab-metrics");
const sectionPredict = document.getElementById("section-predict");
const sectionMetrics = document.getElementById("section-metrics");

tabPredict.addEventListener("click", () => {
  sectionPredict.classList.remove("hidden");
  sectionMetrics.classList.add("hidden");
  tabPredict.className = "px-4 py-2 text-sm font-medium rounded-md bg-blue-600 text-white transition";
  tabMetrics.className = "px-4 py-2 text-sm font-medium rounded-md text-slate-400 hover:text-white transition";
});

tabMetrics.addEventListener("click", () => {
  sectionMetrics.classList.remove("hidden");
  sectionPredict.classList.add("hidden");
  tabMetrics.className = "px-4 py-2 text-sm font-medium rounded-md bg-blue-600 text-white transition";
  tabPredict.className = "px-4 py-2 text-sm font-medium rounded-md text-slate-400 hover:text-white transition";
});

// Button Listeners
btnPredict.addEventListener("click", predictDigit);
btnClear.addEventListener("click", clearCanvas);

// Boot App
initProbabilityBars();
clearCanvas();
loadModel();