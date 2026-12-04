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

// Keep only the main digit blob(s), discarding stray ruled lines and dust
function filterMainDigitComponents(mask, width, height) {
  const labels = new Int32Array(width * height);
  const queue = new Int32Array(width * height);
  const components = [];
  let currentLabel = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const startIdx = y * width + x;
      if (mask[startIdx] === 0 || labels[startIdx] !== 0) continue;

      currentLabel++;
      let head = 0, tail = 0;
      queue[tail++] = startIdx;
      labels[startIdx] = currentLabel;

      let count = 0;
      let minX = x, maxX = x, minY = y, maxY = y;

      while (head < tail) {
        const idx = queue[head++];
        const cx = idx % width;
        const cy = (idx - cx) / width;
        count++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        // 8-connected neighborhood
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx;
            if (nx < 0 || nx >= width) continue;
            const nIdx = ny * width + nx;
            if (mask[nIdx] > 0 && labels[nIdx] === 0) {
              labels[nIdx] = currentLabel;
              queue[tail++] = nIdx;
            }
          }
        }
      }

      const compW = maxX - minX + 1;
      const compH = maxY - minY + 1;
      const aspect = compW / compH;

      // Ignore tiny specks and leftover ultra-thin horizontal/vertical notebook lines
      const isRuledLine = (aspect > 6.5 && compH <= 10) || (compH / compW > 12 && compW <= 4);
      if (count >= 18 && !isRuledLine) {
        components.push({
          label: currentLabel,
          count,
          minX, maxX, minY, maxY,
          cx: (minX + maxX) / 2,
          cy: (minY + maxY) / 2
        });
      }
    }
  }

  if (components.length === 0) return mask;

  // Pick the most prominent component (favoring size + closeness to center)
  const centerX = width / 2;
  const centerY = height / 2;
  components.sort((a, b) => {
    const distA = Math.hypot(a.cx - centerX, a.cy - centerY);
    const distB = Math.hypot(b.cx - centerX, b.cy - centerY);
    const scoreA = a.count / (1 + distA * 0.015);
    const scoreB = b.count / (1 + distB * 0.015);
    return scoreB - scoreA;
  });

  const main = components[0];
  const keepLabels = new Set([main.label]);

  // Also keep nearby strokes (e.g., top bar of a '5' or detached stroke of a '4')
  for (let i = 1; i < components.length; i++) {
    const c = components[i];
    const pad = 22;
    const overlapsExpandedBox =
      c.maxX >= main.minX - pad &&
      c.minX <= main.maxX + pad &&
      c.maxY >= main.minY - pad &&
      c.minY <= main.maxY + pad;

    if (overlapsExpandedBox && c.count >= main.count * 0.08) {
      keepLabels.add(c.label);
    }
  }

  const cleaned = new Uint8Array(width * height);
  for (let i = 0; i < mask.length; i++) {
    if (keepLabels.has(labels[i])) {
      cleaned[i] = mask[i];
    }
  }
  return cleaned;
}

// Handle Paper-Photo / Image Upload (Multi-Ink + Lined & Plain Paper Support)
fileUpload.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = (event) => {
    const img = new Image();
    img.onload = () => {
      const width = canvas.width;
      const height = canvas.height;

      // 1. Fit uploaded image into canvas and track exact drawn bounds
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, width, height);

      const scale = Math.min(width / img.width, height / img.height);
      const w = Math.round(img.width * scale);
      const h = Math.round(img.height * scale);
      const dx = Math.floor((width - w) / 2);
      const dy = Math.floor((height - h) / 2);
      ctx.drawImage(img, dx, dy, w, h);

      const imgData = ctx.getImageData(0, 0, width, height);
      const d = imgData.data;

      // 2. Measure average brightness strictly inside the drawn photo area
      let lumaSum = 0;
      let pixelCount = 0;
      for (let y = dy; y < dy + h; y++) {
        for (let x = dx; x < dx + w; x++) {
          const i = (y * width + x) * 4;
          lumaSum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
          pixelCount++;
        }
      }
      const avgBrightness = lumaSum / Math.max(1, pixelCount);
      const output = new Uint8Array(width * height);

      if (avgBrightness > 105) {
        // PAPER PHOTO MODE (Plain or Lined Paper, Any Ink Color)
        const stride = width + 1;
        const intR = new Float64Array(stride * (height + 1));
        const intG = new Float64Array(stride * (height + 1));
        const intB = new Float64Array(stride * (height + 1));

        for (let y = 0; y < height; y++) {
          let rowR = 0, rowG = 0, rowB = 0;
          for (let x = 0; x < width; x++) {
            const i = (y * width + x) * 4;
            rowR += d[i];
            rowG += d[i + 1];
            rowB += d[i + 2];
            const idx = (y + 1) * stride + (x + 1);
            const prevIdx = y * stride + (x + 1);
            intR[idx] = intR[prevIdx] + rowR;
            intG[idx] = intG[prevIdx] + rowG;
            intB[idx] = intB[prevIdx] + rowB;
          }
        }

        const halfWin = 16; // 33x33 local paper color window
        const margin = 6;
        const xStart = Math.max(0, dx + margin);
        const xEnd = Math.min(width, dx + w - margin);
        const yStart = Math.max(0, dy + margin);
        const yEnd = Math.min(height, dy + h - margin);

        const rawInk = new Uint8Array(width * height);

        for (let y = yStart; y < yEnd; y++) {
          const y1 = Math.max(dy, y - halfWin);
          const y2 = Math.min(dy + h - 1, y + halfWin);
          for (let x = xStart; x < xEnd; x++) {
            const x1 = Math.max(dx, x - halfWin);
            const x2 = Math.min(dx + w - 1, x + halfWin);
            const area = (x2 - x1 + 1) * (y2 - y1 + 1);

            const br = (y2 + 1) * stride + (x2 + 1);
            const tr = y1 * stride + (x2 + 1);
            const bl = (y2 + 1) * stride + x1;
            const tl = y1 * stride + x1;

            const meanR = (intR[br] - intR[tr] - intR[bl] + intR[tl]) / area;
            const meanG = (intG[br] - intG[tr] - intG[bl] + intG[tl]) / area;
            const meanB = (intB[br] - intB[tr] - intB[bl] + intB[tl]) / area;

            const i = (y * width + x) * 4;
            const r = d[i], g = d[i + 1], b = d[i + 2];

            // Color distance picks up blue, red, green, black, and pencil inks
            const colorDist = Math.hypot(r - meanR, g - meanG, b - meanB);
            const meanLuma = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB;
            const pixLuma = 0.299 * r + 0.587 * g + 0.114 * b;
            const lumaDiff = meanLuma - pixLuma;

            // Only keep pixels darker than the local paper (ignores white glare)
            if (lumaDiff > 10 && colorDist > 26) {
              rawInk[y * width + x] = Math.min(255, Math.round((colorDist - 22) * 4.5));
            }
          }
        }

        // 3. Suppress thin horizontal notebook lines while preserving digit strokes
        const noLines = new Uint8Array(rawInk);
        const activeW = Math.max(1, xEnd - xStart);
        for (let y = yStart + 3; y < yEnd - 3; y++) {
          let rowInkCount = 0;
          for (let x = xStart; x < xEnd; x++) {
            if (rawInk[y * width + x] > 0) rowInkCount++;
          }

          // If a row looks like a ruled line (spans >38% of paper width)
          if (rowInkCount / activeW > 0.38) {
            for (let x = xStart; x < xEnd; x++) {
              const idx = y * width + x;
              if (rawInk[idx] > 0) {
                // Keep pixel if ink continues vertically above or below (part of a digit)
                const above = rawInk[(y - 3) * width + x] > 0;
                const below = rawInk[(y + 3) * width + x] > 0;
                if (!above && !below) {
                  noLines[idx] = 0;
                }
              }
            }
          }
        }

        // 4. Filter connected components to isolate the main digit
        const isolated = filterMainDigitComponents(noLines, width, height);

        // 5. Gentle 1px cross dilation to match MNIST stroke weight
        for (let y = 1; y < height - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const idx = y * width + x;
            output[idx] = Math.max(
              isolated[idx],
              isolated[idx - 1],
              isolated[idx + 1],
              isolated[idx - width],
              isolated[idx + width]
            );
          }
        }
      } else {
        // DARK BACKGROUND IMAGE (e.g., MNIST sample or black canvas screenshot)
        for (let y = dy; y < dy + h; y++) {
          for (let x = dx; x < dx + w; x++) {
            const idx = y * width + x;
            const i = idx * 4;
            const g = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
            output[idx] = g < 45 ? 0 : Math.min(255, Math.round((g - 45) * 1.4));
          }
        }
      }

      // 6. Write cleaned digit back to canvas and predict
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