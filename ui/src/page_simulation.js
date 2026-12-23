(function (U) {
  "use strict";
  const { DATA, reducedMotion, METHODS, MMAP, SIX_VERSIONS, BD_COLORS, fmtMs, fmtSp, cellOf, pages, setPage, showTip, hideTip } = U;
  /* ==================== PAGE 3: CANVAS SIMULATION ==================== */
  const simState = { version: "cuda", k: 4, count: 4096, step: 0, autoTimer: null, canvasRaf: null };
  const STAGES = ["Input", "NTT", "Base Multiply", "Inverse NTT", "Add Error", "Output"];

  function simSteps(v, k, n) {
    const th = cellOf(k, n, "openmp").threads;
    const ranks = (v === "mpi_2" || v === "mpi_cuda_2") ? 2 : 1;
    const per = Math.ceil(n / ranks);
    if (v === "serial") return [
      `All ${n} keys wait in host memory for one CPU core.`,
      `The core transforms A and s polynomials into NTT form one key at a time.`,
      `The core multiplies the 128 quadratic pairs modulo 3329.`,
      `The core applies inverse NTT to return products to coefficient form.`,
      `The core adds error[row] to the accumulated column products.`,
      `All ${n} result keys are written sequentially to host output.`
    ];
    if (v === "openmp") return [
      `All ${n} keys are split statically across ${th} OpenMP CPU threads.`,
      `Each of the ${th} threads runs forward NTT on its own key slice.`,
      `Each thread multiplies its local NTT pairs independently.`,
      `Each thread runs inverse NTT on its local products.`,
      `Each thread adds error[row] into its own output slice.`,
      `All ${th} threads join at the OpenMP barrier with ${n} results.`
    ];
    if (v === "cuda") return [
      `CPU packs ${n * (2 * k * k + k)} polynomials and copies them once to the GPU (H2D).`,
      `GPU runs batched forward NTT kernels across all ${n * k * k} matrix and secret pairs.`,
      `GPU multiplies all ${n * k * k} NTT pairs simultaneously in one batched kernel.`,
      `GPU runs batched inverse NTT on all ${n * k * k} product polynomials.`,
      `GPU runs ${k} batched poly-add kernels to sum error[row] and all columns.`,
      `One D2H transfer copies the ${n * k} result polynomials back to the CPU host.`
    ];
    if (v === "mpi_1" || v === "mpi_2") return [
      `Rank 0 generates ${n} keys and scatters ~${per} keys per rank via MPI_Scatterv.`,
      `Each MPI rank runs forward NTT locally on its CPU core.`,
      `Each rank multiplies its local NTT pairs independently.`,
      `Each rank runs inverse NTT on its local products.`,
      `Each rank adds error[row] into its local result buffer.`,
      `MPI_Gatherv collects all ${n} results from ${ranks} rank${ranks > 1 ? "s" : ""} back to Rank 0.`
    ];
    if (v === "mpi_cuda_1" || v === "mpi_cuda_2") return [
      `Rank 0 scatters ~${per} keys per rank; each rank uploads its slice to its GPU.`,
      `Each rank's GPU executes batched forward NTT on its local keys.`,
      `Each GPU runs batched base multiplication across its local NTT pairs.`,
      `Each GPU runs batched inverse NTT on its local products.`,
      `Each GPU accumulates error[row] and column products in device memory.`,
      `Each rank downloads its GPU results and MPI_Gatherv gathers all ${n} keys to Rank 0.`
    ];
    return [
      `Host computes twiddles and transfers ${n} keys to GPU via #pragma acc update device.`,
      `OpenACC Loop 1 launches ${n * 16} tasks on GPU, starting with inline forward NTT.`,
      `Inside Loop 1, each GPU thread computes the 128-pair base multiply.`,
      `Loop 1 finishes with inline inverse NTT and writes to partials.`,
      `OpenACC Loop 2 sums error[row] and ${k} partials per coefficient into dr.`,
      `#pragma acc update self copies all ${n} result keys back to the host.`
    ];
  }

  function buildSimulation() {
    pages.simulation.innerHTML = `
      <div class="band">
        <div class="wrap">
          <div class="sec-head" style="margin-bottom:18px">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ Execution Walkthrough ]</div>
              <h2 class="big-statement" style="margin:0">Pipeline &amp; <span class="steel">Device</span> Flow</h2>
              <p class="sub">Illustration of execution, not running live — follows the C and CUDA source code.</p>
            </div>
            <div class="sim-controls">
              <div class="sim-grp">
                <label>Version <select id="sim-ver"></select></label>
                <label>k <select id="sim-k"><option value="2">k=2</option><option value="3">k=3</option><option value="4" selected>k=4</option></select></label>
                <label>Keys <select id="sim-cnt"><option value="1">1</option><option value="16">16</option><option value="64">64</option><option value="256">256</option><option value="1024">1024</option><option value="4096" selected>4096</option></select></label>
              </div>
            </div>
          </div>

          <div class="sim-controls" style="margin-bottom:20px;padding-top:14px;border-top:1px solid var(--line)">
            <div class="sim-grp">
              <button class="rect-btn" style="padding:7px 14px" id="sim-prev" type="button">&larr; Back</button>
              <button class="rect-btn solid" style="padding:7px 16px" id="sim-play" type="button">Pause</button>
              <button class="rect-btn" style="padding:7px 14px" id="sim-next" type="button">Step &rarr;</button>
              <button class="rect-btn" style="padding:7px 14px" id="sim-reset" type="button">Reset</button>
            </div>
            <div class="sim-grp">
              <label>Speed <input id="sim-spd" type="range" min="0.4" max="2.4" step="0.2" value="1"> <span class="mono" id="sim-spd-v">1.0×</span></label>
              <label><input id="sim-auto" type="checkbox" checked> Autoplay</label>
            </div>
          </div>

          <div class="sim-grid">
            <div class="sim-stage">
              <div class="sim-sentence-row">
                <span class="step-pill" id="sim-step-num">Step 1 of 6</span>
                <p class="sim-sentence" id="sim-sent"></p>
              </div>
              <div class="sim-canvas-wrap">
                <canvas id="sim-canvas" width="860" height="340"></canvas>
              </div>
              <div style="display:flex;justify-content:space-between;margin-top:12px">
                <span class="sub" style="margin:0">Source</span>
                <code class="sub" style="margin:0" id="sim-src"></code>
              </div>
            </div>

            <aside class="sim-side">
              <div class="bracket-tag" style="margin-bottom:6px">[ Recorded Kaggle Times ]</div>
              <div id="sim-rec"></div>
              <p class="sub" style="margin-top:14px;font-size:0.78rem">Per-stage times (NTT, base multiply, inverse NTT) are not recorded in the CSVs and are not invented.</p>
            </aside>
          </div>
        </div>
      </div>
    `;

    const sel = document.getElementById("sim-ver");
    METHODS.forEach(m => {
      const o = document.createElement("option");
      o.value = m.key;
      o.textContent = m.label;
      if (m.key === simState.version) o.selected = true;
      sel.appendChild(o);
    });
    sel.addEventListener("change", () => { simState.version = sel.value; simState.step = 0; renderSimMeta(); });
    document.getElementById("sim-k").addEventListener("change", e => { simState.k = Number(e.target.value); simState.step = 0; renderSimMeta(); });
    document.getElementById("sim-cnt").addEventListener("change", e => { simState.count = Number(e.target.value); simState.step = 0; renderSimMeta(); });
    document.getElementById("sim-prev").addEventListener("click", () => { stopSimAuto(); simState.step = (simState.step + 5) % 6; renderSimMeta(); });
    document.getElementById("sim-next").addEventListener("click", () => { stopSimAuto(); simState.step = (simState.step + 1) % 6; renderSimMeta(); });
    document.getElementById("sim-reset").addEventListener("click", () => { stopSimAuto(); simState.step = 0; renderSimMeta(); });
    document.getElementById("sim-play").addEventListener("click", () => { if (simState.autoTimer) stopSimAuto(); else startSimAuto(); });

    const spd = document.getElementById("sim-spd"), spdv = document.getElementById("sim-spd-v");
    spd.addEventListener("input", () => {
      spdv.textContent = Number(spd.value).toFixed(1) + "×";
      if (simState.autoTimer) startSimAuto();
    });
    document.getElementById("sim-auto").addEventListener("change", e => {
      if (e.target.checked && U.curPage === "simulation" && !reducedMotion) startSimAuto();
      else if (!e.target.checked) stopSimAuto();
    });
    renderSimMeta();
  }

  function renderSimMeta() {
    const v = simState.version, k = simState.k, n = simState.count, s = simState.step;
    const color = MMAP[v].color;
    document.getElementById("sim-step-num").textContent = `Step ${s + 1} of 6`;
    document.getElementById("sim-step-num").style.background = color;
    document.getElementById("sim-sent").textContent = simSteps(v, k, n)[s];

    const srcMap = {
      serial: "src/math/qs_matvec.c",
      openmp: "src/math/qs_matvec.c",
      cuda: "cuda/runtime/matvec.cu",
      mpi_1: "src/math/qs_matvec_mpi.c",
      mpi_2: "src/math/qs_matvec_mpi.c",
      mpi_cuda_1: "src/math/qs_matvec_mpi_cuda.c",
      mpi_cuda_2: "src/math/qs_matvec_mpi_cuda.c",
      openacc: "src/math/qs_matvec_openacc.c"
    };
    document.getElementById("sim-src").textContent = srcMap[v];

    const cell = cellOf(k, n, v), ser = cellOf(k, n, "serial");
    let rec = `
      <div class="rec-row main"><span>Median</span><span>${fmtMs(cell.median_ms)} ms</span></div>
      <div class="rec-row"><span>P95</span><span>${fmtMs(cell.p95_ms)} ms</span></div>
      <div class="rec-row"><span>Speedup vs Serial</span><span>${v === "serial" ? "1.00×" : fmtSp(ser.median_ms, cell.median_ms)}</span></div>
    `;
    if (v === "openmp") rec += `<div class="rec-row"><span>Selected Threads</span><span>${cell.threads}</span></div>`;
    if (cell.breakdown) Object.keys(cell.breakdown).forEach(key => {
      rec += `<div class="rec-row"><code>${key}</code><span>${fmtMs(cell.breakdown[key].median_ms)} ms</span></div>`;
    });
    document.getElementById("sim-rec").innerHTML = rec;
    drawCanvas(performance.now());
  }

  function drawCanvas(now) {
    const canvas = document.getElementById("sim-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const W = 860, H = 340;
    if (canvas.width !== W * dpr) {
      canvas.width = W * dpr;
      canvas.height = H * dpr;
    }
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);

    const v = simState.version, k = simState.k, n = simState.count, s = simState.step;
    const color = MMAP[v].color;
    const phase = reducedMotion ? 0.5 : ((now / 1200) % 1);

    ctx.strokeStyle = "#d4dce6";
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(80, 56); ctx.lineTo(780, 56); ctx.stroke();

    const progX = 80 + (s / 5) * 700;
    ctx.strokeStyle = color;
    ctx.beginPath(); ctx.moveTo(80, 56); ctx.lineTo(progX, 56); ctx.stroke();

    STAGES.forEach((name, i) => {
      const cx = 80 + (i / 5) * 700;
      const act = i === s, done = i < s;
      ctx.fillStyle = act ? color : "#ffffff";
      ctx.strokeStyle = (act || done) ? color : "#94a3b8";
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(cx, 56, act ? 11 : 7.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = act ? "#141c2b" : "#52627a";
      ctx.font = `${act ? "700" : "600"} 12px "Avenir Next", Avenir, sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText(name, cx, 30);
    });

    const box = (x, y, w, h, title, sub, active) => {
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = active ? color : "#94a3b8";
      ctx.lineWidth = active ? 2.2 : 1.1;
      ctx.beginPath();
      ctx.rect(x, y, w, h);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#141c2b";
      ctx.font = `700 13px "Avenir Next", Avenir, sans-serif`;
      ctx.textAlign = "left";
      ctx.fillText(title, x + 14, y + 24);
      ctx.fillStyle = "#52627a";
      ctx.font = `500 11px "Avenir Next", Avenir, sans-serif`;
      ctx.fillText(sub, x + 14, y + 42);
    };

    const drawPackets = (x1, y1, x2, y2, count) => {
      ctx.fillStyle = color;
      for (let i = 0; i < count; i++) {
        const t = (phase + i / count) % 1;
        const px = x1 + (x2 - x1) * t;
        const py = y1 + (y2 - y1) * t;
        ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2); ctx.fill();
      }
    };

    const th = cellOf(k, n, "openmp").threads;
    if (v === "serial") {
      const comp = s >= 1 && s <= 4;
      box(40, 130, 190, 150, "Host Input", `${n} keys`, s === 0);
      box(325, 130, 210, 150, "1 CPU Core", "qs_matvec_ntt()", comp);
      box(630, 130, 190, 150, "Host Output", `${n} results`, s === 5);
      ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(230, 205); ctx.lineTo(325, 205); ctx.moveTo(535, 205); ctx.lineTo(630, 205); ctx.stroke();
      if (s === 0) drawPackets(230, 205, 325, 205, 3);
      else if (comp) drawPackets(345, 230, 515, 230, 4);
      else drawPackets(535, 205, 630, 205, 3);
    } else if (v === "openmp") {
      const comp = s >= 1 && s <= 4;
      box(40, 120, 160, 175, "Shared Host", `${n} keys`, s === 0);
      const laneH = Math.min(36, Math.floor(165 / th));
      for (let t = 0; t < th; t++) {
        const y = 120 + t * (laneH + 6);
        box(280, y, 300, laneH, `Thread ${t}`, "", comp);
        if (s === 0) drawPackets(200, 207, 280, y + laneH / 2, 2);
        else if (comp) drawPackets(370, y + laneH / 2, 560, y + laneH / 2, 3);
        else drawPackets(580, y + laneH / 2, 660, 207, 2);
      }
      box(660, 120, 160, 175, "Barrier Join", `${n} results`, s === 5);
    } else if (v === "cuda" || v === "openacc") {
      const isAcc = v === "openacc";
      const host = s === 0 || s === 5, gpu = s >= 1 && s <= 4;
      box(40, 130, 210, 155, "CPU Host", isAcc ? "acc update" : "Pack / Memcpy", host);
      box(430, 130, 390, 155, isAcc ? "OpenACC GPU" : "CUDA GPU", isAcc ? "Loop 1 + Loop 2" : "Batched Kernels", gpu);
      ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(250, 185); ctx.lineTo(430, 185); ctx.moveTo(430, 230); ctx.lineTo(250, 230); ctx.stroke();
      if (s === 0) drawPackets(250, 185, 430, 185, 4);
      else if (gpu) drawPackets(450, 230, 790, 230, 6);
      else drawPackets(430, 230, 250, 230, 4);
    } else {
      const isCuda = v === "mpi_cuda_1" || v === "mpi_cuda_2";
      const ranks = (v === "mpi_2" || v === "mpi_cuda_2") ? 2 : 1;
      const comm = s === 0 || s === 5, comp = s >= 1 && s <= 4;
      box(40, 130, 160, 150, "Rank 0", s === 0 ? "MPI_Scatterv" : s === 5 ? "MPI_Gatherv" : "Root", comm);
      for (let r = 0; r < ranks; r++) {
        const y = ranks === 1 ? 150 : 120 + r * 95;
        const h = ranks === 1 ? 110 : 80;
        box(300, y, 230, h, `MPI Rank ${r}`, isCuda ? `GPU ${r}` : "CPU slice", comp);
        if (s === 0) drawPackets(200, 205, 300, y + h / 2, 3);
        if (s === 5) drawPackets(300, y + h / 2, 200, 205, 3);
        if (isCuda) {
          box(600, y, 220, h, `GPU ${r}`, "Batched CUDA", comp);
          if (comp) drawPackets(620, y + h - 16, 800, y + h - 16, 4);
        } else if (comp) {
          drawPackets(320, y + h - 16, 510, y + h - 16, 4);
        }
      }
    }

    ctx.restore();
  }

  function startCanvasLoop() {
    stopCanvasLoop();
    if (reducedMotion) { drawCanvas(0); return; }
    function tick(now) {
      drawCanvas(now);
      simState.canvasRaf = requestAnimationFrame(tick);
    }
    simState.canvasRaf = requestAnimationFrame(tick);
  }

  function stopCanvasLoop() {
    if (simState.canvasRaf) { cancelAnimationFrame(simState.canvasRaf); simState.canvasRaf = null; }
  }

  function stopSimAuto() {
    if (simState.autoTimer) { clearInterval(simState.autoTimer); simState.autoTimer = null; }
    const b = document.getElementById("sim-play");
    if (b) b.textContent = "Play";
  }

  function startSimAuto() {
    stopSimAuto();
    const spd = Number(document.getElementById("sim-spd").value) || 1;
    document.getElementById("sim-play").textContent = "Pause";
    simState.autoTimer = setInterval(() => {
      if (simState.step + 1 >= 6) {
        if (document.getElementById("sim-auto").checked) simState.step = 0;
        else { stopSimAuto(); return; }
      } else simState.step += 1;
      renderSimMeta();
    }, Math.round(1300 / spd));
  }

  U.startCanvasLoop = startCanvasLoop; U.stopCanvasLoop = stopCanvasLoop; U.startSimAuto = startSimAuto; U.stopSimAuto = stopSimAuto;
  U.buildSimulation = buildSimulation;
})(window.QS_UI);
