(function (U) {
  "use strict";
  const { pages } = U;
  /* ==================== PAGE 6: QUANTUM-SAFE SERVER ==================== */
  let serverRaf = null;
  let serverActive = false;

  function startServerLoop() {
    serverActive = true;
  }
  function stopServerLoop() {
    serverActive = false;
    if (serverRaf !== null) {
      cancelAnimationFrame(serverRaf);
      serverRaf = null;
    }
  }

  function buildServer() {
    const page = pages.server;
    const E = window.QS_MLKEM_EK_DATA;
    if (!page) return;
    if (!E) {
      page.innerHTML = `<div class="band"><div class="wrap"><p class="sub">ML-KEM ek data (mlkem_ek_data.js) not loaded.</p></div></div>`;
      return;
    }

    const TIME_SCALE = 0.05; // 20x slower than real time equally for both servers
    const BATCH_SIZE = 4096;
    const EK_METHODS = [
      { key: "serial_ek", label: "Serial ek", short: "Serial ek", color: "#1c2536" },
      { key: "openmp_ek", label: "OpenMP ek (best)", short: "OpenMP ek", color: "#2563eb" },
      { key: "cuda_ek", label: "CUDA ek (1t)", short: "CUDA ek", color: "#0f766e" },
      { key: "cuda_ek_omp", label: "CUDA+OpenMP ek (best)", short: "CUDA+OMP ek", color: "#0369a1" }
    ];
    const EK_MAP = Object.fromEntries(EK_METHODS.map(m => [m.key, m]));

    const srvState = {
      k: 4,
      arrivalRate: 20000,
      paused: false,
      lastTs: 0,
      sides: [
        { method: "serial_ek", waiting: 0, done: 0, batchBusy: false, batchRemSec: 0, outDots: [] },
        { method: "cuda_ek_omp", waiting: 0, done: 0, batchBusy: false, batchRemSec: 0, outDots: [] }
      ]
    };

    const bestEntryFor = (k, method) => {
      const map = E.results[String(k)] && E.results[String(k)][String(BATCH_SIZE)];
      if (!map) return null;
      const matches = Object.values(map).filter(e => e.method === method);
      if (!matches.length) return null;
      return matches.reduce((a, b) => (b.end_to_end_ms < a.end_to_end_ms ? b : a));
    };

    const rateFor = (k, method) => {
      const e = bestEntryFor(k, method);
      if (!e || !e.end_to_end_ms || e.end_to_end_ms <= 0) return 0;
      return BATCH_SIZE / (e.end_to_end_ms / 1000);
    };

    const optsHtml = def => EK_METHODS.map(m =>
      `<option value="${m.key}"${m.key === def ? " selected" : ""}>${m.label}</option>`
    ).join("");

    page.innerHTML = `
      <div style="min-height:calc(100vh - 64px);display:flex;flex-direction:column;justify-content:space-between;max-width:1440px;margin:0 auto;padding:20px 36px;gap:16px">
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:16px;background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 22px">
          <div>
            <h1 style="margin:0;font-size:1.55rem;letter-spacing:-0.02em">Quantum-safe server (ML-KEM <code>ek</code>)</h1>
            <div style="font-size:0.9rem;color:var(--ink-muted)">Simulation &middot; Time slowed <b>20&times;</b> (0.05&times; real time) equally for both servers &middot; 4096-key batch rates</div>
          </div>
          <div style="display:flex;flex-wrap:wrap;align-items:center;gap:18px">
            <label style="display:flex;align-items:center;gap:8px;font-weight:600">
              <span>k:</span>
              <select id="srv-k" style="font-size:1rem;padding:6px 10px">
                <option value="2">k = 2</option>
                <option value="3">k = 3</option>
                <option value="4" selected>k = 4</option>
              </select>
            </label>
            <label style="display:flex;align-items:center;gap:10px;font-weight:600">
              <span>Arriving clients / s:</span>
              <input id="srv-arrival" type="range" min="1000" max="80000" step="500" value="20000" style="width:220px">
              <span id="srv-arrival-lbl" class="mono" style="font-size:1.15rem;min-width:120px;text-align:right">20,000 / s</span>
            </label>
            <button id="srv-pause" class="rect-btn" type="button" style="font-size:0.95rem;padding:8px 16px">Pause</button>
            <button id="srv-reset" class="rect-btn" type="button" style="font-size:0.95rem;padding:8px 16px">Reset</button>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;flex:1;align-items:stretch">
          ${[0, 1].map(idx => `
            <div style="background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:18px 20px;display:flex;flex-direction:column;gap:14px">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px">
                <span style="font-size:1.1rem;font-weight:700">Server ${idx === 0 ? "A" : "B"}</span>
                <select id="srv-sel-${idx}" style="font-size:1rem;padding:6px 12px;font-weight:600">
                  ${optsHtml(idx === 0 ? "serial_ek" : "cuda_ek_omp")}
                </select>
              </div>
              <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;text-align:center;background:var(--bg);border-radius:10px;padding:14px 10px">
                <div>
                  <div style="font-size:0.8rem;color:var(--ink-muted);text-transform:uppercase;letter-spacing:0.04em">Keys done</div>
                  <div id="srv-done-${idx}" class="mono" style="font-size:1.7rem;font-weight:700;color:#0f766e">0</div>
                </div>
                <div>
                  <div style="font-size:0.8rem;color:var(--ink-muted);text-transform:uppercase;letter-spacing:0.04em">Keys waiting</div>
                  <div id="srv-wait-${idx}" class="mono" style="font-size:1.7rem;font-weight:700;color:var(--ink)">0</div>
                </div>
                <div>
                  <div style="font-size:0.8rem;color:var(--ink-muted);text-transform:uppercase;letter-spacing:0.04em">Keys / sec (4096-batch)</div>
                  <div id="srv-rate-${idx}" class="mono" style="font-size:1.7rem;font-weight:700;color:#1c2536">0</div>
                </div>
              </div>
              <canvas id="srv-canvas-${idx}" style="width:100%;height:340px;display:block;background:#f8fafc;border:1px solid var(--line);border-radius:10px"></canvas>
            </div>
          `).join("")}
        </div>

        <div style="text-align:center;font-size:0.9rem;color:var(--ink-muted);padding:4px 0">
          Simulation from measured 4096-key batch times (<span class="mono">mlkem-ek.csv</span>, rev <span class="mono">${E.meta.revision}</span>). Covers ML-KEM public key (<span class="mono">ek</span>) generation only, not full ML-KEM. Smaller batches do not run at the 4096-key rate.
        </div>
      </div>
    `;

    const resetQueues = () => {
      srvState.sides.forEach(s => {
        s.waiting = 0;
        s.done = 0;
        s.batchBusy = false;
        s.batchRemSec = 0;
        s.outDots = [];
      });
      srvState.lastTs = 0;
    };

    const updateRateLabels = () => {
      [0, 1].forEach(idx => {
        const entry = bestEntryFor(srvState.k, srvState.sides[idx].method);
        const rate = rateFor(srvState.k, srvState.sides[idx].method);
        const thNote = entry && entry.method.includes("omp") ? ` (${entry.threads}t)` : "";
        document.getElementById(`srv-rate-${idx}`).textContent = Math.round(rate).toLocaleString() + thNote;
      });
    };

    document.getElementById("srv-k").addEventListener("change", e => {
      srvState.k = Number(e.target.value);
      resetQueues();
      updateRateLabels();
    });
    document.getElementById("srv-arrival").addEventListener("input", e => {
      srvState.arrivalRate = Number(e.target.value);
      document.getElementById("srv-arrival-lbl").textContent = srvState.arrivalRate.toLocaleString() + " / s";
    });
    document.getElementById("srv-pause").addEventListener("click", e => {
      srvState.paused = !srvState.paused;
      e.target.textContent = srvState.paused ? "Resume" : "Pause";
      srvState.lastTs = 0;
    });
    document.getElementById("srv-reset").addEventListener("click", resetQueues);
    [0, 1].forEach(idx => {
      document.getElementById(`srv-sel-${idx}`).addEventListener("change", e => {
        srvState.sides[idx].method = e.target.value;
        resetQueues();
        updateRateLabels();
      });
    });

    const drawSide = (idx, dt) => {
      const side = srvState.sides[idx];
      const entry = bestEntryFor(srvState.k, side.method);
      const batchSec = entry ? entry.end_to_end_ms / 1000 : 1;
      const rate = rateFor(srvState.k, side.method);
      const canvas = document.getElementById(`srv-canvas-${idx}`);
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(300, Math.floor(rect.width));
      const h = Math.max(240, Math.floor(rect.height));
      const dpr = window.devicePixelRatio || 1;
      if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      if (!srvState.paused && dt > 0) {
        const simDt = TIME_SCALE * dt;
        side.waiting += srvState.arrivalRate * simDt;

        /* Only process full batches of 4096 keys; never run smaller batches at the 4096-key rate. */
        if (!side.batchBusy && side.waiting >= BATCH_SIZE) {
          side.waiting -= BATCH_SIZE;
          side.batchBusy = true;
          side.batchRemSec = batchSec;
        }
        if (side.batchBusy) {
          side.batchRemSec -= simDt;
          while (side.batchBusy && side.batchRemSec <= 0) {
            side.done += BATCH_SIZE;
            for (let d = 0; d < 12; d++) {
              if (side.outDots.length < 90) {
                side.outDots.push({ x: w * 0.78 + d * 3, y: h * 0.5 + (Math.random() - 0.5) * 32 });
              }
            }
            if (side.waiting >= BATCH_SIZE) {
              side.waiting -= BATCH_SIZE;
              side.batchRemSec += batchSec;
            } else {
              side.batchBusy = false;
              side.batchRemSec = 0;
            }
          }
        }
        for (let i = side.outDots.length - 1; i >= 0; i--) {
          side.outDots[i].x += 180 * dt;
          if (side.outDots[i].x > w + 10) side.outDots.splice(i, 1);
        }
      }

      ctx.clearRect(0, 0, w, h);
      const srvX = w * 0.65;
      const srvW = 104;
      const srvH = 114;
      const srvY = (h - srvH) * 0.5;

      // Queue zone background
      ctx.fillStyle = "#eef2f7";
      ctx.fillRect(12, 18, srvX - 24, h - 36);
      ctx.strokeStyle = "#cbd5e1";
      ctx.strokeRect(12, 18, srvX - 24, h - 36);

      // Visual dots: 1 dot = 128 queued keys (so 4096 keys = 32 dots)
      const cols = Math.max(1, Math.floor((srvX - 42) / 14));
      const rows = Math.max(1, Math.floor((h - 64) / 14));
      const maxShow = cols * rows;
      const dotCount = Math.min(Math.floor(side.waiting / 128), maxShow);
      const overloaded = srvState.arrivalRate > rate;
      ctx.fillStyle = overloaded ? "#dc2626" : "#2563eb";
      for (let i = 0; i < dotCount; i++) {
        const col = Math.floor(i / rows);
        const row = i % rows;
        const dx = srvX - 26 - col * 14;
        const dy = 36 + row * 14;
        ctx.beginPath();
        ctx.arc(dx, dy, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "#52627a";
      ctx.font = "11px SF Mono, Menlo, monospace";
      ctx.textAlign = "left";
      ctx.fillText("1 dot = 128 keys (32 dots = 4096-key batch)", 20, h - 26);

      // Server box
      const meta = EK_MAP[side.method] || { color: "#1c2536", short: side.method };
      ctx.fillStyle = meta.color;
      ctx.fillRect(srvX, srvY, srvW, srvH);
      ctx.fillStyle = "#ffffff";
      ctx.font = "700 13px Avenir Next, Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(meta.short, srvX + srvW * 0.5, srvY + 34);
      ctx.font = "600 12px SF Mono, Menlo, monospace";
      ctx.fillText(Math.round(rate).toLocaleString() + "/s", srvX + srvW * 0.5, srvY + 56);
      ctx.font = "11px SF Mono, Menlo, monospace";
      ctx.fillText(side.batchBusy ? "Batch 4096" : "Wait 4096", srvX + srvW * 0.5, srvY + 82);

      // Completed dots exiting right
      ctx.fillStyle = "#0f766e";
      for (let i = 0; i < side.outDots.length; i++) {
        ctx.beginPath();
        ctx.arc(side.outDots[i].x, side.outDots[i].y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }

      const waitInt = Math.floor(side.waiting);
      document.getElementById(`srv-done-${idx}`).textContent = Math.floor(side.done).toLocaleString();
      const waitEl = document.getElementById(`srv-wait-${idx}`);
      waitEl.textContent = waitInt.toLocaleString();
      waitEl.style.color = overloaded && waitInt > 0 ? "#dc2626" : "var(--ink)";
    };

    const tick = ts => {
      if (serverActive) {
        const dt = srvState.lastTs ? Math.min(0.1, (ts - srvState.lastTs) / 1000) : 0.016;
        srvState.lastTs = ts;
        drawSide(0, dt);
        drawSide(1, dt);
      }
      serverRaf = requestAnimationFrame(tick);
    };

    updateRateLabels();
    const origStart = startServerLoop;
    U.startServerLoop = () => {
      origStart();
      if (serverRaf === null) {
        srvState.lastTs = 0;
        serverRaf = requestAnimationFrame(tick);
      }
    };
  }

  U.stopServerLoop = stopServerLoop;
  U.buildServer = buildServer;
})(window.QS_UI);
