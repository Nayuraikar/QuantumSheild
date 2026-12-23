(function (U) {
  "use strict";
  const { DATA, reducedMotion, METHODS, MMAP, SIX_VERSIONS, BD_COLORS, fmtMs, fmtSp, cellOf, pages, setPage, showTip, hideTip } = U;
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
    if (!page) return;

    const TIME_SCALE = 0.001; // 1000x slower than real time for both servers
    const srvState = {
      k: 4,
      arrivalRate: 5000,
      paused: false,
      lastTs: 0,
      sides: [
        { method: "serial", waiting: 0, done: 0, queueDots: [], outDots: [], spawnAcc: 0, drainAcc: 0 },
        { method: "cuda", methodDefault: "cuda", waiting: 0, done: 0, queueDots: [], outDots: [], spawnAcc: 0, drainAcc: 0 }
      ]
    };

    const rateFor = (k, method) => {
      const c = cellOf(k, 4096, method);
      if (!c || !c.median_ms || c.median_ms <= 0) return 0;
      return 4096 / (c.median_ms / 1000);
    };

    const optsHtml = def => METHODS.map(m =>
      `<option value="${m.key}"${m.key === def ? " selected" : ""}>${m.label}</option>`
    ).join("");

    page.innerHTML = `
      <div style="min-height:calc(100vh - 64px);display:flex;flex-direction:column;justify-content:space-between;max-width:1440px;margin:0 auto;padding:20px 36px;gap:16px">
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:16px;background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 22px">
          <div>
            <h1 style="margin:0;font-size:1.55rem;letter-spacing:-0.02em">Quantum-safe server</h1>
            <div style="font-size:0.9rem;color:var(--ink-muted)">Time slowed <b>1000&times;</b> (0.001&times; real time) equally for both servers</div>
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
              <input id="srv-arrival" type="range" min="100" max="60000" step="100" value="5000" style="width:220px">
              <span id="srv-arrival-lbl" class="mono" style="font-size:1.15rem;min-width:115px;text-align:right">5,000 / s</span>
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
                  ${optsHtml(idx === 0 ? "serial" : "cuda")}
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
                  <div style="font-size:0.8rem;color:var(--ink-muted);text-transform:uppercase;letter-spacing:0.04em">Keys / sec</div>
                  <div id="srv-rate-${idx}" class="mono" style="font-size:1.7rem;font-weight:700;color:#1c2536">0</div>
                </div>
              </div>
              <canvas id="srv-canvas-${idx}" style="width:100%;height:340px;display:block;background:#f8fafc;border:1px solid var(--line);border-radius:10px"></canvas>
            </div>
          `).join("")}
        </div>

        <div style="text-align:center;font-size:0.9rem;color:var(--ink-muted);padding:4px 0">
          Simulation from measured batch times. Covers only t = A&middot;s + e, not a full key exchange. Assumes full batches of 4096.
        </div>
      </div>
    `;

    const resetQueues = () => {
      srvState.sides.forEach(s => {
        s.waiting = 0;
        s.done = 0;
        s.queueDots = [];
        s.outDots = [];
        s.spawnAcc = 0;
        s.drainAcc = 0;
      });
      srvState.lastTs = 0;
    };

    const updateRateLabels = () => {
      [0, 1].forEach(idx => {
        const rate = rateFor(srvState.k, srvState.sides[idx].method);
        document.getElementById(`srv-rate-${idx}`).textContent = Math.round(rate).toLocaleString();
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
        const simArr = srvState.arrivalRate * TIME_SCALE * dt;
        const simDrain = rate * TIME_SCALE * dt;
        side.waiting += simArr;
        const drained = Math.min(side.waiting, simDrain);
        side.waiting -= drained;
        side.done += drained;

        side.spawnAcc += simArr;
        while (side.spawnAcc >= 1) {
          side.spawnAcc -= 1;
          if (side.queueDots.length < 480) {
            side.queueDots.push({ x: 14, y: h * 0.5 + (Math.random() - 0.5) * 24 });
          }
        }
        side.drainAcc += drained;
        while (side.drainAcc >= 1) {
          side.drainAcc -= 1;
          if (side.queueDots.length > 0) side.queueDots.shift();
          if (side.outDots.length < 80) {
            side.outDots.push({ x: w * 0.78, y: h * 0.5 + (Math.random() - 0.5) * 28 });
          }
        }
        for (let i = side.outDots.length - 1; i >= 0; i--) {
          side.outDots[i].x += 180 * dt;
          if (side.outDots[i].x > w + 10) side.outDots.splice(i, 1);
        }
      }

      ctx.clearRect(0, 0, w, h);
      const srvX = w * 0.66;
      const srvW = 86;
      const srvH = 110;
      const srvY = (h - srvH) * 0.5;

      // Queue zone background
      ctx.fillStyle = "#eef2f7";
      ctx.fillRect(12, 18, srvX - 24, h - 36);
      ctx.strokeStyle = "#cbd5e1";
      ctx.strokeRect(12, 18, srvX - 24, h - 36);

      // Arrange queued dots neatly from right (server gate) to left
      const cols = Math.max(1, Math.floor((srvX - 42) / 14));
      const rows = Math.max(1, Math.floor((h - 60) / 14));
      const maxShow = cols * rows;
      const visCount = Math.min(side.queueDots.length, maxShow);
      const overloaded = srvState.arrivalRate > rate;
      ctx.fillStyle = overloaded ? "#dc2626" : "#2563eb";
      for (let i = 0; i < visCount; i++) {
        const col = Math.floor(i / rows);
        const row = i % rows;
        const dx = srvX - 26 - col * 14;
        const dy = 36 + row * 14;
        ctx.beginPath();
        ctx.arc(dx, dy, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Server box
      const meta = MMAP[side.method] || { color: "#1c2536", short: side.method };
      ctx.fillStyle = meta.color;
      ctx.fillRect(srvX, srvY, srvW, srvH);
      ctx.fillStyle = "#ffffff";
      ctx.font = "700 14px Avenir Next, Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(meta.short, srvX + srvW * 0.5, srvY + srvH * 0.5 - 4);
      ctx.font = "600 12px SF Mono, Menlo, monospace";
      ctx.fillText(Math.round(rate).toLocaleString() + "/s", srvX + srvW * 0.5, srvY + srvH * 0.5 + 16);

      // Completed dots exiting right
      ctx.fillStyle = "#0f766e";
      for (let i = 0; i < side.outDots.length; i++) {
        ctx.beginPath();
        ctx.arc(side.outDots[i].x, side.outDots[i].y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Update numeric readouts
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
