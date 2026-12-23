(function (U) {
  "use strict";
  const { pages, fmtMs, fmtSp } = U;

  function buildMlkemEk() {
    const page = pages.mlkem_ek;
    const E = window.QS_MLKEM_EK_DATA;
    if (!page || !E) {
      if (page) page.innerHTML = `<div class="band"><div class="wrap"><p class="sub">ML-KEM ek data (mlkem_ek_data.js) not loaded.</p></div></div>`;
      return;
    }

    const state = { k: 4, count: 4096 };
    const STAGE_COLORS = {
      hash_sample: "#2563eb",
      matvec: "#1c2536",
      transfer: "#0f766e",
      encoding: "#d97706"
    };

    page.innerHTML = `
      <div class="band band-white">
        <div class="wrap">
          <div class="sec-head">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ FIPS 203 ML-KEM Public Key Generation ]</div>
              <h2>ML-KEM <code>ek</code> Generation (Serial, OpenMP, CUDA, CUDA+OpenMP)</h2>
              <p class="sub">${E.meta.cpu_model} (${E.meta.logical_cores} cores) &middot; ${E.meta.compiler} &middot; rev <span class="mono">${E.meta.revision}</span> &middot; inputs: <span class="mono">${E.meta.input_source}</span></p>
            </div>
            <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
              <label class="sub" style="margin:0">k:</label>
              <select id="ek-k"><option value="2">k = 2 (ML-KEM-512)</option><option value="3">k = 3 (ML-KEM-768)</option><option value="4" selected>k = 4 (ML-KEM-1024)</option></select>
              <label class="sub" style="margin:0">Keys:</label>
              <select id="ek-keys">
                <option value="1">1</option><option value="16">16</option><option value="64">64</option>
                <option value="256">256</option><option value="1024">1024</option><option value="4096" selected>4096</option>
              </select>
            </div>
          </div>

          <div class="chart-panel" style="margin-bottom:18px">
            <p class="sub" style="margin:0;line-height:1.55">
              <b>Scope &amp; Notice:</b> Benchmarks FIPS 203 encapsulation key (<span class="mono">ek</span>) generation only (<span class="mono">SHA3-512</span>, <span class="mono">SHAKE256</span>+<span class="mono">SamplePolyCBD</span>, <span class="mono">SampleNTT</span>, <span class="mono">NTT</span>, <span class="mono">A&compfn;s+e</span>, <span class="mono">ByteEncode12</span>) using synthetic seeded inputs (<span class="mono">input_source=synthetic</span>). Not a full ML-KEM implementation and not NIST certified. Do not compare directly with <span class="mono">t = A&middot;s + e</span> (<span class="mono">final_results/</span>) or <span class="mono">study</span> workloads.
            </p>
          </div>

          <div class="h2h-grid">
            <div class="chart-panel">
              <h3 style="margin:0 0 10px 0;font-size:0.95rem">End-to-End &amp; Speedup vs Serial (Best Thread Count)</h3>
              <div id="ek-summary-bars"></div>
            </div>
            <div class="chart-panel">
              <h3 style="margin:0 0 10px 0;font-size:0.95rem">Stage Breakdown (Median ms)</h3>
              <div style="display:flex;gap:12px;flex-wrap:wrap;font-size:0.78rem;margin-bottom:10px">
                <span><span style="display:inline-block;width:10px;height:10px;background:${STAGE_COLORS.hash_sample};margin-right:4px"></span>Hash/Sample</span>
                <span><span style="display:inline-block;width:10px;height:10px;background:${STAGE_COLORS.matvec};margin-right:4px"></span>Matvec</span>
                <span><span style="display:inline-block;width:10px;height:10px;background:${STAGE_COLORS.transfer};margin-right:4px"></span>Transfer</span>
                <span><span style="display:inline-block;width:10px;height:10px;background:${STAGE_COLORS.encoding};margin-right:4px"></span>Encoding</span>
              </div>
              <div id="ek-stage-bars"></div>
            </div>
          </div>
        </div>
      </div>

      <div class="band">
        <div class="wrap">
          <div class="sec-head" style="margin-bottom:14px">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ Effect of Thread Count ]</div>
              <h2>OpenMP vs CUDA+OpenMP Across Threads (1, 2, 4, 8)</h2>
            </div>
          </div>
          <div class="h2h-grid" style="margin-bottom:18px">
            <div class="chart-panel">
              <canvas id="ek-thread-canvas" style="width:100%;height:260px;display:block"></canvas>
            </div>
            <div class="chart-panel">
              <div class="tbl-wrap">
                <table>
                  <thead><tr><th>Method</th><th class="num">Threads</th><th class="num">Hash/Sample</th><th class="num">Matvec</th><th class="num">Transfer</th><th class="num">Encoding</th><th class="num">End-to-End</th><th class="num">Speedup</th></tr></thead>
                  <tbody id="ek-thread-tbody"></tbody>
                </table>
              </div>
            </div>
          </div>

          <div class="sec-head" style="margin-bottom:12px">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ Full Measurements ]</div>
              <h2>All Recorded Configurations (Median &amp; P95 ms)</h2>
            </div>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead><tr><th>Method</th><th class="num">Threads</th><th class="num">Hash/Sample</th><th class="num">Matvec</th><th class="num">Transfer</th><th class="num">Encoding</th><th class="num">End-to-End (med / p95)</th><th class="num">Speedup</th></tr></thead>
              <tbody id="ek-full-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    `;

    function bestOf(entries, methodName) {
      const list = entries.filter(e => e.method === methodName);
      if (!list.length) return null;
      return list.reduce((a, b) => (b.end_to_end_ms < a.end_to_end_ms ? b : a));
    }

    function drawThreadChart(entries, serialMs) {
      const canvas = document.getElementById("ek-thread-canvas");
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(320, Math.floor(rect.width));
      const h = 260;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const omp = E.threads.map(t => entries.find(e => e.method === "openmp_ek" && e.threads === t)).filter(Boolean);
      const cuOmp = E.threads.map(t => entries.find(e => e.method === "cuda_ek_omp" && e.threads === t)).filter(Boolean);
      const allVals = [...omp, ...cuOmp].map(e => e.end_to_end_ms);
      if (!allVals.length) return;

      const maxV = Math.max(...allVals, 1e-6);
      const padL = 62, padR = 20, padT = 34, padB = 34;
      const pw = w - padL - padR, ph = h - padT - padB;

      ctx.strokeStyle = "#cbd5e1";
      ctx.beginPath();
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, padT + ph);
      ctx.lineTo(padL + pw, padT + ph);
      ctx.stroke();

      ctx.fillStyle = "#52627a";
      ctx.font = "11px SF Mono, Menlo, monospace";
      ctx.textAlign = "right";
      for (let i = 0; i <= 4; i++) {
        const v = (maxV * i) / 4;
        const y = padT + ph - (ph * i) / 4;
        ctx.fillText(fmtMs(v), padL - 6, y + 4);
      }

      const plotSeries = (list, color) => {
        if (!list.length) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        list.forEach((e, idx) => {
          const x = padL + (idx / Math.max(1, E.threads.length - 1)) * pw;
          const y = padT + ph - (e.end_to_end_ms / maxV) * ph;
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.fillStyle = color;
        list.forEach((e, idx) => {
          const x = padL + (idx / Math.max(1, E.threads.length - 1)) * pw;
          const y = padT + ph - (e.end_to_end_ms / maxV) * ph;
          ctx.beginPath();
          ctx.arc(x, y, 4, 0, Math.PI * 2);
          ctx.fill();
        });
      };

      plotSeries(omp, "#2563eb");
      plotSeries(cuOmp, "#0f766e");

      ctx.fillStyle = "#141c2b";
      ctx.textAlign = "center";
      E.threads.forEach((t, idx) => {
        const x = padL + (idx / Math.max(1, E.threads.length - 1)) * pw;
        ctx.fillText(t + " th", x, padT + ph + 18);
      });

      ctx.textAlign = "left";
      ctx.fillStyle = "#2563eb";
      ctx.fillText("OpenMP ek", 12, 16);
      ctx.fillStyle = "#0f766e";
      ctx.fillText("CUDA+OpenMP ek", 96, 16);
      if (serialMs > 0) {
        ctx.fillStyle = "#52627a";
        ctx.textAlign = "right";
        ctx.fillText("Serial: " + fmtMs(serialMs) + " ms", w - 8, 16);
      }
    }

    function render() {
      const map = E.results[String(state.k)][String(state.count)];
      const entries = Object.values(map);
      const ser = bestOf(entries, "serial_ek");
      const omp = bestOf(entries, "openmp_ek");
      const cu = bestOf(entries, "cuda_ek");
      const cuOmp = bestOf(entries, "cuda_ek_omp");
      const bestList = [ser, omp, cu, cuOmp].filter(Boolean);
      const serialMs = ser ? ser.end_to_end_ms : 0;
      const maxE2e = Math.max(1e-6, ...bestList.map(e => e.end_to_end_ms));

      document.getElementById("ek-summary-bars").innerHTML = bestList.map(e => {
        const pct = Math.max(2, (e.end_to_end_ms / maxE2e) * 100);
        const label = e.method + (e.method.includes("omp") ? ` (${e.threads}t)` : "");
        return `<div style="margin-bottom:9px">
          <div style="display:flex;justify-content:space-between;font-size:0.82rem">
            <span class="mono">${label}</span>
            <span class="mono"><b>${fmtMs(e.end_to_end_ms)} ms</b> (${fmtSp(serialMs, e.end_to_end_ms)})</span>
          </div>
          <div style="height:10px;background:#e2e8f0;border-radius:4px;overflow:hidden">
            <div style="height:100%;width:${pct.toFixed(1)}%;background:#1c2536"></div>
          </div>
        </div>`;
      }).join("");

      document.getElementById("ek-stage-bars").innerHTML = bestList.map(e => {
        const label = e.method + (e.method.includes("omp") ? ` (${e.threads}t)` : "");
        const seg = (val, color) => {
          const w = Math.max(0, (val / maxE2e) * 100);
          return `<div style="width:${w.toFixed(2)}%;background:${color};height:100%"></div>`;
        };
        return `<div style="margin-bottom:9px">
          <div style="display:flex;justify-content:space-between;font-size:0.78rem">
            <span class="mono">${label}</span>
            <span class="mono">${fmtMs(e.hash_sample_ms)} + ${fmtMs(e.matvec_ms)} + ${fmtMs(e.transfer_ms)} + ${fmtMs(e.encoding_ms)} ms</span>
          </div>
          <div style="height:10px;background:#e2e8f0;border-radius:4px;overflow:hidden;display:flex">
            ${seg(e.hash_sample_ms, STAGE_COLORS.hash_sample)}
            ${seg(e.matvec_ms, STAGE_COLORS.matvec)}
            ${seg(e.transfer_ms, STAGE_COLORS.transfer)}
            ${seg(e.encoding_ms, STAGE_COLORS.encoding)}
          </div>
        </div>`;
      }).join("");

      const thRows = entries.filter(e => e.method === "openmp_ek" || e.method === "cuda_ek_omp");
      document.getElementById("ek-thread-tbody").innerHTML = thRows.map(e => `
        <tr>
          <td class="mono">${e.method}</td>
          <td class="num mono">${e.threads}</td>
          <td class="num mono">${fmtMs(e.hash_sample_ms)}</td>
          <td class="num mono">${fmtMs(e.matvec_ms)}</td>
          <td class="num mono">${fmtMs(e.transfer_ms)}</td>
          <td class="num mono">${fmtMs(e.encoding_ms)}</td>
          <td class="num mono"><b>${fmtMs(e.end_to_end_ms)}</b></td>
          <td class="num mono">${fmtSp(serialMs, e.end_to_end_ms)}</td>
        </tr>`).join("");

      document.getElementById("ek-full-tbody").innerHTML = entries.map(e => `
        <tr>
          <td class="mono">${e.method}</td>
          <td class="num mono">${e.threads}</td>
          <td class="num mono">${fmtMs(e.hash_sample_ms)}</td>
          <td class="num mono">${fmtMs(e.matvec_ms)}</td>
          <td class="num mono">${fmtMs(e.transfer_ms)}</td>
          <td class="num mono">${fmtMs(e.encoding_ms)}</td>
          <td class="num mono"><b>${fmtMs(e.end_to_end_ms)}</b> / ${fmtMs(e.end_to_end_p95_ms)}</td>
          <td class="num mono">${fmtSp(serialMs, e.end_to_end_ms)}</td>
        </tr>`).join("");

      drawThreadChart(entries, serialMs);
    }

    document.getElementById("ek-k").addEventListener("change", e => { state.k = Number(e.target.value); render(); });
    document.getElementById("ek-keys").addEventListener("change", e => { state.count = Number(e.target.value); render(); });
    render();
  }

  U.buildMlkemEk = buildMlkemEk;
})(window.QS_UI);
