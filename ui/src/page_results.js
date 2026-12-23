(function (U) {
  "use strict";
  const { DATA, reducedMotion, METHODS, MMAP, SIX_VERSIONS, BD_COLORS, fmtMs, fmtSp, cellOf, pages, setPage, showTip, hideTip } = U;
  /* ==================== PAGE 2: BENCHMARKS ==================== */
  const resState = {
    k: 4,
    count: "all",
    bdCount: 4096,
    active: new Set(METHODS.map(m => m.key)),
    tab: "table",
    chooseK: 4,
    chooseC: 4096,
    h2hA: "cuda",
    h2hB: "openacc",
    showDetails: false
  };

  function getSortedFor(k, c) {
    return METHODS.map(m => ({ m, cell: cellOf(k, c, m.key) }))
      .sort((a, b) => a.cell.median_ms - b.cell.median_ms);
  }

  function renderChooseVersion() {
    const k = resState.chooseK, c = resState.chooseC;
    const sorted = getSortedFor(k, c);
    const first = sorted[0], second = sorted[1];
    const marginMs = second.cell.median_ms - first.cell.median_ms;
    const marginRatio = second.cell.median_ms / first.cell.median_ms;

    document.getElementById("choose-summary").innerHTML = `
      <div>
        <div class="bracket-tag">[ Fastest for k=${k}, ${c} keys ]</div>
        <div style="font-size:1.65rem;font-weight:800;margin:6px 0 4px 0;display:flex;align-items:center;gap:10px">
          <span class="dot" style="background:${first.m.color};width:12px;height:12px"></span>
          <span>${first.m.label}</span>
        </div>
        <div class="sub" style="margin:0">Recorded median: <strong>${fmtMs(first.cell.median_ms)} ms</strong> (P95: ${fmtMs(first.cell.p95_ms)} ms)</div>
      </div>
      <div style="text-align:right">
        <div class="sub" style="margin:0">Margin over #2 (${second.m.label}: ${fmtMs(second.cell.median_ms)} ms)</div>
        <div style="font-size:1.35rem;font-weight:700;margin-top:4px">${fmtMs(marginMs)} ms faster (${marginRatio.toFixed(2)}×)</div>
      </div>
    `;

    let gridHtml = `<thead><tr><th>k \\ Keys</th>${DATA.key_counts.map(kc => `<th>${kc}</th>`).join("")}</tr></thead><tbody>`;
    DATA.ks.forEach(kv => {
      gridHtml += `<tr><th>k = ${kv}</th>`;
      DATA.key_counts.forEach(kc => {
        const w = getSortedFor(kv, kc)[0];
        const sel = (kv === k && kc === c) ? "selected" : "";
        gridHtml += `<td class="winner-cell ${sel}" data-wk="${kv}" data-wc="${kc}">
          <div style="display:inline-flex;align-items:center;gap:6px;font-weight:700"><span class="dot" style="background:${w.m.color}"></span>${w.m.short}</div>
          <div class="sub" style="margin:2px 0 0 0;font-size:0.74rem">${fmtMs(w.cell.median_ms)} ms</div>
        </td>`;
      });
      gridHtml += `</tr>`;
    });
    gridHtml += `</tbody>`;
    const tbl = document.getElementById("winner-grid");
    tbl.innerHTML = gridHtml;
    tbl.querySelectorAll(".winner-cell").forEach(td => {
      td.addEventListener("click", () => {
        resState.chooseK = Number(td.dataset.wk);
        resState.chooseC = Number(td.dataset.wc);
        document.getElementById("choose-k-sel").value = String(resState.chooseK);
        document.getElementById("choose-c-sel").value = String(resState.chooseC);
        renderChooseVersion();
      });
    });
  }

  function renderHeadToHead() {
    const k = resState.k;
    const mA = MMAP[resState.h2hA], mB = MMAP[resState.h2hB];
    const ptsA = DATA.key_counts.map(c => ({ c, cell: cellOf(k, c, mA.key) }));
    const ptsB = DATA.key_counts.map(c => ({ c, cell: cellOf(k, c, mB.key) }));

    // Find crossovers where winner changes between adjacent key counts
    const winners = DATA.key_counts.map((c, i) => ptsA[i].cell.median_ms <= ptsB[i].cell.median_ms ? "A" : "B");
    const crossovers = [];
    for (let i = 1; i < winners.length; i++) {
      if (winners[i] !== winners[i - 1]) {
        crossovers.push({
          fromC: DATA.key_counts[i - 1],
          toC: DATA.key_counts[i],
          fromWinner: winners[i - 1] === "A" ? mA.short : mB.short,
          toWinner: winners[i] === "A" ? mA.short : mB.short
        });
      }
    }

    const W = 580, H = 300, pad = { l: 60, r: 20, t: 22, b: 40 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    let minV = Infinity, maxV = 0;
    [...ptsA, ...ptsB].forEach(p => { if (p.cell.median_ms > 0) { minV = Math.min(minV, p.cell.median_ms); maxV = Math.max(maxV, p.cell.median_ms); } });
    const minE = Math.floor(Math.log10(minV)), maxE = Math.ceil(Math.log10(maxV));
    const xPos = c => pad.l + (Math.log10(c) / Math.log10(4096)) * pw;
    const yPos = v => pad.t + ph - ((Math.log10(v) - minE) / (maxE - minE)) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    for (let e = minE; e <= maxE; e++) {
      const y = pad.t + ph - ((e - minE) / (maxE - minE)) * ph;
      const lbl = e >= 0 ? String(Math.pow(10, e)) : Math.pow(10, e).toFixed(-e);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#eef2f7"/>`;
      svg += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#52627a">${lbl}</text>`;
    }
    DATA.key_counts.forEach(c => {
      svg += `<text x="${xPos(c)}" y="${pad.t + ph + 18}" text-anchor="middle" font-size="11" fill="#141c2b">${c}</text>`;
    });
    crossovers.forEach(cr => {
      const mx = (xPos(cr.fromC) + xPos(cr.toC)) / 2;
      svg += `<line x1="${mx}" y1="${pad.t}" x2="${mx}" y2="${pad.t + ph}" stroke="#1c2536" stroke-dasharray="4 3" stroke-width="1.5"/>`;
      svg += `<text x="${mx}" y="${pad.t + 12}" text-anchor="middle" font-size="10" font-weight="700" fill="#1c2536">${cr.toWinner} leads</text>`;
    });
    svg += `<path d="M ${pad.l} ${pad.t} V ${pad.t + ph} H ${W - pad.r}" fill="none" stroke="#94a3b8"/>`;

    [{ m: mA, pts: ptsA }, { m: mB, pts: ptsB }].forEach(({ m, pts }) => {
      svg += `<polyline fill="none" stroke="${m.color}" stroke-width="2.6" points="${pts.map(p => `${xPos(p.c).toFixed(1)},${yPos(p.cell.median_ms).toFixed(1)}`).join(" ")}"/>`;
      pts.forEach(p => {
        svg += `<circle class="svg-dot" cx="${xPos(p.c).toFixed(1)}" cy="${yPos(p.cell.median_ms).toFixed(1)}" r="4.2" fill="${m.color}" stroke="#fff" stroke-width="1.3"
          data-tip="${m.label} · k=${k}, ${p.c} keys<br>Median: <b>${fmtMs(p.cell.median_ms)} ms</b>"/>`;
      });
    });
    svg += `</svg>`;
    const chartEl = document.getElementById("h2h-chart");
    chartEl.innerHTML = svg;
    chartEl.querySelectorAll("circle[data-tip]").forEach(el => {
      el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
      el.addEventListener("mouseleave", hideTip);
    });

    const crossText = crossovers.length
      ? crossovers.map(cr => `Winner switches from <strong>${cr.fromWinner}</strong> to <strong>${cr.toWinner}</strong> between ${cr.fromC} and ${cr.toC} keys.`).join(" ")
      : `<strong>${winners[0] === "A" ? mA.label : mB.label}</strong> is faster across all key counts for k=${k}.`;
    document.getElementById("h2h-crossover").innerHTML = crossText;

    const c = resState.bdCount;
    const renderBdCard = (m) => {
      const cell = cellOf(k, c, m.key);
      let rows = `<div class="rec-row main"><span>${m.label} (${c} keys)</span><span>${fmtMs(cell.median_ms)} ms</span></div>`;
      if (cell.breakdown) {
        Object.keys(cell.breakdown).forEach(bk => {
          rows += `<div class="rec-row"><code>${bk}</code><span>${fmtMs(cell.breakdown[bk].median_ms)} ms</span></div>`;
        });
      } else {
        rows += `<div class="rec-row"><span>Sub-stage breakdown</span><span>Not recorded</span></div>`;
      }
      return rows;
    };
    document.getElementById("h2h-bd").innerHTML = renderBdCard(mA) + `<div style="height:14px"></div>` + renderBdCard(mB);
  }

  function buildResults() {
    pages.results.innerHTML = `
      <div class="band">
        <div class="wrap">
          <div class="bracket-tag" style="margin-bottom:8px">[ Kaggle Benchmark Run ]</div>
          <h2 class="big-statement" style="margin-bottom:8px">Measured Scaling, <span class="steel">Speedup</span> &amp; Breakdown</h2>
          <p class="sub" style="margin-bottom:24px">Serial, OpenMP (best threads), CUDA, and 1-rank MPI/MPI+CUDA from <code>ranks1</code>; 2-rank MPI/MPI+CUDA from <code>ranks2</code>; OpenACC from <code>openacc</code>.</p>
          <div class="filter-strip">
            <div class="filter-col"><span class="filter-lbl">Dimension (k)</span><div class="seg" id="res-k"></div></div>
            <div class="filter-col"><span class="filter-lbl">Key Count</span><div class="seg" id="res-c"></div></div>
            <div class="filter-col" style="flex:1 1 320px"><span class="filter-lbl">Versions</span><div class="v-toggles" id="res-v"></div></div>
          </div>
        </div>
      </div>

      <div class="band band-white">
        <div class="wrap charts-pair">
          <div class="chart-panel">
            <div class="chart-head"><h2 id="ct-title">Median Time vs Key Count</h2><span class="sub">Log-log (ms)</span></div>
            <div class="chart-wrap" id="ct-wrap"></div>
            <div class="legend" id="ct-legend"></div>
          </div>
          <div class="chart-panel">
            <div class="chart-head"><h2>Speedup vs Serial</h2><span class="sub" id="cs-badge"></span></div>
            <div class="chart-wrap" id="cs-wrap"></div>
          </div>
        </div>
      </div>

      <div class="band">
        <div class="wrap">
          <div class="sec-head">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ Choose a Version ]</div>
              <h2>Fastest Recorded Backend &amp; Winner Grid</h2>
            </div>
            <div style="display:flex;gap:10px;align-items:center">
              <label class="sub" style="margin:0">k <select id="choose-k-sel"></select></label>
              <label class="sub" style="margin:0">Keys <select id="choose-c-sel"></select></label>
            </div>
          </div>
          <div class="winner-box" id="choose-summary"></div>
          <div class="tbl-wrap"><table class="winner-grid" id="winner-grid"></table></div>
        </div>
      </div>

      <div class="band band-white">
        <div class="wrap">
          <div class="sec-head">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ Head to Head ]</div>
              <h2>Compare Two Versions (k = <span id="h2h-k-lbl">4</span>)</h2>
              <p class="sub" id="h2h-crossover"></p>
            </div>
            <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
              <select id="h2h-a"></select>
              <span class="sub" style="margin:0">vs</span>
              <select id="h2h-b"></select>
            </div>
          </div>
          <div class="h2h-grid">
            <div class="chart-panel"><div class="chart-wrap" id="h2h-chart"></div></div>
            <div class="chart-panel" id="h2h-bd"></div>
          </div>
        </div>
      </div>

      <div class="band">
        <div class="wrap">
          <div class="sec-head" style="margin-bottom:16px">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ Full Measurements &amp; Metadata ]</div>
              <h2>Detailed Tables, Breakdown &amp; Environment</h2>
            </div>
            <button class="rect-btn" id="toggle-details-btn" type="button">Show details</button>
          </div>

          <div id="details-container" hidden>
            <div class="sub-tabs" id="res-subtabs">
              <button class="sub-tab active" data-tab="table" type="button">Measurements Table</button>
              <button class="sub-tab" data-tab="breakdown" type="button">Compute &amp; Transfer Breakdown</button>
              <button class="sub-tab" data-tab="env" type="button">Hardware, Compiler &amp; Commit</button>
            </div>

            <div class="sub-pane active" id="pane-table">
              <div class="tbl-wrap">
                <table>
                  <thead><tr><th>k</th><th>Keys</th><th>Version</th><th class="num">Median (ms)</th><th class="num">P95 (ms)</th><th class="num">Speedup</th><th>Notes</th></tr></thead>
                  <tbody id="res-tbody"></tbody>
                </table>
              </div>
            </div>

            <div class="sub-pane" id="pane-breakdown">
              <div class="sec-head" style="margin-bottom:16px">
                <p class="sub">Sub-stage metrics shown where recorded in the CSVs.</p>
                <select id="bd-sel"></select>
              </div>
              <div class="bd-list" id="bd-bars"></div>
              <div class="tbl-wrap">
                <table>
                  <thead><tr><th>Version</th><th>Metric</th><th class="num">Median (ms)</th><th class="num">P95 (ms)</th><th class="num">Share</th></tr></thead>
                  <tbody id="bd-tbody"></tbody>
                </table>
              </div>
            </div>

            <div class="sub-pane" id="pane-env">
              <div class="meta-grid" id="meta-two"></div>
            </div>
          </div>
        </div>
      </div>
    `;

    document.querySelectorAll("#res-subtabs .sub-tab").forEach(btn => {
      btn.addEventListener("click", () => {
        resState.tab = btn.dataset.tab;
        document.querySelectorAll("#res-subtabs .sub-tab").forEach(b => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".sub-pane").forEach(p => p.classList.toggle("active", p.id === "pane-" + resState.tab));
      });
    });

    const rk = document.getElementById("res-k");
    DATA.ks.forEach(k => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = k === resState.k ? "active" : "";
      b.textContent = "k=" + k;
      b.addEventListener("click", () => {
        resState.k = k;
        rk.querySelectorAll("button").forEach((el, i) => el.classList.toggle("active", DATA.ks[i] === k));
        renderResults();
      });
      rk.appendChild(b);
    });

    const rc = document.getElementById("res-c");
    const opts = ["all", ...DATA.key_counts];
    opts.forEach(c => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = c === resState.count ? "active" : "";
      b.textContent = c === "all" ? "All" : String(c);
      b.addEventListener("click", () => {
        resState.count = c;
        if (c !== "all") { resState.bdCount = c; document.getElementById("bd-sel").value = String(c); }
        rc.querySelectorAll("button").forEach((el, i) => el.classList.toggle("active", opts[i] === c));
        renderResults();
      });
      rc.appendChild(b);
    });

    const rv = document.getElementById("res-v");
    METHODS.forEach(m => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "v-btn active";
      b.innerHTML = `<span class="dot" style="background:${m.color}"></span>${m.label}`;
      b.addEventListener("click", () => {
        if (resState.active.has(m.key)) {
          if (resState.active.size > 1) resState.active.delete(m.key);
        } else resState.active.add(m.key);
        b.classList.toggle("active", resState.active.has(m.key));
        renderResults();
      });
      rv.appendChild(b);
    });

    const bdSel = document.getElementById("bd-sel");
    DATA.key_counts.forEach(c => {
      const o = document.createElement("option");
      o.value = String(c);
      o.textContent = c + " keys";
      if (c === resState.bdCount) o.selected = true;
      bdSel.appendChild(o);
    });
    bdSel.addEventListener("change", () => { resState.bdCount = Number(bdSel.value); renderBreakdown(); renderHeadToHead(); });

    const ckSel = document.getElementById("choose-k-sel");
    DATA.ks.forEach(k => { const o = document.createElement("option"); o.value = String(k); o.textContent = "k=" + k; if (k === resState.chooseK) o.selected = true; ckSel.appendChild(o); });
    ckSel.addEventListener("change", () => { resState.chooseK = Number(ckSel.value); renderChooseVersion(); });

    const ccSel = document.getElementById("choose-c-sel");
    DATA.key_counts.forEach(c => { const o = document.createElement("option"); o.value = String(c); o.textContent = String(c); if (c === resState.chooseC) o.selected = true; ccSel.appendChild(o); });
    ccSel.addEventListener("change", () => { resState.chooseC = Number(ccSel.value); renderChooseVersion(); });

    const hA = document.getElementById("h2h-a"), hB = document.getElementById("h2h-b");
    METHODS.forEach(m => {
      const o1 = document.createElement("option"); o1.value = m.key; o1.textContent = m.label; if (m.key === resState.h2hA) o1.selected = true; hA.appendChild(o1);
      const o2 = document.createElement("option"); o2.value = m.key; o2.textContent = m.label; if (m.key === resState.h2hB) o2.selected = true; hB.appendChild(o2);
    });
    hA.addEventListener("change", () => { resState.h2hA = hA.value; renderHeadToHead(); });
    hB.addEventListener("change", () => { resState.h2hB = hB.value; renderHeadToHead(); });

    const detBtn = document.getElementById("toggle-details-btn");
    const detBox = document.getElementById("details-container");
    detBtn.addEventListener("click", () => {
      resState.showDetails = !resState.showDetails;
      detBox.hidden = !resState.showDetails;
      detBtn.textContent = resState.showDetails ? "Hide details" : "Show details";
    });

    const mBlocks = [
      { title: "General Run (ranks1 & ranks2)", m: DATA.meta.general },
      { title: "OpenACC Run (openacc)", m: DATA.meta.openacc }
    ];
    document.getElementById("meta-two").innerHTML = mBlocks.map(b => `
      <div>
        <h3 style="margin:0 0 10px 0;font-size:1rem">${b.title}</h3>
        <div class="meta-row"><span>CPU</span><span>${b.m.cpu_model} (${b.m.logical_cores} logical cores)</span></div>
        <div class="meta-row"><span>Commit</span><span class="mono">${b.m.git_commit} (dirty: ${b.m.git_dirty})</span></div>
        <div class="meta-row"><span>Compiler</span><span>${b.m.compiler} (${b.m.build_type})</span></div>
        <div class="meta-row"><span>Flags</span><span class="mono">${b.m.compiler_flags}</span></div>
      </div>
    `).join("");

    renderResults();
  }

  function renderResults() {
    const activeList = METHODS.filter(m => resState.active.has(m.key));
    document.getElementById("ct-title").textContent = `Median Time vs Key Count (k = ${resState.k})`;
    const wrap = document.getElementById("ct-wrap");
    const W = 640, H = 340, pad = { l: 64, r: 20, t: 18, b: 42 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    let minV = Infinity, maxV = 0;
    DATA.key_counts.forEach(c => activeList.forEach(m => {
      const v = cellOf(resState.k, c, m.key).median_ms;
      if (v > 0) { minV = Math.min(minV, v); maxV = Math.max(maxV, v); }
    }));
    const minE = Math.floor(Math.log10(minV)), maxE = Math.ceil(Math.log10(maxV));
    const xPos = c => pad.l + (Math.log10(c) / Math.log10(4096)) * pw;
    const yPos = v => pad.t + ph - ((Math.log10(v) - minE) / (maxE - minE)) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    for (let e = minE; e <= maxE; e++) {
      const y = pad.t + ph - ((e - minE) / (maxE - minE)) * ph;
      const lbl = e >= 0 ? String(Math.pow(10, e)) : Math.pow(10, e).toFixed(-e);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#eef2f7"/>`;
      svg += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#52627a">${lbl}</text>`;
    }
    DATA.key_counts.forEach(c => {
      const x = xPos(c);
      svg += `<text x="${x}" y="${pad.t + ph + 18}" text-anchor="middle" font-size="11" font-weight="${resState.count === c ? 700 : 500}" fill="#141c2b">${c}</text>`;
    });
    svg += `<path d="M ${pad.l} ${pad.t} V ${pad.t + ph} H ${W - pad.r}" fill="none" stroke="#94a3b8"/>`;

    activeList.forEach(m => {
      const pts = DATA.key_counts.map(c => ({ c, cell: cellOf(resState.k, c, m.key), x: xPos(c), y: yPos(cellOf(resState.k, c, m.key).median_ms) }));
      svg += `<polyline class="svg-line" fill="none" stroke="${m.color}" stroke-width="2.4" points="${pts.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")}"/>`;
      pts.forEach(p => {
        const sp = fmtSp(cellOf(resState.k, p.c, "serial").median_ms, p.cell.median_ms);
        svg += `<circle class="svg-dot" cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${resState.count === p.c ? 5.5 : 3.8}" fill="${m.color}" stroke="#fff" stroke-width="1.3"
          data-tip="${m.label} · k=${resState.k}, ${p.c} keys<br>Median: <b>${fmtMs(p.cell.median_ms)} ms</b><br>P95: ${fmtMs(p.cell.p95_ms)} ms<br>Speedup: ${sp}"/>`;
      });
    });
    svg += `</svg>`;
    wrap.innerHTML = svg;
    if (!reducedMotion) {
      wrap.querySelectorAll(".svg-line").forEach(l => {
        const len = l.getTotalLength();
        l.style.strokeDasharray = `${len}`;
        l.style.strokeDashoffset = `${len}`;
        requestAnimationFrame(() => { l.style.strokeDashoffset = "0"; });
      });
    }
    wrap.querySelectorAll("circle[data-tip]").forEach(el => {
      el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
      el.addEventListener("mouseleave", hideTip);
    });
    document.getElementById("ct-legend").innerHTML = activeList.map(m => `<span style="display:inline-flex;align-items:center;gap:6px"><span class="dot" style="background:${m.color}"></span>${m.label}</span>`).join("");

    const targetC = resState.count === "all" ? 4096 : resState.count;
    document.getElementById("cs-badge").textContent = `${targetC} keys · k=${resState.k}`;
    const csWrap = document.getElementById("cs-wrap");
    const sMs = cellOf(resState.k, targetC, "serial").median_ms;
    const bars = activeList.filter(m => m.key !== "serial").map(m => ({ m, cell: cellOf(resState.k, targetC, m.key), sp: sMs / cellOf(resState.k, targetC, m.key).median_ms }));
    const maxSp = Math.max(2, ...bars.map(b => b.sp));
    const W2 = 500, H2 = 340, p2 = { l: 46, r: 16, t: 20, b: 80 }, pw2 = W2 - p2.l - p2.r, ph2 = H2 - p2.t - p2.b, baseY = p2.t + ph2;

    let svg2 = `<svg viewBox="0 0 ${W2} ${H2}" xmlns="http://www.w3.org/2000/svg">`;
    for (let i = 0; i <= 4; i++) {
      const val = (maxSp / 4) * i, y = baseY - (val / maxSp) * ph2;
      svg2 += `<line x1="${p2.l}" y1="${y}" x2="${W2 - p2.r}" y2="${y}" stroke="#eef2f7"/>`;
      svg2 += `<text x="${p2.l - 6}" y="${y + 4}" text-anchor="end" font-size="11" fill="#52627a">${val.toFixed(0)}×</text>`;
    }
    const y1 = baseY - (1 / maxSp) * ph2;
    svg2 += `<line x1="${p2.l}" y1="${y1}" x2="${W2 - p2.r}" y2="${y1}" stroke="#94a3b8" stroke-dasharray="3 3"/>`;
    const slot = pw2 / Math.max(1, bars.length), bw = Math.min(38, slot * 0.6);
    bars.forEach((b, i) => {
      const x = p2.l + i * slot + (slot - bw) / 2, bh = Math.max(2, (b.sp / maxSp) * ph2), y = baseY - bh;
      svg2 += `<rect class="svg-bar" x="${x.toFixed(1)}" y="${reducedMotion ? y.toFixed(1) : baseY}" width="${bw.toFixed(1)}" height="${reducedMotion ? bh.toFixed(1) : 0}" data-y="${y.toFixed(1)}" data-h="${bh.toFixed(1)}" fill="${b.m.color}"
        data-tip="${b.m.label}<br>Speedup: <b>${b.sp.toFixed(2)}×</b><br>Median: ${fmtMs(b.cell.median_ms)} ms"/>`;
      svg2 += `<text x="${(x + bw / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#141c2b">${b.sp.toFixed(1)}×</text>`;
      svg2 += `<text x="${(x + bw / 2).toFixed(1)}" y="${baseY + 15}" text-anchor="end" transform="rotate(-32 ${(x + bw / 2).toFixed(1)} ${baseY + 15})" font-size="10.5" fill="#52627a">${b.m.short}</text>`;
    });
    svg2 += `<path d="M ${p2.l} ${p2.t} V ${baseY} H ${W2 - p2.r}" fill="none" stroke="#94a3b8"/>`;
    svg2 += `</svg>`;
    csWrap.innerHTML = svg2;
    if (!reducedMotion) {
      requestAnimationFrame(() => csWrap.querySelectorAll(".svg-bar").forEach(b => {
        b.setAttribute("y", b.dataset.y);
        b.setAttribute("height", b.dataset.h);
      }));
    }
    csWrap.querySelectorAll("rect[data-tip]").forEach(el => {
      el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
      el.addEventListener("mouseleave", hideTip);
    });

    const counts = resState.count === "all" ? DATA.key_counts : [resState.count];
    const rows = [];
    counts.forEach(c => {
      const ser = cellOf(resState.k, c, "serial").median_ms;
      activeList.forEach(m => {
        const cell = cellOf(resState.k, c, m.key);
        const sp = m.key === "serial" ? "1.00×" : fmtSp(ser, cell.median_ms);
        const note = m.key === "openmp" ? `${cell.threads} thread${cell.threads === 1 ? "" : "s"}` : "";
        rows.push(`<tr><td>${resState.k}</td><td>${c}</td><td><span class="dot" style="background:${m.color};margin-right:8px"></span><strong>${m.label}</strong></td><td class="num">${fmtMs(cell.median_ms)}</td><td class="num">${fmtMs(cell.p95_ms)}</td><td class="num"><strong>${sp}</strong></td><td>${note}</td></tr>`);
      });
    });
    document.getElementById("res-tbody").innerHTML = rows.join("");
    document.getElementById("h2h-k-lbl").textContent = String(resState.k);
    renderChooseVersion();
    renderHeadToHead();
    renderBreakdown();
  }

  function renderBreakdown() {
    const k = resState.k, c = resState.bdCount;
    const activeBd = METHODS.filter(m => resState.active.has(m.key) && cellOf(k, c, m.key).breakdown);
    const barsEl = document.getElementById("bd-bars"), tb = document.getElementById("bd-tbody");
    if (!activeBd.length) {
      barsEl.innerHTML = `<p class="sub">No selected version records breakdown metrics.</p>`;
      tb.innerHTML = "";
      return;
    }
    const tRows = [];
    barsEl.innerHTML = activeBd.map(m => {
      const cell = cellOf(k, c, m.key), bd = cell.breakdown;
      const bKeys = Object.keys(bd).filter(key => !(key === "transfer" && (bd.h2d || bd.d2h)));
      const sum = bKeys.reduce((a, key) => a + bd[key].median_ms, 0) || cell.median_ms;
      const segs = bKeys.map(key => `<div class="bd-seg" style="width:${((bd[key].median_ms / sum) * 100).toFixed(2)}%;background:${BD_COLORS[key] || "#94a3b8"}" data-tip="${m.label} · ${key}: ${fmtMs(bd[key].median_ms)} ms"></div>`).join("");
      Object.keys(bd).forEach(key => {
        const sh = cell.median_ms > 0 ? ((bd[key].median_ms / cell.median_ms) * 100).toFixed(1) + "%" : "—";
        tRows.push(`<tr><td>${m.label}</td><td><span class="dot" style="background:${BD_COLORS[key] || "#94a3b8"};margin-right:8px"></span><code>${key}</code></td><td class="num">${fmtMs(bd[key].median_ms)}</td><td class="num">${fmtMs(bd[key].p95_ms)}</td><td class="num">${sh}</td></tr>`);
      });
      return `<div class="bd-row"><div style="font-size:0.88rem;font-weight:600">${m.label}</div><div class="bd-track">${segs}</div><div style="text-align:right;font-size:0.88rem;font-weight:700">${fmtMs(cell.median_ms)} ms</div></div>`;
    }).join("");
    tb.innerHTML = tRows.join("");
    barsEl.querySelectorAll(".bd-seg[data-tip]").forEach(el => {
      el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
      el.addEventListener("mouseleave", hideTip);
    });
  }

  U.buildResults = buildResults;
})(window.QS_UI);
