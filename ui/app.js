(function () {
  "use strict";

  const DATA = window.QS_DATA;
  const root = document.getElementById("root");
  if (!DATA || !root) return;

  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const METHODS = [
    { key: "serial", label: "Serial", short: "Serial", color: "#1c2536" },
    { key: "openmp", label: "OpenMP (best)", short: "OpenMP", color: "#2563eb" },
    { key: "cuda", label: "CUDA", short: "CUDA", color: "#0f766e" },
    { key: "mpi_1", label: "MPI (1 rank)", short: "MPI 1r", color: "#64748b" },
    { key: "mpi_cuda_1", label: "MPI+CUDA (1 rank)", short: "MPI+CUDA 1r", color: "#4338ca" },
    { key: "mpi_2", label: "MPI (2 ranks)", short: "MPI 2r", color: "#475569" },
    { key: "mpi_cuda_2", label: "MPI+CUDA (2 ranks)", short: "MPI+CUDA 2r", color: "#0369a1" },
    { key: "openacc", label: "OpenACC", short: "OpenACC", color: "#1e3a8a" }
  ];
  const MMAP = Object.fromEntries(METHODS.map(m => [m.key, m]));

  const SIX_VERSIONS = [
    { num: "001", key: "serial", name: "Serial CPU", src: "qs_matvec_ntt() · src/math/qs_matvec.c", desc: "One CPU core loops key by key, running forward NTT, 128-pair base multiply, inverse NTT, and error addition." },
    { num: "002", key: "openmp", name: "OpenMP CPU", src: "qs_matvec_ntt_openmp() · src/math/qs_matvec.c", desc: "Static OpenMP parallel loop splits independent keys across CPU threads; each thread runs the full NTT pipeline." },
    { num: "003", key: "cuda", name: "CUDA GPU", src: "qs_cuda_matvec_ntt() · cuda/runtime/matvec.cu", desc: "Packs all keys on CPU, uploads once to GPU, runs batched NTT, base-mul, INTT, and row-add kernels, then downloads." },
    { num: "004", key: "mpi_2", name: "MPI (1 & 2 Ranks)", src: "qs_matvec_ntt_mpi() · src/math/qs_matvec_mpi.c", desc: "Rank 0 scatters whole keys via MPI_Scatterv, each rank computes its slice on CPU, and MPI_Gatherv collects results." },
    { num: "005", key: "mpi_cuda_2", name: "MPI + CUDA", src: "qs_matvec_ntt_mpi_cuda() · src/math/qs_matvec_mpi_cuda.c", desc: "Each MPI rank binds to its local GPU, receives scattered keys, runs batched CUDA kernels, and gathers to Rank 0." },
    { num: "006", key: "openacc", name: "OpenACC GPU", src: "qs_matvec_openacc() · src/math/qs_matvec_openacc.c", desc: "Directive-based GPU offload: Loop 1 computes (key, row, col) products; Loop 2 sums error and partials per coefficient." }
  ];

  const BD_COLORS = {
    compute: "#1c2536",
    transfer: "#0f766e",
    h2d: "#0d9488",
    d2h: "#14b8a6",
    communication: "#64748b",
    packing: "#0369a1",
    unpacking: "#38bdf8",
    cuda_runtime: "#4338ca",
    mpi_control: "#94a3b8",
    host_allocation: "#cbd5e1",
    device_allocation: "#475569",
    free: "#e2e8f0"
  };

  const fmtMs = v => (v === undefined || v === null || Number.isNaN(v)) ? "—" : (v >= 100 ? v.toFixed(2) : v.toFixed(3));
  const fmtSp = (s, m) => (!s || !m || m <= 0) ? "—" : (s / m).toFixed(2) + "×";
  const cellOf = (k, c, m) => DATA.results[String(k)][String(c)][m];

  root.innerHTML = `
    <header class="hdr">
      <div class="hdr-in">
        <div class="brand" id="logo-btn">QuantumShield</div>
        <nav class="nav" aria-label="Primary">
          <button class="nav-btn active" data-page="dashboard" type="button">Overview</button>
          <button class="nav-btn" data-page="results" type="button">Benchmarks</button>
          <button class="nav-btn" data-page="simulation" type="button">Execution</button>
          <button class="nav-btn" data-page="nttlab" type="button">NTT Lab</button>
        </nav>
      </div>
    </header>

    <main>
      <section id="page-dashboard" class="page active"></section>
      <section id="page-results" class="page"></section>
      <section id="page-simulation" class="page"></section>
      <section id="page-nttlab" class="page"></section>
    </main>

    <div id="tip" class="tip" hidden></div>
  `;

  const tipEl = document.getElementById("tip");
  function showTip(e, html) {
    tipEl.innerHTML = html;
    tipEl.hidden = false;
    tipEl.style.left = Math.min(e.clientX + 12, window.innerWidth - 260) + "px";
    tipEl.style.top = Math.min(e.clientY + 12, window.innerHeight - 100) + "px";
  }
  function hideTip() { tipEl.hidden = true; }

  const pages = {
    dashboard: document.getElementById("page-dashboard"),
    results: document.getElementById("page-results"),
    simulation: document.getElementById("page-simulation"),
    nttlab: document.getElementById("page-nttlab")
  };
  let curPage = "dashboard";

  function setPage(id) {
    if (!pages[id]) id = "dashboard";
    curPage = id;
    document.querySelectorAll(".nav-btn").forEach(b => b.classList.toggle("active", b.dataset.page === id));
    Object.keys(pages).forEach(k => pages[k].classList.toggle("active", k === id));
    if (window.location.hash !== "#" + id) history.replaceState(null, "", "#" + id);
    window.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
    if (id === "simulation") {
      startCanvasLoop();
      if (!reducedMotion && document.getElementById("sim-auto")?.checked) startSimAuto();
    } else {
      stopSimAuto();
      stopCanvasLoop();
    }
  }

  document.querySelectorAll(".nav-btn").forEach(b => b.addEventListener("click", () => setPage(b.dataset.page)));
  document.getElementById("logo-btn").addEventListener("click", () => setPage("dashboard"));
  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace("#", "");
    if (pages[h]) setPage(h);
  });

  /* ==================== PAGE 1: OVERVIEW ==================== */
  const RACE_KEYS = ["serial", "openmp", "cuda", "mpi_2", "mpi_cuda_2", "openacc"];
  const raceState = { k: 4, count: 4096, raf: null };
  let activeSlate = 2; // CUDA default

  function waveSvg() {
    let paths = "";
    for (let i = 0; i < 14; i++) {
      const dy = (i - 7) * 5;
      const op = (0.14 + (i % 4) * 0.14).toFixed(2);
      paths += `<path d="M 0 ${110 + dy} C 280 ${40 + dy}, 460 ${175 + dy}, 720 ${105 + dy} S 1060 ${45 + dy}, 1280 ${115 + dy}" fill="none" stroke="#1c2536" stroke-opacity="${op}" stroke-width="1.4"/>`;
    }
    return `
      <svg viewBox="0 0 1280 210" xmlns="http://www.w3.org/2000/svg">
        ${paths}
        <circle cx="380" cy="108" r="26" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
        <text x="380" y="112" text-anchor="middle" font-size="11" font-weight="600" fill="#52627a">t = A·s + e</text>
        <circle cx="760" cy="102" r="22" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
        <text x="760" y="106" text-anchor="middle" font-size="10" font-weight="600" fill="#52627a">NTT</text>
      </svg>
    `;
  }

  function renderSlateDetail(idx) {
    activeSlate = idx;
    const v = SIX_VERSIONS[idx];
    const s4 = cellOf(4, 4096, "serial").median_ms;
    const c4 = cellOf(4, 4096, v.key);
    const sp = v.key === "serial" ? "1.00× baseline" : fmtSp(s4, c4.median_ms) + " speedup";
    document.querySelectorAll(".slate-row").forEach((el, i) => el.classList.toggle("active", i === idx));
    document.getElementById("slate-detail").innerHTML = `
      <div>
        <div class="bracket-tag" style="color:#7c8ea6;margin-bottom:14px">[ ${v.num} / Architecture ]</div>
        <h3 class="slate-detail-title">${v.name}</h3>
        <p class="slate-detail-desc">${v.desc}</p>
        <div class="slate-detail-meta mono">${v.src}</div>
      </div>
      <div style="border-top:1px solid #2d3a4f;padding-top:16px;margin-top:20px">
        <div style="font-size:0.74rem;color:#7c8ea6;text-transform:uppercase;letter-spacing:0.06em">k=4, 4096 keys</div>
        <div style="font-size:1.55rem;font-weight:700;margin-top:4px">${fmtMs(c4.median_ms)} ms</div>
        <div style="font-size:0.82rem;color:#b8c5d6">${sp}</div>
      </div>
    `;
  }

  function buildDashboard() {
    const s4 = cellOf(4, 4096, "serial");
    const omp4 = cellOf(4, 4096, "openmp");
    const cuda4 = cellOf(4, 4096, "cuda");
    const acc4 = cellOf(4, 4096, "openacc");

    pages.dashboard.innerHTML = `
      <div class="hero-band">
        <div class="wrap">
          <h1 class="giant-word">QUANTUMSHIELD</h1>
          <div class="hero-sub-row">
            <p class="hero-tagline">
              Parallel matrix-vector arithmetic for <span class="steel">post-quantum</span> lattice cryptography.
            </p>
            <span class="bracket-tag">[ ML-KEM · FIPS 203 ]</span>
          </div>
          <div class="hero-wave-box">${waveSvg()}</div>
          <div class="hero-footer-bar">
            <p style="margin:0;color:var(--ink-muted)">
              Batched <code>t = A&middot;s + e</code> over Z<sub>3329</sub>[X]/(X<sup>256</sup>+1) across k &isin; {2, 3, 4} and 1 to 4,096 deterministic keys.
            </p>
            <div class="hero-stat"><span>Polynomial Ring</span><strong>N = 256 &middot; q = 3329</strong></div>
            <div class="hero-stat"><span>Peak Speedup (k=4, 4096)</span><strong>${fmtSp(s4.median_ms, acc4.median_ms)} OpenACC</strong></div>
            <button class="rect-btn" id="go-res" type="button">Explore Benchmarks</button>
          </div>
        </div>
      </div>

      <div class="band">
        <div class="wrap asymm-grid">
          <div>
            <div class="bracket-tag" style="margin-bottom:14px">[ About Workload ]</div>
            <h2 class="big-statement">QuantumShield computes <code>t = A&middot;s + e</code> across 6 backends.</h2>
            <p class="body-copy">
              Replacing O(N&sup2;) schoolbook multiplication with O(N log N) Number Theoretic Transforms (NTT)
              turns independent keys into parallel CPU, MPI, and GPU workloads. Not a full ML-KEM implementation.
            </p>
          </div>
          <div>
            <p class="big-statement" style="margin-top:26px">
              Our benchmarks compare <span class="steel">throughput,</span> <span class="steel">transfer cost,</span> and scaling.
            </p>
            <button class="rect-btn" id="go-sim" type="button">Watch Execution Simulation</button>
          </div>
        </div>
      </div>

      <div class="band band-white">
        <div class="wrap">
          <div class="sec-head" style="margin-bottom:12px">
            <h2 class="big-statement" style="margin:0">Six <span class="steel">execution</span><br>strategies.</h2>
            <span class="bracket-tag">[ Click a Row ]</span>
          </div>
          <div class="slate-showcase">
            <div class="slate-left" id="slate-detail"></div>
            <div class="slate-rows" id="slate-rows">
              ${SIX_VERSIONS.map((v, i) => {
                const ms = cellOf(4, 4096, v.key).median_ms;
                return `
                  <div class="slate-row ${i === activeSlate ? "active" : ""}" data-idx="${i}">
                    <span class="slate-num">${v.num}</span>
                    <span class="slate-name">${v.name}</span>
                    <span class="slate-ms">${fmtMs(ms)} ms</span>
                  </div>
                `;
              }).join("")}
            </div>
          </div>
        </div>
      </div>

      <div class="band">
        <div class="wrap">
          <div class="sec-head">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ Speed Race ]</div>
              <h2>Six-Version Race (Slowed Illustration)</h2>
              <p class="sub">Bar completion times are proportional to recorded Kaggle median times.</p>
            </div>
            <div class="race-ctrls" style="display:flex;gap:10px;flex-wrap:wrap;align-items:center">
              <div class="seg" id="race-k"></div>
              <div class="seg" id="race-c"></div>
              <button class="rect-btn solid" style="padding:7px 16px" id="race-replay" type="button">Replay</button>
            </div>
          </div>
          <div class="race-list" id="race-list"></div>
        </div>
      </div>

      <div class="band band-white">
        <div class="wrap">
          <div class="sec-head">
            <span class="bracket-tag">[ Headline Results · k=4, 4096 keys ]</span>
            <h2 class="big-statement" style="margin:0;text-align:right">Recorded <span class="steel">Kaggle</span><br>medians at scale.</h2>
          </div>
          <div>
            ${[
              { name: "Serial CPU Baseline", tags: "[ 1 CPU Core ] [ k=4, 4096 keys ]", val: fmtMs(s4.median_ms) + " ms", sub: "1.00× baseline" },
              { name: `OpenMP Best (${omp4.threads} Threads)`, tags: "[ Shared Memory ] [ k=4, 4096 keys ]", val: fmtMs(omp4.median_ms) + " ms", sub: fmtSp(s4.median_ms, omp4.median_ms) + " speedup" },
              { name: "CUDA Single-GPU", tags: "[ Batched Kernels ] [ k=4, 4096 keys ]", val: fmtMs(cuda4.median_ms) + " ms", sub: fmtSp(s4.median_ms, cuda4.median_ms) + " speedup" },
              { name: "OpenACC Offload", tags: "[ Directive GPU ] [ k=4, 4096 keys ]", val: fmtMs(acc4.median_ms) + " ms", sub: fmtSp(s4.median_ms, acc4.median_ms) + " speedup" }
            ].map(r => `
              <div class="preview-row">
                <div>
                  <div class="preview-tags mono">${r.tags}</div>
                  <div class="preview-title">&bull; ${r.name}</div>
                </div>
                <div class="sub" style="margin:0">${r.sub}</div>
                <div class="preview-num">${r.val}</div>
              </div>
            `).join("")}
          </div>
        </div>
      </div>
    `;

    document.getElementById("go-res").addEventListener("click", () => setPage("results"));
    document.getElementById("go-sim").addEventListener("click", () => setPage("simulation"));
    document.querySelectorAll(".slate-row").forEach(row => {
      row.addEventListener("click", () => renderSlateDetail(Number(row.dataset.idx)));
    });
    renderSlateDetail(activeSlate);

    const rk = document.getElementById("race-k");
    DATA.ks.forEach(k => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = k === raceState.k ? "active" : "";
      b.textContent = "k=" + k;
      b.addEventListener("click", () => {
        raceState.k = k;
        rk.querySelectorAll("button").forEach((el, i) => el.classList.toggle("active", DATA.ks[i] === k));
        runRace();
      });
      rk.appendChild(b);
    });

    const rc = document.getElementById("race-c");
    DATA.key_counts.forEach(c => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = c === raceState.count ? "active" : "";
      b.textContent = String(c);
      b.addEventListener("click", () => {
        raceState.count = c;
        rc.querySelectorAll("button").forEach((el, i) => el.classList.toggle("active", DATA.key_counts[i] === c));
        runRace();
      });
      rc.appendChild(b);
    });

    document.getElementById("race-replay").addEventListener("click", runRace);
    runRace();
  }

  function runRace() {
    if (raceState.raf) cancelAnimationFrame(raceState.raf);
    const list = document.getElementById("race-list");
    const serialMs = cellOf(raceState.k, raceState.count, "serial").median_ms;
    const rows = RACE_KEYS.map(key => {
      const m = MMAP[key], c = cellOf(raceState.k, raceState.count, key);
      const lbl = key === "openmp" ? `OpenMP (${c.threads} th)` : m.label;
      return { key, lbl, color: m.color, ms: c.median_ms, sp: fmtSp(serialMs, c.median_ms) };
    });
    const maxMs = Math.max(...rows.map(r => r.ms));
    const totalAnim = reducedMotion ? 0 : 4600;

    list.innerHTML = rows.map((r, i) => `
      <div class="race-row">
        <div class="race-lbl"><span class="dot" style="background:${r.color}"></span>${r.lbl}</div>
        <div class="race-track"><div class="race-bar" id="rb-${i}" style="background:${r.color};width:${reducedMotion ? 100 : 0}%"></div></div>
        <div class="race-val">${fmtMs(r.ms)} ms<small>${r.key === "serial" ? "baseline" : r.sp + " vs serial"}</small></div>
      </div>
    `).join("");

    if (reducedMotion || totalAnim === 0) return;

    const start = performance.now();
    function step(now) {
      const elapsed = now - start;
      let active = false;
      rows.forEach((r, i) => {
        const dur = Math.max(90, totalAnim * (r.ms / maxMs));
        const pct = Math.min(1, elapsed / dur);
        const bar = document.getElementById(`rb-${i}`);
        if (bar) bar.style.width = (pct * 100).toFixed(1) + "%";
        if (pct < 1) active = true;
      });
      raceState.raf = active ? requestAnimationFrame(step) : null;
    }
    raceState.raf = requestAnimationFrame(step);
  }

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
      if (e.target.checked && curPage === "simulation" && !reducedMotion) startSimAuto();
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

  /* ==================== PAGE 4: NTT LAB (EXACT src/math PORT) ==================== */
  const QS_N = 256, QS_Q = 3329;
  const modRed = v => { const r = v % QS_Q; return r < 0 ? r + QS_Q : r; };
  const modAdd = (a, b) => modRed(modRed(a) + modRed(b));
  const modSub = (a, b) => modRed(modRed(a) - modRed(b));
  const modMul = (a, b) => modRed(modRed(a) * modRed(b));

  function bitRev7(val) {
    let r = 0, v = val;
    for (let b = 0; b < 7; b++) { r = (r << 1) | (v & 1); v >>= 1; }
    return r;
  }
  function modPow(base, exp) {
    let res = 1, f = modRed(base), e = exp;
    while (e > 0) {
      if (e & 1) res = modMul(res, f);
      f = modMul(f, f);
      e >>= 1;
    }
    return res;
  }
  const nttTwiddle = idx => modPow(17, bitRev7(idx));
  const nttGamma = idx => modPow(17, 2 * bitRev7(idx) + 1);

  function computeNttTrace(polyA, polyB) {
    const a0 = polyA.map(modRed), b0 = polyB.map(modRed);
    const stages = [{ name: "Input (mod 3329)", a: a0.slice(), b: b0.slice(), butterflies: [], kind: "input" }];

    let curA = a0.slice(), curB = b0.slice(), ti = 1;
    for (let len = QS_N / 2; len >= 2; len >>= 1) {
      const bfs = [];
      for (let start = 0; start < QS_N; start += 2 * len) {
        const zeta = nttTwiddle(ti++);
        for (let off = 0; off < len; off++) {
          const lo = start + off, hi = lo + len;
          const uvA = curA[hi], pA = modMul(zeta, uvA), lvA = curA[lo];
          const nLoA = modAdd(lvA, pA), nHiA = modSub(lvA, pA);
          const pB = modMul(zeta, curB[hi]), lvB = curB[lo];
          curA[lo] = nLoA; curA[hi] = nHiA;
          curB[lo] = modAdd(lvB, pB); curB[hi] = modSub(lvB, pB);
          bfs.push({ lo, hi, zeta, inLo: lvA, inHi: uvA, outLo: nLoA, outHi: nHiA, prod: pA });
        }
      }
      stages.push({ name: `Forward NTT · len=${len}`, a: curA.slice(), b: curB.slice(), butterflies: bfs, kind: "fwd", len });
    }

    // Base multiply
    const prod = new Array(QS_N);
    const basePairs = [];
    for (let i = 0; i < QS_N / 2; i++) {
      const c = 2 * i, g = nttGamma(i);
      const a_0 = curA[c], a_1 = curA[c + 1], b_0 = curB[c], b_1 = curB[c + 1];
      prod[c] = modAdd(modMul(a_0, b_0), modMul(modMul(a_1, b_1), g));
      prod[c + 1] = modAdd(modMul(a_0, b_1), modMul(a_1, b_0));
      basePairs.push({ lo: c, hi: c + 1, zeta: g, inLo: a_0, inHi: a_1, bLo: b_0, bHi: b_1, outLo: prod[c], outHi: prod[c + 1] });
    }
    stages.push({ name: "Base Multiply (128 pairs)", a: prod.slice(), b: null, butterflies: basePairs, kind: "basemul" });

    // Inverse NTT
    let curP = prod.slice(), invTi = 127;
    for (let len = 2; len <= QS_N / 2; len <<= 1) {
      const bfs = [];
      for (let start = 0; start < QS_N; start += 2 * len) {
        const zeta = nttTwiddle(invTi--);
        for (let off = 0; off < len; off++) {
          const lo = start + off, hi = lo + len;
          const lv = curP[lo], uv = curP[hi];
          curP[lo] = modAdd(lv, uv);
          curP[hi] = modMul(zeta, modSub(uv, lv));
          bfs.push({ lo, hi, zeta, inLo: lv, inHi: uv, diff: modSub(uv, lv), outLo: curP[lo], outHi: curP[hi] });
        }
      }
      stages.push({ name: `Inverse NTT · len=${len}`, a: curP.slice(), b: null, butterflies: bfs, kind: "inv", len });
    }

    // Scale by 3303
    const nttOut = curP.map(x => modMul(x, 3303));
    // Schoolbook negacyclic multiplication
    const accum = new Array(QS_N).fill(0);
    for (let i = 0; i < QS_N; i++) {
      const ai = a0[i];
      for (let j = 0; j < QS_N; j++) {
        const deg = i + j;
        const p = ai * b0[j];
        if (deg < QS_N) accum[deg] += p;
        else accum[deg - QS_N] -= p;
      }
    }
    const schoolOut = accum.map(modRed);
    let mismatches = 0;
    for (let i = 0; i < QS_N; i++) if (nttOut[i] !== schoolOut[i]) mismatches++;

    stages.push({ name: "Scale ×3303 & Compare", a: nttOut, b: schoolOut, butterflies: [], kind: "final", mismatches });
    return stages;
  }

  const nttState = {
    a: Array.from({ length: QS_N }, (_, i) => (i * 17 + 3) % QS_Q),
    b: Array.from({ length: QS_N }, (_, i) => (i * 29 + 11) % QS_Q),
    step: 0,
    bfIdx: 0,
    stages: null
  };

  function parsePolyInput(str) {
    const parts = str.trim().split(/[\s,]+/).filter(Boolean).map(Number);
    const out = new Array(QS_N).fill(0);
    for (let i = 0; i < Math.min(QS_N, parts.length); i++) {
      out[i] = Number.isFinite(parts[i]) ? modRed(Math.trunc(parts[i])) : 0;
    }
    return out;
  }

  function buildNttLab() {
    nttState.stages = computeNttTrace(nttState.a, nttState.b);
    pages.nttlab.innerHTML = `
      <div class="band">
        <div class="wrap">
          <div class="sec-head" style="margin-bottom:18px">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ NTT Lab · q=3329, n=256 ]</div>
              <h2 class="big-statement" style="margin:0">Step-by-Step <span class="steel">Butterfly</span> &amp; Schoolbook Check</h2>
              <p class="sub"><strong>computed in your browser, not the benchmarked C code</strong> — exact JS port of <code>src/ntt/qs_ntt.c</code> and <code>src/math/qs_matvec.c</code>.</p>
            </div>
            <div style="display:flex;gap:10px;flex-wrap:wrap">
              <button class="rect-btn" id="ntt-rand" type="button">Randomise A &amp; B</button>
              <button class="rect-btn" id="ntt-apply" type="button">Apply Edits</button>
            </div>
          </div>

          <div class="ntt-inputs">
            <div>
              <label class="filter-lbl" for="ntt-in-a">Polynomial A (256 coeffs, mod 3329)</label>
              <textarea id="ntt-in-a" class="ntt-textarea"></textarea>
            </div>
            <div>
              <label class="filter-lbl" for="ntt-in-b">Polynomial B (256 coeffs, mod 3329)</label>
              <textarea id="ntt-in-b" class="ntt-textarea"></textarea>
            </div>
          </div>

          <div class="sim-controls" style="margin-bottom:18px;padding:12px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)">
            <div class="sim-grp">
              <button class="rect-btn" style="padding:6px 14px" id="ntt-prev" type="button">&larr; Prev Layer</button>
              <button class="rect-btn solid" style="padding:6px 14px" id="ntt-next" type="button">Next Layer &rarr;</button>
              <select id="ntt-layer-sel"></select>
            </div>
            <div id="ntt-compare-badge"></div>
          </div>

          <div class="h2h-grid">
            <div>
              <div style="display:flex;justify-content:space-between;align-items:baseline">
                <strong id="ntt-layer-title"></strong>
                <span class="sub" style="margin:0">Click any highlighted cell to inspect butterfly</span>
              </div>
              <div class="coeff-grid" id="ntt-grid"></div>
            </div>
            <div class="sim-side" style="background:var(--surface)">
              <div class="bracket-tag" style="margin-bottom:8px">[ Butterfly &amp; Complexity ]</div>
              <div id="ntt-bf-detail"></div>
              <div style="margin-top:18px;padding-top:14px;border-top:1px solid var(--line)">
                <div class="rec-row"><span>NTT Complexity</span><span class="mono">O(N log N) = 7 × 128 = 896 ops</span></div>
                <div class="rec-row"><span>Schoolbook</span><span class="mono">O(N²) = 256² = 65,536 ops</span></div>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;

    document.getElementById("ntt-in-a").value = nttState.a.join(", ");
    document.getElementById("ntt-in-b").value = nttState.b.join(", ");

    const sel = document.getElementById("ntt-layer-sel");
    nttState.stages.forEach((st, i) => {
      const o = document.createElement("option");
      o.value = String(i);
      o.textContent = `${i}. ${st.name}`;
      sel.appendChild(o);
    });
    sel.addEventListener("change", () => { nttState.step = Number(sel.value); nttState.bfIdx = 0; renderNttLab(); });

    document.getElementById("ntt-prev").addEventListener("click", () => {
      nttState.step = (nttState.step + nttState.stages.length - 1) % nttState.stages.length;
      nttState.bfIdx = 0;
      sel.value = String(nttState.step);
      renderNttLab();
    });
    document.getElementById("ntt-next").addEventListener("click", () => {
      nttState.step = (nttState.step + 1) % nttState.stages.length;
      nttState.bfIdx = 0;
      sel.value = String(nttState.step);
      renderNttLab();
    });
    document.getElementById("ntt-rand").addEventListener("click", () => {
      nttState.a = Array.from({ length: QS_N }, () => Math.floor(Math.random() * QS_Q));
      nttState.b = Array.from({ length: QS_N }, () => Math.floor(Math.random() * QS_Q));
      document.getElementById("ntt-in-a").value = nttState.a.join(", ");
      document.getElementById("ntt-in-b").value = nttState.b.join(", ");
      nttState.stages = computeNttTrace(nttState.a, nttState.b);
      renderNttLab();
    });
    document.getElementById("ntt-apply").addEventListener("click", () => {
      nttState.a = parsePolyInput(document.getElementById("ntt-in-a").value);
      nttState.b = parsePolyInput(document.getElementById("ntt-in-b").value);
      nttState.stages = computeNttTrace(nttState.a, nttState.b);
      renderNttLab();
    });

    renderNttLab();
  }

  function nttStageExplain(st, ok, finalSt) {
    if (st.kind === "input") {
      return `<strong>What happens here:</strong> In <code>t = A·s + e</code>, each matrix entry is a 256-coefficient polynomial modulo 3329. Multiplying A(X)·B(X) directly (Schoolbook) takes 256×256 = 65,536 multiply-adds. Click <strong>Next Layer</strong> to transform A and B into NTT domain.`;
    }
    if (st.kind === "fwd") {
      return `<strong>Forward NTT (stride len=${st.len}):</strong> Splits the 256 coefficients into blocks of ${2 * st.len}, pairing index <code>lo</code> with <code>hi = lo + ${st.len}</code>. Each butterfly mixes them using twiddle <code>ζ</code> (a root of unity mod 3329) so polynomial multiplication becomes simple pair-wise multiplication.`;
    }
    if (st.kind === "basemul") {
      return `<strong>Base Multiply (128 quadratic pairs):</strong> Because <code>X²⁵⁶ + 1</code> splits into 128 degree-2 factors <code>(X² − γᵢ)</code> mod 3329, we multiply each pair <code>(a₀ + a₁X)·(b₀ + b₁X) mod (X² − γᵢ)</code> independently—only 128 pair products instead of 65,536 cross-terms.`;
    }
    if (st.kind === "inv") {
      return `<strong>Inverse NTT (stride len=${st.len}):</strong> Reverses the Forward NTT butterflies (Gentleman–Sande), merging pairs back from NTT evaluations toward standard polynomial coefficients.`;
    }
    return `<strong>Final Scaling (× 3303) &amp; Verification:</strong> 7 inverse butterfly layers scale the result by 128. Multiplying every coefficient by <code>3303 ≡ 128⁻¹ (mod 3329)</code> normalizes it. Compared against O(N²) Schoolbook multiplication: <strong>${ok ? "all 256 coefficients match" : finalSt.mismatches + " mismatches"}</strong>.`;
  }

  function renderNttLab() {
    const st = nttState.stages[nttState.step];
    const finalSt = nttState.stages[nttState.stages.length - 1];
    const ok = finalSt.mismatches === 0;
    document.getElementById("ntt-compare-badge").innerHTML =
      `<span class="match-badge ${ok ? "ok" : "err"}">${ok ? "MATCH: NTT == Schoolbook (256/256)" : `MISMATCH (${finalSt.mismatches} diffs)`}</span>`;

    document.getElementById("ntt-layer-title").textContent = `${nttState.step}. ${st.name}`;
    const bf = st.butterflies.length ? st.butterflies[Math.min(nttState.bfIdx, st.butterflies.length - 1)] : null;

    const grid = document.getElementById("ntt-grid");
    grid.innerHTML = st.a.map((val, i) => {
      const cls = bf ? (i === bf.lo ? "bf-low" : i === bf.hi ? "bf-high" : "") : "";
      return `<div class="coeff-cell ${cls}" data-ci="${i}" title="idx ${i}: ${val}">${val}</div>`;
    }).join("");

    grid.querySelectorAll(".coeff-cell").forEach(el => {
      el.addEventListener("click", () => {
        if (!st.butterflies.length) return;
        const ci = Number(el.dataset.ci);
        const found = st.butterflies.findIndex(b => b.lo === ci || b.hi === ci);
        if (found >= 0) { nttState.bfIdx = found; renderNttLab(); }
      });
    });

    const bfEl = document.getElementById("ntt-bf-detail");
    const explainHtml = `<p class="sub" style="margin:0 0 14px 0;color:var(--ink)">${nttStageExplain(st, ok, finalSt)}</p>`;

    if (!bf) {
      if (st.kind === "final") {
        const preview = [0, 1, 2, 3].map(i =>
          `<div class="rec-row"><span>coeff[${i}]</span><span class="mono">NTT ${st.a[i]} = School ${st.b[i]}</span></div>`
        ).join("");
        bfEl.innerHTML = explainHtml +
          `<div class="rec-row main"><span>Schoolbook Check</span><span>${ok ? "256/256 Match" : finalSt.mismatches + " diffs"}</span></div>` +
          preview;
      } else {
        bfEl.innerHTML = explainHtml;
      }
    } else {
      let mathSteps = "";
      if (st.kind === "fwd") {
        mathSteps = `
          <div class="rec-row"><span>1. Twiddle × hi</span><span class="mono">${bf.zeta}×${bf.inHi} ≡ ${bf.prod}</span></div>
          <div class="rec-row"><span>2. lo' = lo + prod</span><span class="mono">(${bf.inLo}+${bf.prod}) mod 3329 = <b>${bf.outLo}</b></span></div>
          <div class="rec-row"><span>3. hi' = lo − prod</span><span class="mono">(${bf.inLo}−${bf.prod}) mod 3329 = <b>${bf.outHi}</b></span></div>
        `;
      } else if (st.kind === "basemul") {
        mathSteps = `
          <div class="rec-row"><span>A pair (a₀, a₁)</span><span class="mono">(${bf.inLo}, ${bf.inHi})</span></div>
          <div class="rec-row"><span>B pair (b₀, b₁)</span><span class="mono">(${bf.bLo}, ${bf.bHi})</span></div>
          <div class="rec-row"><span>c₀ = a₀b₀ + a₁b₁·γ</span><span class="mono"><b>${bf.outLo}</b> (γ=${bf.zeta})</span></div>
          <div class="rec-row"><span>c₁ = a₀b₁ + a₁b₀</span><span class="mono"><b>${bf.outHi}</b></span></div>
        `;
      } else {
        mathSteps = `
          <div class="rec-row"><span>1. lo' = lo + hi</span><span class="mono">(${bf.inLo}+${bf.inHi}) mod 3329 = <b>${bf.outLo}</b></span></div>
          <div class="rec-row"><span>2. hi' = ζ·(hi − lo)</span><span class="mono">${bf.zeta}×${bf.diff} ≡ <b>${bf.outHi}</b></span></div>
        `;
      }

      bfEl.innerHTML = explainHtml + `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
          <span class="mono" style="font-size:0.78rem;font-weight:700">Pair #${nttState.bfIdx + 1} / ${st.butterflies.length} · (${bf.lo}, ${bf.hi})</span>
          <div style="display:flex;gap:6px">
            <button class="rect-btn" style="padding:3px 9px;font-size:0.75rem" id="bf-prev" type="button">&larr;</button>
            <button class="rect-btn" style="padding:3px 9px;font-size:0.75rem" id="bf-next" type="button">&rarr;</button>
          </div>
        </div>
        ${mathSteps}
      `;
      document.getElementById("bf-prev").addEventListener("click", () => {
        nttState.bfIdx = (nttState.bfIdx + st.butterflies.length - 1) % st.butterflies.length;
        renderNttLab();
      });
      document.getElementById("bf-next").addEventListener("click", () => {
        nttState.bfIdx = (nttState.bfIdx + 1) % st.butterflies.length;
        renderNttLab();
      });
    }
  }

  buildDashboard();
  buildResults();
  buildSimulation();
  buildNttLab();
  const h = window.location.hash.replace("#", "");
  if (pages[h]) setPage(h);
})();
