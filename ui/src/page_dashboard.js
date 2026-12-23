(function (U) {
  "use strict";
  const { DATA, reducedMotion, METHODS, MMAP, SIX_VERSIONS, BD_COLORS, fmtMs, fmtSp, cellOf, pages, setPage, showTip, hideTip } = U;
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
              turns independent keys into parallel CPU, MPI, and GPU workloads. Includes FIPS 203 ML-KEM public key (<code>ek</code>) generation; not a full ML-KEM encapsulation/decapsulation implementation.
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

  U.buildDashboard = buildDashboard;
})(window.QS_UI);
