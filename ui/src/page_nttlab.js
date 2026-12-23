(function (U) {
  "use strict";
  const { DATA, reducedMotion, METHODS, MMAP, SIX_VERSIONS, BD_COLORS, fmtMs, fmtSp, cellOf, pages, setPage, showTip, hideTip } = U;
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

  U.buildNttLab = buildNttLab;
})(window.QS_UI);
