(function (U) {
  "use strict";
  const { DATA, reducedMotion, METHODS, MMAP, SIX_VERSIONS, BD_COLORS, fmtMs, fmtSp, cellOf, pages, setPage, showTip, hideTip } = U;
  /* ==================== PAGE 5: OPTIMISATION STUDY ==================== */
  function buildStudy() {
    const page = pages.study;
    const S = window.QS_STUDY_DATA;
    if (!page || !S) {
      if (page) page.innerHTML = `<div class="band"><div class="wrap"><p class="sub">Study data (study_data.js) not loaded.</p></div></div>`;
      return;
    }

    const state = { k: 4, count: 4096 };
    page.innerHTML = `
      <div class="band band-white">
        <div class="wrap">
          <div class="sec-head">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ CUDA Optimisation Study ]</div>
              <h2>Mappings, Reductions &amp; GPU Matrix Generation</h2>
              <p class="sub">${S.meta.gpu_model} (CC ${S.meta.compute_capability}) &middot; ${S.meta.cpu_model} (${S.meta.logical_cores} cores) &middot; ${S.meta.warmups} warm-ups, ${S.meta.repeats} repeats &middot; rev <span class="mono">${S.meta.revision}</span></p>
            </div>
            <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
              <label class="sub" style="margin:0">k:</label>
              <select id="study-k"><option value="2">k = 2</option><option value="3">k = 3</option><option value="4" selected>k = 4</option></select>
              <label class="sub" style="margin:0">Keys:</label>
              <select id="study-keys">
                <option value="1">1</option><option value="16">16</option><option value="64">64</option>
                <option value="256">256</option><option value="1024">1024</option><option value="4096" selected>4096</option>
              </select>
            </div>
          </div>

          <div class="chart-panel" style="margin-bottom:20px">
            <div class="bracket-tag" style="margin-bottom:8px">[ Methodological Notes ]</div>
            <ul style="margin:0;padding-left:18px;line-height:1.55;font-size:0.9rem">
              <li><b>Forward NTT count:</b> <span class="mono">per_key</span> does <b>k&sup2; + k</b> forward NTTs per key; <span class="mono">per_poly</span>, <span class="mono">per_butterfly_smem</span>, and <span class="mono">baseline</span> do <b>2k&sup2;</b>.</li>
              <li><b>Unmeasured gap:</b> In <span class="mono">matvec_std</span> (<span class="mono">per_butterfly_smem</span>, k=4, 4096 keys), <span class="mono">generation + transfer + compute</span> is ~30 ms lower than <span class="mono">end_to_end</span>; host packing and unpacking is the likely, unmeasured, cause of the gap.</li>
              <li><b>Inferred slowdown:</b> Why <span class="mono">per_poly</span> slows down (182 ms at k=3, 332 ms at k=4, 4096 keys) is inferred from its 512-byte-strided global-memory accesses and 2k&sup2; forward NTTs, not profiled.</li>
              <li><b>Reductions:</b> Montgomery is not faster in every case (e.g. <span class="mono">matvec_std</span> <span class="mono">per_butterfly_smem</span> at k=2, 4096 keys: <span class="mono">mod_q</span> compute 4.514 ms vs <span class="mono">montgomery</span> 6.269 ms).</li>
              <li><b>Comparability:</b> Study <span class="mono">end_to_end</span> includes host input generation in <span class="mono">matvec_std</span>, so do not compare it with <span class="mono">final_results/</span>. The two study workloads (<span class="mono">matvec_std</span> vs <span class="mono">ntt_domain_gen</span>) are not comparable either.</li>
            </ul>
          </div>
        </div>
      </div>

      <div class="band">
        <div class="wrap">
          <div class="sec-head" style="margin-bottom:14px">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ Workload 1: matvec_std (t = A&middot;s + e) ]</div>
              <h2>Stage 1 &amp; 2: Compute vs End-to-End (Median ms)</h2>
            </div>
          </div>
          <div class="h2h-grid" style="margin-bottom:18px">
            <div class="chart-panel">
              <h3 style="margin:0 0 10px 0;font-size:0.95rem">GPU Compute Time (ms)</h3>
              <div id="study-s1-comp-bars"></div>
            </div>
            <div class="chart-panel">
              <h3 style="margin:0 0 10px 0;font-size:0.95rem">End-to-End Time (ms, includes CPU generation)</h3>
              <div id="study-s1-e2e-bars"></div>
            </div>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead><tr><th>Mapping</th><th>Reduction</th><th class="num">Generation (CPU, ms)</th><th class="num">Transfer (ms)</th><th class="num">Compute (GPU, ms)</th><th class="num">End-to-End (ms)</th><th class="num">Compute P95 (ms)</th></tr></thead>
              <tbody id="study-s1-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="band band-white">
        <div class="wrap">
          <div class="sec-head" style="margin-bottom:14px">
            <div>
              <div class="bracket-tag" style="margin-bottom:6px">[ Workload 2: ntt_domain_gen (SampleNTT + A&compfn;s + e) ]</div>
              <h2>Stage 3: GPU Matrix Generation, Compute &amp; End-to-End (Median ms)</h2>
            </div>
          </div>
          <div class="h2h-grid" style="margin-bottom:18px">
            <div class="chart-panel">
              <h3 style="margin:0 0 10px 0;font-size:0.95rem">GPU Compute Time (ms, NTT(s), NTT(e), A&compfn;s+e)</h3>
              <div id="study-s3-comp-bars"></div>
            </div>
            <div class="chart-panel">
              <h3 style="margin:0 0 10px 0;font-size:0.95rem">End-to-End Time (ms, includes GPU SampleNTT)</h3>
              <div id="study-s3-e2e-bars"></div>
            </div>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead><tr><th>Mapping</th><th>Reduction</th><th class="num">Generation (GPU, ms)</th><th class="num">Transfer (ms)</th><th class="num">Compute (GPU, ms)</th><th class="num">End-to-End (ms)</th><th class="num">Compute P95 (ms)</th></tr></thead>
              <tbody id="study-s3-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    `;

    function renderBars(elId, entries, field) {
      const el = document.getElementById(elId);
      const maxV = Math.max(1e-6, ...entries.map(e => e[field]));
      el.innerHTML = entries.map(e => {
        const pct = Math.max(2, (e[field] / maxV) * 100);
        return `<div style="margin-bottom:7px">
          <div style="display:flex;justify-content:space-between;font-size:0.8rem">
            <span class="mono">${e.mapping} &middot; ${e.reduction}</span>
            <span class="mono"><b>${fmtMs(e[field])} ms</b></span>
          </div>
          <div style="height:8px;background:#e2e8f0;border-radius:4px;overflow:hidden">
            <div style="height:100%;width:${pct.toFixed(1)}%;background:${field === "compute_ms" ? "#1c2536" : "#0f766e"}"></div>
          </div>
        </div>`;
      }).join("");
    }

    function render() {
      const s1Map = S.workloads.matvec_std[String(state.k)][String(state.count)];
      const s3Map = S.workloads.ntt_domain_gen[String(state.k)][String(state.count)];
      const s1List = Object.values(s1Map);
      const s3List = Object.values(s3Map);

      renderBars("study-s1-comp-bars", s1List, "compute_ms");
      renderBars("study-s1-e2e-bars", s1List, "end_to_end_ms");
      document.getElementById("study-s1-tbody").innerHTML = s1List.map(e => `
        <tr>
          <td class="mono">${e.mapping}</td>
          <td class="mono">${e.reduction}</td>
          <td class="num mono">${fmtMs(e.generation_ms)}</td>
          <td class="num mono">${fmtMs(e.transfer_ms)}</td>
          <td class="num mono"><b>${fmtMs(e.compute_ms)}</b></td>
          <td class="num mono"><b>${fmtMs(e.end_to_end_ms)}</b></td>
          <td class="num mono">${fmtMs(e.compute_p95_ms)}</td>
        </tr>`).join("");

      renderBars("study-s3-comp-bars", s3List, "compute_ms");
      renderBars("study-s3-e2e-bars", s3List, "end_to_end_ms");
      document.getElementById("study-s3-tbody").innerHTML = s3List.map(e => `
        <tr>
          <td class="mono">${e.mapping}</td>
          <td class="mono">${e.reduction}</td>
          <td class="num mono">${fmtMs(e.generation_ms)}</td>
          <td class="num mono">${fmtMs(e.transfer_ms)}</td>
          <td class="num mono"><b>${fmtMs(e.compute_ms)}</b></td>
          <td class="num mono"><b>${fmtMs(e.end_to_end_ms)}</b></td>
          <td class="num mono">${fmtMs(e.compute_p95_ms)}</td>
        </tr>`).join("");
    }

    document.getElementById("study-k").addEventListener("change", e => {
      state.k = Number(e.target.value);
      render();
    });
    document.getElementById("study-keys").addEventListener("change", e => {
      state.count = Number(e.target.value);
      render();
    });
    render();
  }

  U.buildStudy = buildStudy;
})(window.QS_UI);
