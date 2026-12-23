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
          <button class="nav-btn" data-page="study" type="button">Optimisation study</button>
          <button class="nav-btn" data-page="mlkem_ek" type="button">ML-KEM ek</button>
          <button class="nav-btn" data-page="server" type="button">Quantum-safe server</button>
        </nav>
      </div>
    </header>

    <main>
      <section id="page-dashboard" class="page active"></section>
      <section id="page-results" class="page"></section>
      <section id="page-simulation" class="page"></section>
      <section id="page-nttlab" class="page"></section>
      <section id="page-study" class="page"></section>
      <section id="page-mlkem_ek" class="page"></section>
      <section id="page-server" class="page"></section>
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
    nttlab: document.getElementById("page-nttlab"),
    study: document.getElementById("page-study"),
    mlkem_ek: document.getElementById("page-mlkem_ek"),
    server: document.getElementById("page-server")
  };

  const U = {
    DATA, root, reducedMotion, METHODS, MMAP, SIX_VERSIONS, BD_COLORS,
    fmtMs, fmtSp, cellOf, pages, showTip, hideTip,
    curPage: "dashboard",
    startCanvasLoop: () => {},
    stopCanvasLoop: () => {},
    startSimAuto: () => {},
    stopSimAuto: () => {},
    startServerLoop: () => {},
    stopServerLoop: () => {}
  };

  function setPage(id) {
    if (!pages[id]) id = "dashboard";
    U.curPage = id;
    document.querySelectorAll(".nav-btn").forEach(b => b.classList.toggle("active", b.dataset.page === id));
    Object.keys(pages).forEach(k => pages[k].classList.toggle("active", k === id));
    if (window.location.hash !== "#" + id) history.replaceState(null, "", "#" + id);
    window.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
    if (id === "simulation") {
      U.startCanvasLoop();
      if (!reducedMotion && document.getElementById("sim-auto")?.checked) U.startSimAuto();
    } else {
      U.stopSimAuto();
      U.stopCanvasLoop();
    }
    if (id === "server") {
      U.startServerLoop();
    } else {
      U.stopServerLoop();
    }
  }

  U.setPage = setPage;
  document.querySelectorAll(".nav-btn").forEach(b => b.addEventListener("click", () => setPage(b.dataset.page)));
  document.getElementById("logo-btn").addEventListener("click", () => setPage("dashboard"));
  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace("#", "");
    if (pages[h]) setPage(h);
  });

  window.QS_UI = U;
})();
