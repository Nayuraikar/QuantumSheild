(function () {
  "use strict";
  const U = window.QS_UI;
  if (!U) return;

  if (U.buildDashboard) U.buildDashboard();
  if (U.buildResults) U.buildResults();
  if (U.buildSimulation) U.buildSimulation();
  if (U.buildNttLab) U.buildNttLab();
  if (U.buildStudy) U.buildStudy();
  if (U.buildMlkemEk) U.buildMlkemEk();
  if (U.buildServer) U.buildServer();

  const h = window.location.hash.replace("#", "");
  if (U.pages[h]) U.setPage(h);
})();
