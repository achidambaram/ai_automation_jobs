// ============================================================
// AI Exposure Index — Frontend Application
// ============================================================

const API = "";
const DEBOUNCE_MS = 250;

// Data range for the z-scored exposure values
const EXPOSURE_MIN = -2.7;
const EXPOSURE_MAX = 1.6;

// State
let allRankings = [];
let displayedRankings = [];
let rankingsPage = 0;
let rankingsPerPage = 25;
let rankingsOrder = "most"; // "most" | "least"
let rankingsFilter = "";
let autocompleteIndex = -1;

// ============================================================
// Helpers
// ============================================================

function debounce(fn, ms) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

function normalizeExposure(val) {
  return Math.max(0, Math.min(1, (val - EXPOSURE_MIN) / (EXPOSURE_MAX - EXPOSURE_MIN)));
}

function exposureColor(normalized) {
  if (normalized > 0.66) return "#ef4444";
  if (normalized > 0.45) return "#f59e0b";
  return "#10b981";
}

function exposureLabel(val) {
  if (val > 1.0) return "Very High";
  if (val > 0.5) return "High";
  if (val > -0.5) return "Moderate";
  if (val > -1.0) return "Low";
  return "Very Low";
}

function formatFeatureName(raw) {
  return raw
    .replace(/__IMxLV$/, " (Imp x Lvl)")
    .replace(/__IM$/, " (Importance)")
    .replace(/__LV$/, " (Level)")
    .replace(/_/g, " ");
}

function percentileOf(val) {
  if (!allRankings.length) return "—";
  const sorted = [...allRankings].sort(
    (a, b) => a.aioe_target - b.aioe_target
  );
  const idx = sorted.findIndex((r) => r.aioe_target >= val);
  if (idx === -1) return "99th";
  const pct = Math.round((idx / sorted.length) * 100);
  return pct + ordinalSuffix(pct);
}

function ordinalSuffix(n) {
  const s = ["th", "st", "nd", "rd"];
  const v = n % 100;
  return s[(v - 20) % 10] || s[v] || s[0];
}

// ============================================================
// DOM References
// ============================================================

const $searchInput = document.getElementById("search-input");
const $searchSpinner = document.getElementById("search-spinner");
const $dropdown = document.getElementById("autocomplete-dropdown");
const $resultsSection = document.getElementById("results-section");
const $resultTitle = document.getElementById("result-title");
const $resultSoc = document.getElementById("result-soc");
const $matchScore = document.getElementById("match-score");
const $gaugeFill = document.getElementById("gauge-fill");
const $gaugeNeedle = document.getElementById("gauge-needle");
const $gaugeValue = document.getElementById("gauge-value");
const $statActual = document.getElementById("stat-actual");
const $statWeighted = document.getElementById("stat-weighted");
const $statPercentile = document.getElementById("stat-percentile");
const $contributorsList = document.getElementById("contributors-list");
const $rankingsBody = document.getElementById("rankings-body");
const $loadMore = document.getElementById("load-more-btn");
const $rankingFilter = document.getElementById("ranking-filter");
const $metricsGrid = document.getElementById("metrics-grid");

// ============================================================
// Search & Autocomplete
// ============================================================

async function fetchOccupations(query) {
  const res = await fetch(
    `${API}/occupations?query=${encodeURIComponent(query)}&limit=8`
  );
  if (!res.ok) return [];
  const data = await res.json();
  return data.results || [];
}

function renderDropdown(items) {
  if (!items.length) {
    $dropdown.classList.remove("open");
    return;
  }
  $dropdown.innerHTML = items
    .map(
      (item, i) => `
    <div class="autocomplete-item" data-index="${i}" data-query="${item.occupation_title}">
      <span class="occ-title">${item.occupation_title}</span>
      <span class="occ-soc">${item.soc_code}</span>
    </div>`
    )
    .join("");
  $dropdown.classList.add("open");
  autocompleteIndex = -1;
}

const debouncedSearch = debounce(async (query) => {
  if (query.length < 2) {
    $dropdown.classList.remove("open");
    $searchSpinner.classList.remove("active");
    return;
  }
  $searchSpinner.classList.add("active");
  const items = await fetchOccupations(query);
  $searchSpinner.classList.remove("active");
  renderDropdown(items);
}, DEBOUNCE_MS);

$searchInput.addEventListener("input", (e) => {
  debouncedSearch(e.target.value.trim());
});

$searchInput.addEventListener("keydown", (e) => {
  const items = $dropdown.querySelectorAll(".autocomplete-item");
  if (!items.length) return;

  if (e.key === "ArrowDown") {
    e.preventDefault();
    autocompleteIndex = Math.min(autocompleteIndex + 1, items.length - 1);
    items.forEach((el, i) =>
      el.classList.toggle("active", i === autocompleteIndex)
    );
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    autocompleteIndex = Math.max(autocompleteIndex - 1, 0);
    items.forEach((el, i) =>
      el.classList.toggle("active", i === autocompleteIndex)
    );
  } else if (e.key === "Enter") {
    e.preventDefault();
    if (autocompleteIndex >= 0 && items[autocompleteIndex]) {
      selectOccupation(items[autocompleteIndex].dataset.query);
    } else if ($searchInput.value.trim().length >= 2) {
      selectOccupation($searchInput.value.trim());
    }
  } else if (e.key === "Escape") {
    $dropdown.classList.remove("open");
  }
});

$dropdown.addEventListener("click", (e) => {
  const item = e.target.closest(".autocomplete-item");
  if (item) selectOccupation(item.dataset.query);
});

document.addEventListener("click", (e) => {
  if (!e.target.closest(".search-wrapper")) {
    $dropdown.classList.remove("open");
  }
});

// ============================================================
// Prediction
// ============================================================

async function selectOccupation(query) {
  $dropdown.classList.remove("open");
  $searchInput.value = query;
  $searchSpinner.classList.add("active");

  try {
    const res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 10 }),
    });
    if (!res.ok) throw new Error("Prediction failed");
    const data = await res.json();
    renderPrediction(data);
  } catch (err) {
    console.error(err);
    $searchSpinner.classList.remove("active");
  }
}

function renderPrediction(data) {
  $searchSpinner.classList.remove("active");
  $resultsSection.classList.add("visible");
  $resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });

  // Header
  $resultTitle.textContent = data.occupation_title;
  $resultSoc.textContent = `SOC ${data.soc_code}`;
  const matchPct = Math.round((data.matched_query?.score || 1) * 100);
  $matchScore.textContent =
    matchPct < 100 ? `${matchPct}% match` : "Exact match";

  // Gauge
  const norm = normalizeExposure(data.predicted_exposure);
  const arcLength = 251.2;
  const offset = arcLength * (1 - norm);

  $gaugeFill.style.transition = "stroke-dashoffset 1s cubic-bezier(.22,1,.36,1)";
  $gaugeFill.style.strokeDashoffset = offset;

  // Needle: rotate from -90 (left) to +90 (right)
  const angle = -90 + norm * 180;
  $gaugeNeedle.style.transition = "transform 1s cubic-bezier(.22,1,.36,1)";
  $gaugeNeedle.setAttribute("transform", `rotate(${angle}, 100, 110)`);

  $gaugeValue.textContent = data.predicted_exposure.toFixed(3);
  $gaugeValue.style.color = exposureColor(norm);

  // Stats
  $statActual.textContent = data.actual_exposure.toFixed(3);
  $statWeighted.textContent = data.weighted_exposure_index.toFixed(3);
  $statPercentile.textContent = percentileOf(data.predicted_exposure);

  // Contributors
  const maxAbs = Math.max(
    ...data.top_contributors.map((c) => Math.abs(c.contribution)),
    0.001
  );

  $contributorsList.innerHTML = data.top_contributors
    .map((c) => {
      const pct = Math.round((Math.abs(c.contribution) / maxAbs) * 100);
      const cls = c.contribution >= 0 ? "positive" : "negative";
      return `
      <div class="contributor-row">
        <span class="contributor-name" title="${c.feature}">${formatFeatureName(c.feature)}</span>
        <div class="contributor-bar-wrap">
          <div class="contributor-bar-track">
            <div class="contributor-bar-fill ${cls}" style="width: 0%" data-width="${pct}%"></div>
          </div>
          <span class="contributor-val">${c.contribution >= 0 ? "+" : ""}${c.contribution.toFixed(4)}</span>
        </div>
      </div>`;
    })
    .join("");

  // Animate bars
  requestAnimationFrame(() => {
    $contributorsList.querySelectorAll(".contributor-bar-fill").forEach((el) => {
      el.style.width = el.dataset.width;
    });
  });
}

// ============================================================
// Rankings
// ============================================================

async function loadRankings() {
  try {
    const res = await fetch(`${API}/rankings`);
    if (!res.ok) return;
    const data = await res.json();
    allRankings = data.rankings || [];
    applyRankingsView();
  } catch (err) {
    console.error("Failed to load rankings:", err);
  }
}

function applyRankingsView() {
  let list = [...allRankings];

  if (rankingsFilter) {
    const q = rankingsFilter.toLowerCase();
    list = list.filter(
      (r) =>
        r.occupation_title.toLowerCase().includes(q) ||
        r.soc_code.toLowerCase().includes(q)
    );
  }

  if (rankingsOrder === "most") {
    list.sort((a, b) => b.aioe_target - a.aioe_target);
  } else {
    list.sort((a, b) => a.aioe_target - b.aioe_target);
  }

  displayedRankings = list;
  rankingsPage = 0;
  $rankingsBody.innerHTML = "";
  appendRankingsPage();
}

function appendRankingsPage() {
  const start = rankingsPage * rankingsPerPage;
  const end = start + rankingsPerPage;
  const slice = displayedRankings.slice(start, end);

  slice.forEach((r, i) => {
    const rank = start + i + 1;
    const norm = normalizeExposure(r.aioe_target);
    const color = exposureColor(norm);
    const pct = Math.round(norm * 100);
    const topCls = rank <= 3 ? "top3" : "";

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="rank-col"><span class="rank-num ${topCls}">${rank}</span></td>
      <td class="occ-name-cell">${r.occupation_title}</td>
      <td class="soc-cell">${r.soc_code}</td>
      <td class="exposure-cell" style="color:${color}">${r.aioe_target.toFixed(3)}</td>
      <td>
        <div class="mini-bar-wrap">
          <div class="mini-bar-fill" style="width:${pct}%;background:${color}"></div>
        </div>
      </td>`;
    tr.addEventListener("click", () => {
      $searchInput.value = r.occupation_title;
      selectOccupation(r.occupation_title);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    $rankingsBody.appendChild(tr);
  });

  rankingsPage++;
  $loadMore.style.display =
    end >= displayedRankings.length ? "none" : "block";
}

$loadMore.addEventListener("click", appendRankingsPage);

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document
      .querySelectorAll(".tab-btn")
      .forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    rankingsOrder = btn.dataset.tab;
    applyRankingsView();
  });
});

$rankingFilter.addEventListener(
  "input",
  debounce((e) => {
    rankingsFilter = e.target.value.trim();
    applyRankingsView();
  }, DEBOUNCE_MS)
);

// ============================================================
// Model Metrics
// ============================================================

async function loadMetrics() {
  try {
    const res = await fetch(`${API}/metrics`);
    if (!res.ok) return;
    const data = await res.json();
    renderMetrics(data);
  } catch (err) {
    console.error("Failed to load metrics:", err);
  }
}

function renderMetrics(metrics) {
  const bestModel = "gradient_boosting";
  const displayNames = {
    ridge: "Ridge Regression",
    elastic_net: "Elastic Net",
    gradient_boosting: "Gradient Boosting",
  };
  const metricLabels = {
    cv_rmse: "CV RMSE",
    cv_mae: "CV MAE",
    cv_r2: "CV R\u00B2",
  };

  $metricsGrid.innerHTML = Object.entries(metrics)
    .map(([name, vals]) => {
      const isBest = name === bestModel;
      return `
      <div class="metric-card ${isBest ? "best" : ""}">
        <div class="metric-card-header">
          <span class="metric-model-name">${displayNames[name] || name}</span>
          ${isBest ? '<span class="best-badge">Best Model</span>' : ""}
        </div>
        ${Object.entries(vals)
          .map(
            ([k, v]) => `
          <div class="metric-row">
            <span class="metric-name">${metricLabels[k] || k}</span>
            <span class="metric-val">${v.toFixed(4)}</span>
          </div>`
          )
          .join("")}
      </div>`;
    })
    .join("");
}

// ============================================================
// Init
// ============================================================

document.addEventListener("DOMContentLoaded", () => {
  loadRankings();
  loadMetrics();
});
