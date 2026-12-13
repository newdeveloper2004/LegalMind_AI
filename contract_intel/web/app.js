// API base: "" on the module's own server, "/contract-intel" when mounted inside the LegalMind website
const API_BASE = location.pathname.replace(/\/[^/]*$/, "");
const apiIndicator = document.querySelector("#apiIndicator");
const uploadButton = document.querySelector("#uploadButton");
const fileInput = document.querySelector("#fileInput");
const fileLabel = document.querySelector("#fileLabel");
const dropzone = document.querySelector("#dropzone");
const uploadMessage = document.querySelector("#uploadMessage");
const progressBlock = document.querySelector("#progressBlock");
const progressTitle = document.querySelector("#progressTitle");
const progressPercent = document.querySelector("#progressPercent");
const progressBar = document.querySelector("#progressBar");
const progressHint = document.querySelector("#progressHint");
const recentList = document.querySelector("#recentList");
const resultsEmpty = document.querySelector("#resultsEmpty");
const reportView = document.querySelector("#reportView");
const clauseList = document.querySelector("#clauseList");
const clauseDetail = document.querySelector("#clauseDetail");
const clauseSearch = document.querySelector("#clauseSearch");
const relationList = document.querySelector("#relationList");
const signalRow = document.querySelector("#signalRow");
const llmImportButton = document.querySelector("#llmImportButton");
const llmResultInput = document.querySelector("#llmResultInput");

const state = {
  jobId: null,
  filename: "",
  report: null,
  filter: "all",
  selectedClauseId: null,
  pollTimer: null,
  health: null,
};

const riskClass = {
  Critical: "critical",
  Warning: "warning",
  Safe: "safe",
};

function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function formatDate(value) {
  if (!value) return "Date unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Date unavailable"
    : date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

async function requestJson(url, options) {
  const response = await fetch(API_BASE + url, options);
  let payload = {};
  try {
    payload = await response.json();
  } catch {
    payload = {};
  }
  if (!response.ok) {
    const detail = typeof payload.detail === "string" ? payload.detail : `Request failed (${response.status}).`;
    throw new Error(detail);
  }
  return payload;
}

function setApiStatus(online, message) {
  apiIndicator.classList.toggle("online", online);
  apiIndicator.classList.toggle("offline", !online);
  apiIndicator.lastElementChild.textContent = message;
}

async function checkHealth() {
  try {
    const health = await requestJson("/health");
    state.health = health;
    setApiStatus(true, "Local API connected · SQLite");
    return health;
  } catch {
    state.health = null;
    setApiStatus(false, "Local API unavailable");
    return null;
  }
}

function addSignal(name, available, detail) {
  const badge = makeElement("span", `signal-badge ${available ? "ready" : "unavailable"}`);
  const label = makeElement("span", "", name);
  const status = makeElement("span", "signal-status", detail);
  badge.append(label, status);
  signalRow.append(badge);
}

function renderSignals(report) {
  signalRow.replaceChildren();
  const summary = report.summary || {};
  llmImportButton.hidden = Boolean(summary.llm_run) || !state.jobId;
  addSignal("Rules", true, "Ready");
  addSignal(
    "Clause types",
    Boolean(state.health?.clause_model_available),
    state.health?.clause_model_available ? "LegalBERT" : "Heading fallback",
  );
  addSignal(
    "PakLex",
    Boolean(state.health?.paklex_statutes_available),
    state.health?.paklex_statutes_available ? "Available" : "Unavailable",
  );
  addSignal("LegalBERT risk", Boolean(summary.risk_model_run), summary.risk_model_run ? "Active" : "Needs labels");
  addSignal("XGBoost + SHAP", summary.risk_score_model === "xgboost", summary.risk_score_model === "xgboost" ? "Active" : "Needs labels");
  addSignal("LLM review", Boolean(summary.llm_run), summary.llm_run ? "Imported" : "Not run");
  addSignal("Clause relations", Boolean(summary.clause_relations_available), summary.clause_relations_available ? "Local models" : "Models missing");
}

function renderRecent(items) {
  recentList.replaceChildren();
  if (!items.length) {
    const empty = makeElement("div", "empty-state");
    empty.append(makeElement("span", "empty-glyph", "◌"), makeElement("span", "", "Your reviews will appear here."));
    recentList.append(empty);
    return;
  }
  for (const item of items) {
    const button = makeElement("button", "recent-item");
    button.type = "button";
    button.setAttribute("aria-label", `Open ${item.filename}`);
    const extension = (item.filename.split(".").pop() || "PDF").toUpperCase().slice(0, 4);
    const icon = makeElement("span", "recent-file-icon", extension);
    const info = makeElement("span", "recent-info");
    info.append(
      makeElement("span", "recent-name", item.filename),
      makeElement("span", "recent-date", formatDate(item.created_at)),
    );
    const status = makeElement("span", `recent-status ${item.status || ""}`);
    status.title = item.status || "unknown";
    button.append(icon, info, status);
    button.addEventListener("click", () => loadJob(item.id));
    recentList.append(button);
  }
}

async function refreshHistory() {
  try {
    const response = await requestJson("/contracts");
    renderRecent(response.contracts || []);
  } catch (error) {
    recentList.replaceChildren(makeElement("div", "empty-state", error.message));
  }
}

function setProgress(status) {
  progressBlock.hidden = false;
  const steps = {
    queued: ["Queued for analysis", "10%", "Your document is safely stored and waiting for the local pipeline."],
    processing: ["Reading clauses and risk signals", "62%", "This can take a little longer on the first run while local models initialize."],
    completed: ["Review ready", "100%", "Analysis finished. Select a clause to inspect the supporting signals."],
    failed: ["Analysis needs attention", "100%", "The local pipeline reported an error. Check the message below."],
  };
  const [title, percent, hint] = steps[status] || steps.queued;
  progressTitle.textContent = title;
  progressPercent.textContent = percent;
  progressBar.style.width = percent;
  progressHint.textContent = hint;
}

async function uploadSelectedFile(file) {
  if (!file) return;
  const extension = file.name.split(".").pop().toLowerCase();
  if (!["pdf", "docx", "txt"].includes(extension)) {
    uploadMessage.textContent = "Choose a PDF, DOCX, or UTF-8 TXT file.";
    return;
  }
  if (file.size > 50 * 1024 * 1024) {
    uploadMessage.textContent = "This file is larger than the 50 MB limit.";
    return;
  }
  uploadMessage.textContent = "";
  uploadButton.disabled = true;
  progressBlock.hidden = true;
  const form = new FormData();
  form.append("file", file);
  try {
    const job = await requestJson("/contracts", { method: "POST", body: form });
    state.jobId = job.id;
    state.filename = file.name;
    state.report = null;
    state.selectedClauseId = null;
    setProgress(job.status || "queued");
    await refreshHistory();
    pollJob(job.id);
  } catch (error) {
    uploadMessage.textContent = error.message;
    progressBlock.hidden = false;
    setProgress("failed");
  } finally {
    uploadButton.disabled = !fileInput.files.length;
  }
}

async function pollJob(jobId) {
  window.clearTimeout(state.pollTimer);
  try {
    const job = await requestJson(`/contracts/${encodeURIComponent(jobId)}`);
    setProgress(job.status);
    if (job.status === "completed" && job.report) {
      state.jobId = job.id;
      state.filename = job.filename || state.filename;
      renderReport(job.report, job.id, state.filename, job.updated_at);
      await refreshHistory();
      return;
    }
    if (job.status === "failed") {
      uploadMessage.textContent = job.error || "The analysis failed. See the server log for details.";
      await refreshHistory();
      return;
    }
    state.pollTimer = window.setTimeout(() => pollJob(jobId), 1500);
  } catch (error) {
    uploadMessage.textContent = error.message;
    progressHint.textContent = "Could not retrieve the job status. The API may have restarted.";
  }
}

function makeRiskBadge(risk) {
  const knownClass = riskClass[risk] || "unknown";
  return makeElement("span", `risk-badge ${knownClass}`, risk || "Unknown");
}

function visibleClauses() {
  if (!state.report) return [];
  const query = clauseSearch.value.trim().toLowerCase();
  return (state.report.clauses || []).filter((clause) => {
    const risk = clause.final_risk || "Unknown";
    const matchesRisk = state.filter === "all" || risk === state.filter;
    const matchesQuery = !query || `${clause.heading || ""} ${clause.text || ""} ${clause.clause_type?.type || ""}`.toLowerCase().includes(query);
    return matchesRisk && matchesQuery;
  });
}

function renderClauseList() {
  const clauses = visibleClauses();
  clauseList.replaceChildren();
  if (!clauses.length) {
    clauseList.append(makeElement("div", "empty-state", "No clauses match this filter."));
    return;
  }
  for (const clause of clauses) {
    const item = makeElement("button", "clause-item");
    item.type = "button";
    item.classList.toggle("selected", clause.clause_id === state.selectedClauseId);
    const top = makeElement("span", "clause-item-top");
    top.append(makeRiskBadge(clause.final_risk));
    top.append(makeElement("span", "clause-type", clause.clause_type?.type || "Clause"));
    top.append(makeElement("span", "clause-page", `P. ${clause.page || "—"}`));
    item.append(
      top,
      makeElement("strong", "", clause.heading || "Untitled clause"),
      makeElement("span", "clause-preview", clause.text || "No clause text available."),
    );
    item.addEventListener("click", () => selectClause(clause.clause_id));
    clauseList.append(item);
  }
}

function addDetailSection(parent, title, content, className) {
  if (!content) return;
  const section = makeElement("section", "detail-section");
  section.append(makeElement("h5", "", title));
  const body = makeElement("p", className || "", content);
  section.append(body);
  parent.append(section);
}

function renderRules(parent, rules) {
  if (!rules.length) return;
  const section = makeElement("section", "detail-section");
  section.append(makeElement("h5", "", "Rules triggered"));
  const list = makeElement("div", "rule-list");
  for (const rule of rules) {
    const row = makeElement("div", "rule-row");
    row.append(makeElement("strong", "", rule.rule || "Risk rule"));
    row.append(makeElement("span", "", rule.reason || rule.rating || "Signal detected"));
    list.append(row);
  }
  section.append(list);
  parent.append(section);
}

function renderCitations(parent, citations) {
  if (!citations.length) return;
  const section = makeElement("section", "detail-section");
  section.append(makeElement("h5", "", "Legal references"));
  const list = makeElement("div", "citation-list");
  for (const citation of citations) {
    const details = makeElement("details");
    const label = citation.label || `${citation.act || "Reference"} · s. ${citation.section_no || "—"}`;
    const summary = makeElement("summary", "", label);
    const body = makeElement("div", "citation-body", citation.text || citation.label || "Reference used by the analysis.");
    details.append(summary, body);
    list.append(details);
  }
  section.append(list);
  parent.append(section);
}

function renderFactors(parent, xgb) {
  if (!xgb) return;
  const section = makeElement("section", "detail-section");
  section.append(makeElement("h5", "", "Model factors · raw class margin"));
  for (const [title, key] of [["Critical", "critical_factors"], ["Warning", "warning_factors"]]) {
    const factors = xgb[key] || [];
    if (!factors.length) continue;
    const group = makeElement("div", "factor-list");
    group.append(makeElement("span", "detail-meta", `${title} signal`));
    for (const factor of factors.slice(0, 3)) {
      const row = makeElement("div", "factor-row");
      row.append(makeElement("strong", "", factor.feature));
      row.append(makeElement("span", "", `Contribution ${factor.impact > 0 ? "+" : ""}${factor.impact}`));
      group.append(row);
    }
    section.append(group);
  }
  parent.append(section);
}

function selectClause(clauseId) {
  state.selectedClauseId = clauseId;
  renderClauseList();
  const clause = (state.report?.clauses || []).find((item) => item.clause_id === clauseId);
  if (!clause) return;
  clauseDetail.replaceChildren();
  const top = makeElement("div", "detail-topline");
  top.append(makeRiskBadge(clause.final_risk));
  top.append(makeElement("span", "detail-meta", `Page ${clause.page || "—"} · ${clause.clause_type?.type || "Clause"}`));
  clauseDetail.append(top, makeElement("h4", "", clause.heading || "Untitled clause"));
  addDetailSection(clauseDetail, "Clause text", clause.text || "No text available.", "clause-full-text");
  renderRules(clauseDetail, clause.rules_fired || []);
  const llm = clause.llm || {};
  addDetailSection(clauseDetail, "Assessor explanation", llm.explanation || "");
  addDetailSection(clauseDetail, "Supporting quote", llm.quote || "", "quote-text");
  if (clause.safer_alternative) {
    addDetailSection(clauseDetail, `Safer alternative${clause.safer_alternative_source ? ` · ${clause.safer_alternative_source}` : ""}`, clause.safer_alternative);
  }
  renderCitations(clauseDetail, [...(clause.citation_details || []), ...(clause.rule_citations || [])]);
  renderFactors(clauseDetail, clause.xgb_risk);
  if (clause.bert_risk) addDetailSection(clauseDetail, "LegalBERT signal", clause.bert_risk);
}

function renderRelations(report) {
  const relations = report.clause_relations || [];
  document.querySelector("#relationCount").textContent = String(relations.length);
  const available = Boolean(report.summary?.clause_relations_available);
  document.querySelector("#relationDescription").textContent = available
    ? "Potentially related clauses are flagged for human review."
    : "Install both local Sentence-BERT and NLI models to enable this scan.";
  relationList.replaceChildren();
  if (!relations.length) {
    relationList.append(makeElement("span", "relation-empty", available ? "No relation flags in this report." : "Relation models are not installed."));
    return;
  }
  const clauses = new Map((report.clauses || []).map((clause) => [clause.clause_id, clause]));
  for (const relation of relations) {
    const left = clauses.get(relation.clause_id_a);
    const right = clauses.get(relation.clause_id_b);
    const button = makeElement("button", "relation-button");
    button.type = "button";
    const label = relation.relation === "potential_contradiction" ? "POTENTIAL CONFLICT" : "SIMILAR";
    button.append(makeElement("strong", "", `${left?.heading || relation.clause_id_a} ↔ ${right?.heading || relation.clause_id_b}`));
    button.append(makeElement("small", "", `${label} · ${Math.round((relation.similarity || 0) * 100)}%`));
    button.addEventListener("click", () => selectClause(relation.clause_id_a));
    relationList.append(button);
  }
}

function renderReport(report, jobId, filename, updatedAt) {
  state.report = report;
  state.jobId = jobId;
  state.filename = filename || report.file || "Contract";
  resultsEmpty.hidden = true;
  reportView.hidden = false;
  document.querySelector("#results-title").textContent = state.filename;
  document.querySelector("#reportMeta").textContent = `${report.n_pages || "—"} pages · ${formatDate(updatedAt)} · ${jobId.slice(0, 8)}`;

  const summary = report.summary || {};
  const score = Math.max(0, Math.min(100, Number(summary.risk_score) || 0));
  document.querySelector("#riskScore").textContent = String(score);
  const scoreRing = document.querySelector("#scoreRing");
  scoreRing.style.setProperty("--score", `${score}%`);
  scoreRing.classList.toggle("high", score >= 70);
  scoreRing.classList.toggle("medium", score >= 35 && score < 70);
  document.querySelector("#scoreLabel").textContent = score >= 70 ? "High attention" : score >= 35 ? "Review signals" : "Lower detected risk";
  document.querySelector("#scoreModel").textContent = summary.risk_score_model === "xgboost"
    ? "XGBoost probability score"
    : "Transparent rules score";
  document.querySelector("#criticalCount").textContent = String(summary.critical || 0);
  document.querySelector("#warningCount").textContent = String(summary.warning || 0);
  document.querySelector("#clauseCount").textContent = String(summary.clauses || report.clauses?.length || 0);
  document.querySelector("#allFilterCount").textContent = String(report.clauses?.length || 0);
  document.querySelector("#criticalFilterCount").textContent = String(summary.critical || 0);
  document.querySelector("#warningFilterCount").textContent = String(summary.warning || 0);
  document.querySelector("#safeFilterCount").textContent = String(summary.safe || 0);
  document.querySelector("#legalDisclaimer").textContent = report.disclaimer || "Informational analysis only. Not legal advice.";
  renderSignals(report);
  renderRelations(report);
  state.filter = "all";
  document.querySelectorAll(".filter-chip").forEach((button) => {
    button.classList.toggle("selected", button.dataset.filter === "all");
  });
  const firstClause = report.clauses?.[0];
  state.selectedClauseId = firstClause?.clause_id || null;
  renderClauseList();
  if (state.selectedClauseId) selectClause(state.selectedClauseId);
  else clauseDetail.replaceChildren(makeElement("div", "detail-empty", "No clause details were included in this report."));
  document.querySelector("#documentFrame").src = `${API_BASE}/contracts/${encodeURIComponent(jobId)}/document`;
  progressBlock.hidden = false;
  setProgress("completed");
}

async function loadJob(jobId) {
  window.clearTimeout(state.pollTimer);
  uploadMessage.textContent = "";
  try {
    const job = await requestJson(`/contracts/${encodeURIComponent(jobId)}`);
    state.jobId = job.id;
    state.filename = job.filename || "";
    if (job.status === "completed" && job.report) {
      renderReport(job.report, job.id, job.filename, job.updated_at);
      return;
    }
    if (job.status === "failed") {
      setProgress("failed");
      uploadMessage.textContent = job.error || "This analysis failed.";
      return;
    }
    setProgress(job.status);
    pollJob(job.id);
  } catch (error) {
    uploadMessage.textContent = error.message;
  }
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  fileLabel.textContent = file ? file.name : "Drop your contract here";
  uploadButton.disabled = !file;
  uploadMessage.textContent = "";
});

uploadButton.addEventListener("click", () => uploadSelectedFile(fileInput.files[0]));
document.querySelector("#refreshHistory").addEventListener("click", refreshHistory);
clauseSearch.addEventListener("input", renderClauseList);
llmImportButton.addEventListener("click", () => llmResultInput.click());
llmResultInput.addEventListener("change", async () => {
  const file = llmResultInput.files[0];
  if (!file || !state.jobId) return;
  const form = new FormData();
  form.append("file", file);
  llmImportButton.disabled = true;
  uploadMessage.textContent = "";
  try {
    const result = await requestJson(
      `/contracts/${encodeURIComponent(state.jobId)}/llm-results`,
      { method: "POST", body: form },
    );
    renderReport(result.report, result.id, state.filename, new Date().toISOString());
    uploadMessage.textContent = `${result.llm_results_imported} assessor result(s) imported.`;
    await refreshHistory();
  } catch (error) {
    uploadMessage.textContent = error.message;
  } finally {
    llmImportButton.disabled = false;
    llmResultInput.value = "";
  }
});

document.querySelectorAll(".filter-chip").forEach((button) => {
  button.addEventListener("click", () => {
    state.filter = button.dataset.filter;
    document.querySelectorAll(".filter-chip").forEach((chip) => {
      chip.classList.toggle("selected", chip === button);
    });
    renderClauseList();
  });
});

for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("drag-over");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("drag-over");
  });
}
dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  fileInput.files = event.dataTransfer.files;
  fileLabel.textContent = file.name;
  uploadButton.disabled = false;
  uploadMessage.textContent = "";
});

function toggleDocument(show) {
  const viewer = document.querySelector("#documentViewer");
  const button = document.querySelector("#documentToggle");
  viewer.hidden = !show;
  button.setAttribute("aria-expanded", String(show));
  if (show) viewer.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
document.querySelector("#documentToggle").addEventListener("click", () => {
  toggleDocument(document.querySelector("#documentViewer").hidden);
});
document.querySelector("#closeDocument").addEventListener("click", () => toggleDocument(false));

checkHealth();
refreshHistory();
