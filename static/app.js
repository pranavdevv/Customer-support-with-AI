/* Frontend controller for the AI Support Ticket Triage single-page UI */

const state = {
  tickets: [],
  selectedTicketId: null,
  draft: null,
  draftTicketId: null,
  searchMode: "hybrid",
};

const els = {
  statsBar: document.getElementById("stats-bar"),
  newTicketForm: document.getElementById("new-ticket-form"),
  submitBtn: document.getElementById("submit-ticket-btn"),
  subjectInput: document.getElementById("ticket-subject"),
  descInput: document.getElementById("ticket-description"),
  predCard: document.getElementById("prediction-card"),
  predIntent: document.getElementById("pred-intent"),
  predConfText: document.getElementById("pred-confidence-text"),
  predConfBar: document.getElementById("pred-confidence-bar"),
  predReviewBadge: document.getElementById("pred-review-badge"),
  predPriority: document.getElementById("pred-priority"),
  predReasons: document.getElementById("pred-reasons"),
  predSuggestions: document.getElementById("pred-suggestions"),
  toggleModelInfo: document.getElementById("toggle-model-info"),
  modelInfoCard: document.getElementById("model-info-card"),
  modelMetricsSummary: document.getElementById("model-metrics-summary"),
  modelTopTerms: document.getElementById("model-top-terms"),
  filterIntent: document.getElementById("filter-intent"),
  filterPriority: document.getElementById("filter-priority"),
  filterStatus: document.getElementById("filter-status"),
  ticketsTbody: document.getElementById("tickets-tbody"),
  ticketDetail: document.getElementById("ticket-detail"),
  closeDetail: document.getElementById("close-detail"),
  detailId: document.getElementById("detail-id"),
  detailSubject: document.getElementById("detail-subject"),
  detailDescription: document.getElementById("detail-description"),
  detailConfidence: document.getElementById("detail-confidence"),
  detailReviewBadge: document.getElementById("detail-review-badge"),
  detailReasons: document.getElementById("detail-reasons"),
  detailStatusSelect: document.getElementById("detail-status-select"),
  detailIntentSelect: document.getElementById("detail-intent-select"),
  detailPrioritySelect: document.getElementById("detail-priority-select"),
  detailIntentOverridden: document.getElementById("detail-intent-overridden"),
  detailPriorityOverridden: document.getElementById("detail-priority-overridden"),
  detailSuggestions: document.getElementById("detail-suggestions"),
  draftGenerateBtn: document.getElementById("draft-generate-btn"),
  draftBody: document.getElementById("draft-body"),
  draftMeta: document.getElementById("draft-meta"),
  draftNotice: document.getElementById("draft-notice"),
  draftText: document.getElementById("draft-text"),
  draftCitations: document.getElementById("draft-citations"),
  draftActions: document.getElementById("draft-actions"),
  draftSendBtn: document.getElementById("draft-send-btn"),
  draftDiscardBtn: document.getElementById("draft-discard-btn"),
  draftOutcome: document.getElementById("draft-outcome"),
  faqSearchForm: document.getElementById("faq-search-form"),
  faqSearchInput: document.getElementById("faq-search-input"),
  faqSearchMeta: document.getElementById("faq-search-meta"),
  faqSearchResults: document.getElementById("faq-search-results"),
  modeButtons: document.querySelectorAll(".mode-btn"),
  toast: document.getElementById("toast"),
};

let toastTimer = null;

function showToast(message) {
  els.toast.textContent = message;
  els.toast.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.classList.add("hidden");
  }, 4000);
}

async function apiFetch(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function renderSuggestions(container, suggestions) {
  if (!suggestions || suggestions.length === 0) {
    container.innerHTML = `<div class="faq-item"><p>No matching FAQ entries found.</p></div>`;
    return;
  }
  container.innerHTML = suggestions
    .map(
      (item) => `
      <div class="faq-item">
        <div class="faq-item-header">
          <strong>${escapeHtml(item.question)}</strong>
          <span class="score-pill">Score: ${Number(item.score).toFixed(2)}</span>
        </div>
        <p>${escapeHtml(item.answer)}</p>
      </div>`
    )
    .join("");
}

function renderStats(stats) {
  const p = stats.by_priority || {};
  const i = stats.by_intent || {};
  const intentPills = Object.entries(i)
    .map(([key, count]) => `<span class="stat-pill">${escapeHtml(key)}: ${count}</span>`)
    .join("");

  els.statsBar.innerHTML = `
    <span class="stat-pill">Total: ${stats.total ?? 0}</span>
    <span class="stat-pill high">High: ${p.High ?? 0}</span>
    <span class="stat-pill medium">Medium: ${p.Medium ?? 0}</span>
    <span class="stat-pill low">Low: ${p.Low ?? 0}</span>
    ${intentPills}
  `;
}

async function loadStats() {
  try {
    const stats = await apiFetch("/api/stats");
    renderStats(stats);
  } catch (err) {
    showToast(err.message);
  }
}

function renderTicketTable() {
  if (state.tickets.length === 0) {
    els.ticketsTbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No tickets match the current filters.</td></tr>`;
    return;
  }

  els.ticketsTbody.innerHTML = state.tickets
    .map((t) => {
      const selected = t.id === state.selectedTicketId ? "selected-row" : "";
      const confPct = Math.round((t.confidence || 0) * 100);
      const reviewFlag = t.needs_review ? ` <span class="badge-warn" title="Low confidence">!</span>` : "";
      return `
        <tr data-id="${t.id}" class="row-${escapeHtml(t.priority)} ${selected}">
          <td>#${t.id}</td>
          <td>${escapeHtml(t.subject)}</td>
          <td><span class="intent-tag">${escapeHtml(t.intent)}</span> ${confPct}%${reviewFlag}</td>
          <td><span class="priority-badge priority-${escapeHtml(t.priority)}">${escapeHtml(t.priority)}</span></td>
          <td><span class="status-pill">${escapeHtml(t.status)}</span></td>
          <td>${escapeHtml(t.created_at)}</td>
        </tr>`;
    })
    .join("");

  els.ticketsTbody.querySelectorAll("tr[data-id]").forEach((row) => {
    row.addEventListener("click", () => {
      const id = Number(row.dataset.id);
      openTicketDetail(id);
    });
  });
}

async function loadTickets() {
  try {
    const params = new URLSearchParams();
    if (els.filterIntent.value) params.set("intent", els.filterIntent.value);
    if (els.filterPriority.value) params.set("priority", els.filterPriority.value);
    if (els.filterStatus.value) params.set("status", els.filterStatus.value);

    const qs = params.toString();
    const data = await apiFetch(`/api/tickets${qs ? `?${qs}` : ""}`);
    state.tickets = data.tickets || [];
    renderTicketTable();
  } catch (err) {
    showToast(err.message);
  }
}

function showPredictionCard(ticket, suggestions) {
  const confPct = Math.round((ticket.confidence || 0) * 100);
  els.predIntent.textContent = ticket.intent;
  els.predConfText.textContent = `${confPct}% confidence`;
  els.predConfBar.style.width = `${confPct}%`;
  els.predReviewBadge.classList.toggle("hidden", !ticket.needs_review);

  els.predPriority.textContent = ticket.priority;
  els.predPriority.className = `priority-badge priority-${ticket.priority}`;
  els.predReasons.innerHTML = (ticket.priority_reasons || [])
    .map((r) => `<li>${escapeHtml(r)}</li>`)
    .join("");

  renderSuggestions(els.predSuggestions, suggestions);
  els.predCard.classList.remove("hidden");
}

async function openTicketDetail(ticketId) {
  const ticket = state.tickets.find((t) => t.id === ticketId);
  if (!ticket) return;

  state.selectedTicketId = ticketId;
  renderTicketTable();

  els.detailId.textContent = `Ticket #${ticket.id}`;
  els.detailSubject.textContent = ticket.subject;
  els.detailDescription.textContent = ticket.description;
  els.detailConfidence.textContent = `Confidence: ${Math.round((ticket.confidence || 0) * 100)}%`;
  els.detailReviewBadge.classList.toggle("hidden", !ticket.needs_review);
  els.detailReasons.textContent = `Reasons: ${(ticket.priority_reasons || []).join(", ")}`;

  els.detailStatusSelect.value = ticket.status;
  els.detailIntentSelect.value = ticket.intent;
  els.detailPrioritySelect.value = ticket.priority;
  els.detailIntentOverridden.classList.toggle("hidden", !ticket.intent_overridden);
  els.detailPriorityOverridden.classList.toggle("hidden", !ticket.priority_overridden);

  els.ticketDetail.classList.remove("hidden");
  // Only reload the draft when switching tickets, so status/intent edits don't wipe
  // text the agent is editing.
  if (state.draftTicketId !== ticketId) {
    loadDraft(ticketId);
  }
  els.detailSuggestions.innerHTML = `<div class="faq-item"><p>Loading suggestions...</p></div>`;

  try {
    const data = await apiFetch(`/api/tickets/${ticketId}/suggestions`);
    renderSuggestions(els.detailSuggestions, data.suggestions);
  } catch (err) {
    showToast(err.message);
  }
}

const OUTCOME_LABELS = {
  sent: "Sent as drafted",
  edited: "Sent after edits",
  discarded: "Discarded",
};

function renderDraft(draft) {
  state.draft = draft;
  if (!draft) {
    els.draftBody.classList.add("hidden");
    els.draftGenerateBtn.textContent = "Draft reply";
    return;
  }
  els.draftBody.classList.remove("hidden");
  els.draftGenerateBtn.textContent = "Regenerate";

  const source = draft.mode === "claude"
    ? `Claude (${draft.model || "model"})`
    : draft.mode === "template" ? "Offline template" : "No model call";
  els.draftMeta.textContent = `Draft #${draft.id} | ${source} | ${draft.created_at} UTC`;

  const notices = [];
  if (draft.status === "escalate") {
    notices.push(`Escalate to a human: ${draft.reason || "the knowledge base does not cover this ticket."}`);
  }
  if (draft.warning) notices.push(draft.warning);
  els.draftNotice.textContent = notices.join(" ");
  els.draftNotice.classList.toggle("hidden", notices.length === 0);
  els.draftNotice.classList.toggle("escalate", draft.status === "escalate");

  const isDraft = draft.status === "drafted";
  els.draftText.classList.toggle("hidden", !isDraft);
  els.draftActions.classList.toggle("hidden", !isDraft);
  els.draftText.value = draft.final_reply ?? draft.reply ?? "";

  els.draftCitations.innerHTML = (draft.citations || []).length
    ? "Based on: " + draft.citations
        .map((c) => `<span class="citation-chip" title="${escapeHtml(c.id)}">${escapeHtml(c.question)}</span>`)
        .join("")
    : "";

  const decided = draft.outcome && draft.outcome !== "pending";
  els.draftText.readOnly = decided;
  els.draftSendBtn.disabled = decided;
  els.draftDiscardBtn.disabled = decided;
  els.draftOutcome.textContent = decided ? OUTCOME_LABELS[draft.outcome] || draft.outcome : "";
}

async function loadDraft(ticketId) {
  state.draftTicketId = ticketId;
  renderDraft(null);
  try {
    const data = await apiFetch(`/api/tickets/${ticketId}/draft-reply`);
    if (state.selectedTicketId === ticketId) renderDraft(data.draft);
  } catch (err) {
    showToast(err.message);
  }
}

async function generateDraft() {
  const ticketId = state.selectedTicketId;
  if (!ticketId) return;
  els.draftGenerateBtn.disabled = true;
  els.draftGenerateBtn.textContent = "Drafting...";
  try {
    const data = await apiFetch(`/api/tickets/${ticketId}/draft-reply`, { method: "POST" });
    if (state.selectedTicketId === ticketId) renderDraft(data.draft);
  } catch (err) {
    showToast(err.message);
    renderDraft(state.draft);
  } finally {
    els.draftGenerateBtn.disabled = false;
  }
}

async function setDraftOutcome(outcome) {
  if (!state.draft) return;
  const body = { outcome };
  if (outcome === "sent") body.final_reply = els.draftText.value;
  try {
    const data = await apiFetch(`/api/drafts/${state.draft.id}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    });
    renderDraft(data.draft);
  } catch (err) {
    showToast(err.message);
  }
}

async function patchSelectedTicket(updates) {
  if (!state.selectedTicketId) return;
  try {
    const data = await apiFetch(`/api/tickets/${state.selectedTicketId}`, {
      method: "PATCH",
      body: JSON.stringify(updates),
    });
    const updated = data.ticket;
    state.tickets = state.tickets.map((t) => (t.id === updated.id ? updated : t));
    renderTicketTable();
    openTicketDetail(updated.id);
    await loadStats();
  } catch (err) {
    showToast(err.message);
  }
}

async function runFaqSearch() {
  const query = els.faqSearchInput.value.trim();
  if (!query) {
    els.faqSearchMeta.textContent = "";
    els.faqSearchResults.innerHTML = "";
    return;
  }

  try {
    const params = new URLSearchParams({ q: query, mode: state.searchMode });
    const data = await apiFetch(`/api/search?${params.toString()}`);
    els.faqSearchMeta.textContent = `Mode: ${data.mode} | Semantic backend: ${data.semantic_backend}`;
    renderSuggestions(els.faqSearchResults, data.results);
  } catch (err) {
    showToast(err.message);
  }
}

async function toggleModelInfoPanel() {
  const willShow = els.modelInfoCard.classList.contains("hidden");
  if (!willShow) {
    els.modelInfoCard.classList.add("hidden");
    return;
  }

  try {
    const info = await apiFetch("/api/model-info");
    const acc = info.test_accuracy != null ? `${(info.test_accuracy * 100).toFixed(1)}%` : "N/A";
    const f1 = info.macro_f1 != null ? info.macro_f1.toFixed(3) : "N/A";
    els.modelMetricsSummary.textContent = `Accuracy: ${acc} | Macro F1: ${f1}`;

    els.modelTopTerms.innerHTML = Object.entries(info.top_terms || {})
      .map(
        ([intent, terms]) => `
        <div class="terms-card">
          <strong>${escapeHtml(intent)}</strong>
          <span>${escapeHtml(terms.slice(0, 6).join(", "))}</span>
        </div>`
      )
      .join("");
    els.modelInfoCard.classList.remove("hidden");
  } catch (err) {
    showToast(err.message);
  }
}

els.newTicketForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const subject = els.subjectInput.value.trim();
  const description = els.descInput.value.trim();
  if (!subject || !description) {
    showToast("Please enter both subject and description.");
    return;
  }

  els.submitBtn.disabled = true;
  try {
    const data = await apiFetch("/api/tickets", {
      method: "POST",
      body: JSON.stringify({ subject, description }),
    });
    showPredictionCard(data.ticket, data.suggestions);
    els.newTicketForm.reset();
    await Promise.all([loadTickets(), loadStats()]);
  } catch (err) {
    showToast(err.message);
  } finally {
    els.submitBtn.disabled = false;
  }
});

[els.filterIntent, els.filterPriority, els.filterStatus].forEach((select) => {
  select.addEventListener("change", loadTickets);
});

els.draftGenerateBtn.addEventListener("click", generateDraft);
els.draftSendBtn.addEventListener("click", () => setDraftOutcome("sent"));
els.draftDiscardBtn.addEventListener("click", () => setDraftOutcome("discarded"));

els.closeDetail.addEventListener("click", () => {
  state.selectedTicketId = null;
  state.draftTicketId = null;
  els.ticketDetail.classList.add("hidden");
  renderTicketTable();
});

els.detailStatusSelect.addEventListener("change", (e) => {
  patchSelectedTicket({ status: e.target.value });
});

els.detailIntentSelect.addEventListener("change", (e) => {
  patchSelectedTicket({ intent: e.target.value });
});

els.detailPrioritySelect.addEventListener("change", (e) => {
  patchSelectedTicket({ priority: e.target.value });
});

els.modeButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.modeButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.searchMode = btn.dataset.mode;
    if (els.faqSearchInput.value.trim()) {
      runFaqSearch();
    }
  });
});

els.faqSearchForm.addEventListener("submit", (event) => {
  event.preventDefault();
  runFaqSearch();
});

els.toggleModelInfo.addEventListener("click", toggleModelInfoPanel);

// Initial load
loadStats();
loadTickets();
