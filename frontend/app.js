"use strict";

/*
 * Knowledge-graph RAG chatbot frontend — talks to the FastAPI backend in ../backend.
 *
 * When the page is served by the backend itself (http://127.0.0.1:8000/)
 * the API is same-origin. If you serve this folder with a separate static
 * server, point the frontend at the backend once, e.g.:
 *   ?api=http://127.0.0.1:8000   (remembered in localStorage), or edit API_BASE.
 */
const API_BASE =
  new URLSearchParams(location.search).get("api") ||
  localStorage.getItem("rag-api-base") ||
  (location.port === "8000" || location.port === "" ? "" : "http://127.0.0.1:8000");
if (new URLSearchParams(location.search).has("api")) {
  localStorage.setItem("rag-api-base", API_BASE);
}

const state = {
  conversations: [],
  activeId: null,
  maxTurns: 5,
  streaming: false,
  statusTimer: null,
};

const $ = (id) => document.getElementById(id);

const ICON_CHAT =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/></svg>';
const ICON_TRASH =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>';
const ICON_BOOK =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 4h6a4 4 0 0 1 4 4v12a3 3 0 0 0-3-3H2z"/><path d="M22 4h-6a4 4 0 0 0-4 4v12a3 3 0 0 1 3-3h7z"/></svg>';
const ICON_GRAPH =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="5" cy="6" r="2.5"/><circle cx="19" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="M7.3 7.2 10.6 16M16.7 7.2 13.4 16M7.5 6h9"/></svg>';
const ICON_FILE =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/></svg>';

// ---------- helpers ----------

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function escapeAttr(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;");
}

async function api(path, options = {}) {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = await resp.json();
      if (body && body.detail) detail = body.detail;
    } catch (_) {
      /* ignore non-JSON error bodies */
    }
    throw new Error(detail);
  }
  return resp.status === 204 ? null : resp.json();
}

/** Read a fetch Response as SSE frames and invoke onEvent(event, data). */
async function readSse(resp, onEvent) {
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = await resp.json();
      if (body && body.detail) detail = body.detail;
    } catch (_) {
      /* ignore */
    }
    throw new Error(detail);
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      let event = "message";
      let data = null;
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) {
          try {
            data = JSON.parse(line.slice(5).trim());
          } catch (_) {
            data = null;
          }
        }
      }
      if (data !== null) onEvent(event, data);
    }
  }
}

function currentConfig() {
  const apiKey = $("api-key-input").value.trim();
  return {
    openrouter_api_key: apiKey || null,
    openrouter_llm_model: $("llm-model-input").value.trim() || null,
    retrieval_mode: $("retrieval-select").value,
    top_k: Number($("topk-range").value),
  };
}

function updateMemoryCounter(turnCount) {
  $("memory-counter").textContent =
    `Bộ nhớ hội thoại: đang nhớ ${turnCount}/${state.maxTurns} lượt`;
}

// ---------- rendering ----------

// ---------- markdown rendering (final answer view) ----------

function renderMarkdownInline(text) {
  const codeSpans = [];
  let t = String(text).replace(/`([^`]+)`/g, (m, c) => {
    codeSpans.push(c);
    return "\u0000" + (codeSpans.length - 1) + "\u0001";
  });
  t = escapeHtml(t);
  t = t.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+|#[^\s)]*)\)/g,
    (m, label, url) => `<a href="${escapeAttr(url)}" target="_blank" rel="noopener">${label}</a>`
  );
  t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  t = t.replace(/__([^_]+)__/g, "<strong>$1</strong>");
  t = t.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");
  t = t.replace(/\u0000(\d+)\u0001/g, (m, i) =>
    "<code>" + escapeHtml(codeSpans[Number(i)]) + "</code>"
  );
  return t;
}

function renderMarkdownList(items) {
  let html = "";
  let i = 0;
  while (i < items.length) {
    const tag = items[i].ordered ? "ol" : "ul";
    html += `<${tag}>`;
    while (i < items.length && items[i].level === 0) {
      html += `<li>${renderMarkdownInline(items[i].text)}`;
      i++;
      const subs = [];
      while (i < items.length && items[i].level === 1) {
        subs.push(items[i]);
        i++;
      }
      if (subs.length) {
        const subTag = subs[0].ordered ? "ol" : "ul";
        html += `<${subTag}>` + subs.map((s) => `<li>${renderMarkdownInline(s.text)}</li>`).join("") + `</${subTag}>`;
      }
      html += "</li>";
    }
    html += `</${tag}>`;
    if (i < items.length && items[i].level === 1) items[i].level = 0;
  }
  return html;
}

function renderMarkdown(md) {
  const lines = String(md ?? "").split("\n");
  const out = [];
  const isBlockStart = (s) =>
    /^#{1,6}\s/.test(s) ||
    s.startsWith("```") ||
    s.startsWith(">") ||
    /^([-*+]|\d+\.)\s+/.test(s) ||
    /^(-{3,}|\*{3,}|_{3,})$/.test(s) ||
    (s.startsWith("|") && (s.match(/\|/g) || []).length >= 2);
  let i = 0;
  while (i < lines.length) {
    const stripped = lines[i].trim();
    if (!stripped) { i++; continue; }
    if (stripped.startsWith("```")) {
      i++;
      const buf = [];
      while (i < lines.length && !lines[i].trim().startsWith("```")) { buf.push(lines[i]); i++; }
      i++;
      out.push(`<pre><code>${escapeHtml(buf.join("\n"))}</code></pre>`);
      continue;
    }
    const heading = stripped.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const lvl = heading[1].length;
      out.push(`<h${lvl}>${renderMarkdownInline(heading[2].trim())}</h${lvl}>`);
      i++;
      continue;
    }
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(stripped)) { out.push("<hr />"); i++; continue; }
    if (stripped.startsWith("|") && (stripped.match(/\|/g) || []).length >= 2) {
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        rows.push(lines[i].trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
        i++;
      }
      const sepIdx = rows.findIndex((r) => r.length && r.every((c) => /^:?-{3,}:?$/.test(c)));
      let header = [];
      let body = rows;
      if (sepIdx > 0) { header = rows[0]; body = rows.slice(sepIdx + 1); }
      else if (sepIdx === 0) { body = rows.slice(1); }
      else if (rows.length > 1) { header = rows[0]; body = rows.slice(1); }
      let table = "<table>";
      if (header.length) table += "<thead><tr>" + header.map((c) => `<th>${renderMarkdownInline(c)}</th>`).join("") + "</tr></thead>";
      if (body.length) table += "<tbody>" + body.map((r) => "<tr>" + r.map((c) => `<td>${renderMarkdownInline(c)}</td>`).join("") + "</tr>").join("") + "</tbody>";
      out.push(table + "</table>");
      continue;
    }
    if (stripped.startsWith(">")) {
      const buf = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) { buf.push(lines[i].trim().replace(/^>\s?/, "")); i++; }
      out.push(`<blockquote><p>${renderMarkdownInline(buf.join(" "))}</p></blockquote>`);
      continue;
    }
    if (/^(\s*)([-*+]|\d+\.)\s+(.*)$/.test(lines[i])) {
      const items = [];
      while (i < lines.length) {
        const m = lines[i].match(/^(\s*)([-*+]|\d+\.)\s+(.*)$/);
        if (!m) break;
        items.push({ level: m[1].length >= 2 ? 1 : 0, ordered: /\d/.test(m[2]), text: m[3].trim() });
        i++;
      }
      out.push(renderMarkdownList(items));
      continue;
    }
    const buf = [stripped];
    i++;
    while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i].trim())) { buf.push(lines[i].trim()); i++; }
    out.push(`<p>${renderMarkdownInline(buf.join(" "))}</p>`);
  }
  return out.join("\n");
}

function pageLabel(page, endPage) {
  if (page === null || page === undefined || page === "") return "";
  if (endPage && Number(endPage) !== Number(page)) return `Trang ${page}–${endPage}`;
  return `Trang ${page}`;
}

function renderCitations(citations) {
  if (!citations || citations.length === 0) return "";
  const items = citations
    .map((c) => {
      const label = pageLabel(c.page, c.end_page);
      return (
        `<li><button type="button" class="citation-item" title="${escapeAttr(label || "Xem tài liệu")} — bấm để xem đoạn trích"` +
        ` data-rel-path="${escapeAttr(c.rel_path || c.source)}" data-page="${escapeAttr(c.page ?? "")}"` +
        ` data-end-page="${escapeAttr(c.end_page ?? "")}" data-chunk-id="${escapeAttr(c.chunk_id || "")}"` +
        ` data-source="${escapeAttr(c.source)}" data-snippet="${escapeAttr((c.snippet || "").slice(0, 300))}">` +
        `${ICON_FILE}<span class="citation-file">${escapeHtml(c.source)}</span>` +
        (label ? `<span class="citation-page">${escapeHtml(label)}</span>` : "") +
        `</button></li>`
      );
    })
    .join("");
  return `<details class="citations"><summary>${ICON_BOOK} Nguồn trích dẫn (${citations.length})</summary><ul>${items}</ul></details>`;
}

function renderGraph(graph) {
  const entities = (graph && graph.entities) || [];
  const relations = (graph && graph.relations) || [];
  if (entities.length === 0 && relations.length === 0) return "";
  const entityItems = entities
    .map(
      (e) =>
        `<li class="kg-entity" data-entity="${escapeAttr(e.name)}" title="${escapeAttr(e.description || "Xem trên đồ thị")}"><span class="kg-name">${escapeHtml(e.name)}</span>` +
        (e.type ? `<span class="kg-type">${escapeHtml(e.type)}</span>` : "") +
        `</li>`
    )
    .join("");
  const relationItems = relations
    .map(
      (r) =>
        `<li class="kg-relation"><span class="kg-edge"><strong>${escapeHtml(r.source)}</strong> → <strong>${escapeHtml(r.target)}</strong></span>` +
        (r.description ? `<span class="kg-desc">${escapeHtml(r.description)}</span>` : "") +
        `</li>`
    )
    .join("");
  return (
    `<details class="kg-graph"><summary>${ICON_GRAPH} Thực thể &amp; quan hệ đã dùng (${entities.length} / ${relations.length})</summary>` +
    (entityItems ? `<div class="kg-subtitle">Thực thể</div><ul class="kg-entities">${entityItems}</ul>` : "") +
    (relationItems ? `<div class="kg-subtitle">Quan hệ</div><ul class="kg-relations">${relationItems}</ul>` : "") +
    `<button type="button" class="kg-open-graph" data-graph-id="${registerAnswerGraph({ entities, relations })}">${ICON_GRAPH} Xem trên đồ thị</button>` +
    `</details>`
  );
}

async function openCitationPreview(target) {
  const modal = $("citation-modal");
  const body = $("citation-modal-body");
  const relPath = target.dataset.relPath || "";
  const page = target.dataset.page || "";
  const endPage = target.dataset.endPage || "";
  $("citation-modal-title").textContent = target.dataset.source || relPath;
  $("citation-modal-subtitle").textContent = pageLabel(page, endPage);
  body.innerHTML =
    '<div class="preview-loading"><span class="spinner"></span><span>Đang tải bản xem trước…</span></div>';
  modal.hidden = false;
  document.body.style.overflow = "hidden";
  $("citation-close-btn").focus();

  const params = new URLSearchParams({ rel_path: relPath });
  if (page) params.set("page", page);
  if (endPage) params.set("end_page", endPage);
  if (target.dataset.chunkId) params.set("chunk_id", target.dataset.chunkId);
  if (target.dataset.snippet) params.set("snippet", target.dataset.snippet);
  try {
    const data = await api(`/api/documents/preview?${params.toString()}`);
    $("citation-modal-title").textContent = data.source;
    $("citation-modal-subtitle").textContent = `${pageLabel(data.page, data.end_page)} · ${data.rel_path}`;
    body.innerHTML = data.html;
    const mark = body.querySelector("mark.citation-highlight");
    if (mark) {
      setTimeout(() => mark.scrollIntoView({ block: "center", behavior: "smooth" }), 60);
    }
  } catch (err) {
    body.innerHTML = `<p class="preview-error">Không tải được bản xem trước: ${escapeHtml(err.message)}</p>`;
  }
}

function closeCitationPreview() {
  $("citation-modal").hidden = true;
  document.body.style.overflow = "";
}

function updateEmptyState() {
  const empty = $("empty-state");
  if (empty) empty.hidden = $("messages").children.length > 0;
}

function renderAssistant(content, citations, graph) {
  return renderMarkdown(content) + renderGraph(graph) + renderCitations(citations);
}

function addMessage(role, content, citations = [], graph = null) {
  const el = document.createElement("div");
  el.className = `message ${role}`;
  if (role === "assistant" && content) {
    el.classList.add("md-content");
    el.innerHTML = renderAssistant(content, citations, graph);
  } else {
    el.innerHTML = escapeHtml(content);
  }
  $("messages").appendChild(el);
  updateEmptyState();
  $("messages").scrollTop = $("messages").scrollHeight;
  return el;
}

function addError(message) {
  const el = document.createElement("div");
  el.className = "message error";
  el.textContent = message;
  $("messages").appendChild(el);
  updateEmptyState();
  $("messages").scrollTop = $("messages").scrollHeight;
}

function renderMessages(messages) {
  $("messages").innerHTML = "";
  for (const msg of messages || []) {
    addMessage(msg.role, msg.content, msg.citations || [], msg.graph || null);
  }
  updateEmptyState();
}

function renderConversationList() {
  const list = $("conversation-list");
  list.innerHTML = "";
  for (const conv of state.conversations) {
    const item = document.createElement("div");
    item.className = "conversation-item" + (conv.id === state.activeId ? " active" : "");

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "select-btn";
    selectBtn.innerHTML =
      `<span class="conv-ic">${ICON_CHAT}</span><span class="conv-title">${escapeHtml(conv.title)}</span>`;
    selectBtn.addEventListener("click", () => selectConversation(conv.id));

    const deleteBtn = document.createElement("button");
    deleteBtn.type = "button";
    deleteBtn.className = "icon-btn";
    deleteBtn.innerHTML = ICON_TRASH;
    deleteBtn.title = "Xóa cuộc trò chuyện này";
    deleteBtn.addEventListener("click", () => deleteConversation(conv.id));

    item.appendChild(selectBtn);
    item.appendChild(deleteBtn);
    list.appendChild(item);
  }
}

// ---------- conversations ----------

async function refreshConversations() {
  state.conversations = await api("/api/conversations");
  renderConversationList();
}

async function selectConversation(id) {
  const conv = await api(`/api/conversations/${id}`);
  state.activeId = conv.id;
  state.maxTurns = conv.max_turns;
  $("active-title").textContent = conv.title;
  $("rename-input").value = conv.title;
  renderMessages(conv.messages);
  updateMemoryCounter(conv.turn_count);
  renderConversationList();
}

async function createConversation() {
  const conv = await api("/api/conversations", {
    method: "POST",
    body: JSON.stringify({}),
  });
  await refreshConversations();
  await selectConversation(conv.id);
}

async function deleteConversation(id) {
  if (!confirm("Xóa cuộc trò chuyện này?")) return;
  await api(`/api/conversations/${id}`, { method: "DELETE" });
  await refreshConversations();
  if (state.activeId === id) {
    if (state.conversations.length > 0) {
      await selectConversation(state.conversations[0].id);
    } else {
      await createConversation();
    }
  }
}

// ---------- config & status ----------

async function loadConfig() {
  const cfg = await api("/api/config");
  state.maxTurns = cfg.max_history_turns;
  $("llm-model-input").value = cfg.llm_model;
  $("kg-embedding-model").textContent = cfg.kg_embedding_model;
  $("retrieval-select").value = cfg.retrieval_mode;
  $("topk-range").value = cfg.top_k;
  $("topk-value").textContent = cfg.top_k;
  if (cfg.has_api_key) {
    $("api-key-input").placeholder = "Đã cấu hình trong .env";
  }
  updateMemoryCounter(0);
}

const STATUS_LABELS = {
  ready: "Sẵn sàng",
  loading: "Đang nạp",
  error: "Lỗi",
  missing: "Thiếu dữ liệu",
};

async function loadStatus() {
  const stats = await api("/api/status");
  const ok = stats.state === "ready";
  const stat = (value, label) =>
    `<div class="stat"><span class="stat-num">${escapeHtml(Number(value || 0).toLocaleString("vi-VN"))}</span><span class="stat-label">${label}</span></div>`;
  $("status-info").innerHTML =
    `<span class="status-badge ${ok ? "ok" : "todo"}"><span class="dot"></span>Knowledge graph: ${escapeHtml(STATUS_LABELS[stats.state] || stats.state)}</span>` +
    `<div class="stat-grid">` +
    stat(stats.doc_count, "Tài liệu") +
    stat(stats.chunk_count, "Chunks") +
    stat(stats.entity_count, "Thực thể") +
    stat(stats.relation_count, "Quan hệ") +
    `</div>` +
    `<div class="collection-name" title="${escapeAttr(stats.kg_working_dir)}">${escapeHtml(stats.kg_working_dir)}</div>`;
  $("status-warning").hidden = ok;
  $("status-warning-text").textContent = stats.detail || "Knowledge graph chưa sẵn sàng.";

  clearTimeout(state.statusTimer);
  if (stats.state === "loading") {
    state.statusTimer = setTimeout(() => loadStatus().catch(() => {}), 4000);
  }
}

// ---------- chat ----------

async function sendChat(message) {
  const assistantEl = addMessage("assistant", "");
  state.streaming = true;
  $("send-btn").disabled = true;
  let answer = "";
  let doneData = null;
  try {
    const resp = await fetch(`${API_BASE}/api/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        conversation_id: state.activeId,
        config: currentConfig(),
      }),
    });
    await readSse(resp, (event, data) => {
      if (event === "token") {
        answer += data.token;
        assistantEl.textContent = answer;
        $("messages").scrollTop = $("messages").scrollHeight;
      } else if (event === "done") {
        doneData = data;
      } else if (event === "error") {
        throw new Error(data.detail || "Lỗi không xác định");
      }
    });
    if (doneData) {
      loadStatus().catch(() => {});
      state.activeId = doneData.conversation_id;
      assistantEl.classList.add("md-content");
      assistantEl.innerHTML = renderAssistant(doneData.answer, doneData.citations, {
        entities: doneData.entities,
        relations: doneData.relations,
      });
      updateMemoryCounter(doneData.turn_count);
      await refreshConversations();
      const conv = state.conversations.find((c) => c.id === state.activeId);
      if (conv) {
        $("active-title").textContent = conv.title;
        $("rename-input").value = conv.title;
      }
      renderConversationList();
    }
  } catch (err) {
    assistantEl.remove();
    addError(err.message);
  } finally {
    state.streaming = false;
    $("send-btn").disabled = false;
    $("messages").scrollTop = $("messages").scrollHeight;
  }
}

// ---------- wiring ----------

function init() {
  initGraphView();

  $("new-conversation-btn").addEventListener("click", () =>
    createConversation().catch((e) => addError(e.message))
  );

  $("rename-btn").addEventListener("click", async () => {
    const title = $("rename-input").value.trim();
    if (!title || !state.activeId) return;
    try {
      const conv = await api(`/api/conversations/${state.activeId}`, {
        method: "PATCH",
        body: JSON.stringify({ title }),
      });
      $("active-title").textContent = conv.title;
      await refreshConversations();
      renderConversationList();
    } catch (err) {
      addError(err.message);
    }
  });

  $("clear-messages-btn").addEventListener("click", async () => {
    if (!state.activeId) return;
    try {
      const conv = await api(`/api/conversations/${state.activeId}/messages/clear`, {
        method: "POST",
        body: JSON.stringify({}),
      });
      renderMessages(conv.messages);
      updateMemoryCounter(conv.turn_count);
    } catch (err) {
      addError(err.message);
    }
  });

  $("topk-range").addEventListener("input", (e) => {
    $("topk-value").textContent = e.target.value;
  });

  $("messages").addEventListener("click", (e) => {
    const btn = e.target.closest(".citation-item");
    if (btn) openCitationPreview(btn).catch(() => {});
  });
  $("citation-close-btn").addEventListener("click", closeCitationPreview);
  $("citation-modal").addEventListener("click", (e) => {
    if (e.target === $("citation-modal")) closeCitationPreview();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("citation-modal").hidden) closeCitationPreview();
  });

  document.querySelectorAll(".suggestion-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const question = btn.dataset.question;
      if (!question || state.streaming) return;
      $("chat-input").value = question;
      $("chat-form").requestSubmit();
    });
  });

  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("chat-input");
    const message = input.value.trim();
    if (!message || state.streaming) return;
    input.value = "";
    addMessage("user", message);
    sendChat(message);
  });

  (async () => {
    try {
      await loadConfig();
      await loadStatus();
      await refreshConversations();
      if (state.conversations.length > 0) {
        await selectConversation(state.conversations[0].id);
      } else {
        await createConversation();
      }
    } catch (err) {
      addError(`Không kết nối được tới backend (${API_BASE || location.origin}): ${err.message}`);
    }
  })();
}

document.addEventListener("DOMContentLoaded", init);
