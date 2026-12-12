"use strict";

/*
 * RAG PDF Chatbot frontend — talks to the FastAPI backend in ../backend.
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
};

const $ = (id) => document.getElementById(id);

const ICON_CHAT =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/></svg>';
const ICON_TRASH =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>';
const ICON_BOOK =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 4h6a4 4 0 0 1 4 4v12a3 3 0 0 0-3-3H2z"/><path d="M22 4h-6a4 4 0 0 0-4 4v12a3 3 0 0 1 3-3h7z"/></svg>';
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
    openrouter_embedding_model: $("embedding-model-input").value.trim() || null,
    retrieval_mode: $("retrieval-select").value,
    top_k: Number($("topk-range").value),
    use_rerank: $("rerank-toggle").checked,
    source_filter: $("source-filter").value || null,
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

function renderCitations(citations) {
  if (!citations || citations.length === 0) return "";
  const items = citations
    .map(
      (c) =>
        `<li><button type="button" class="citation-item" title="Trang ${escapeHtml(c.page)} — bấm để xem đoạn trích" data-rel-path="${escapeAttr(c.rel_path || c.source)}" data-page="${escapeHtml(c.page)}" data-chunk-id="${escapeAttr(c.chunk_id || "")}" data-source="${escapeAttr(c.source)}" data-snippet="${escapeAttr((c.snippet || "").slice(0, 300))}">${ICON_FILE}<span class="citation-file">${escapeHtml(c.source)}</span></button></li>`
    )
    .join("");
  return `<details class="citations"><summary>${ICON_BOOK} Nguồn trích dẫn (${citations.length})</summary><ul>${items}</ul></details>`;
}

async function openCitationPreview(target) {
  const modal = $("citation-modal");
  const body = $("citation-modal-body");
  const relPath = target.dataset.relPath || "";
  const page = Number(target.dataset.page || 1);
  $("citation-modal-title").textContent = target.dataset.source || relPath;
  $("citation-modal-subtitle").textContent = `Trang ${page}`;
  body.innerHTML =
    '<div class="preview-loading"><span class="spinner"></span><span>Đang tải bản xem trước…</span></div>';
  modal.hidden = false;
  document.body.style.overflow = "hidden";
  $("citation-close-btn").focus();

  const params = new URLSearchParams({ rel_path: relPath, page: String(page) });
  if (target.dataset.chunkId) params.set("chunk_id", target.dataset.chunkId);
  if (target.dataset.snippet) params.set("snippet", target.dataset.snippet);
  try {
    const data = await api(`/api/documents/preview?${params.toString()}`);
    $("citation-modal-title").textContent = data.source;
    $("citation-modal-subtitle").textContent = `Trang ${data.page} · ${data.rel_path}`;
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

function addMessage(role, content, citations = []) {
  const el = document.createElement("div");
  el.className = `message ${role}`;
  if (role === "assistant" && content) {
    el.classList.add("md-content");
    el.innerHTML = renderMarkdown(content) + renderCitations(citations);
  } else {
    el.innerHTML = escapeHtml(content) + renderCitations(citations);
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
    addMessage(msg.role, msg.content, msg.citations || []);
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
  $("embedding-model-input").value = cfg.embedding_model;
  $("retrieval-select").value = cfg.retrieval_mode;
  $("rerank-toggle").checked = Boolean(cfg.use_rerank);
  $("topk-range").value = cfg.top_k;
  $("topk-value").textContent = cfg.top_k;
  if (cfg.has_api_key) {
    $("api-key-input").placeholder = "Đã cấu hình trong .env";
  }
  updateMemoryCounter(0);
}

async function loadStatus() {
  const emb = $("embedding-model-input").value.trim();
  const path = emb ? `/api/status?embedding_model=${encodeURIComponent(emb)}` : "/api/status";
  const stats = await api(path);

  $("status-info").innerHTML =
    `<span class="status-badge ${stats.exists ? "ok" : "todo"}"><span class="dot"></span>${stats.exists ? "Đã index" : "Chưa index"}</span>` +
    `<div class="stat-grid">` +
    `<div class="stat"><span class="stat-num">${escapeHtml(String(stats.file_count))}</span><span class="stat-label">File</span></div>` +
    `<div class="stat"><span class="stat-num">${escapeHtml(String(stats.page_count))}</span><span class="stat-label">Trang</span></div>` +
    `<div class="stat"><span class="stat-num">${escapeHtml(String(stats.chunk_count))}</span><span class="stat-label">Chunks</span></div>` +
    `</div>` +
    `<div class="collection-name" title="${escapeHtml(stats.collection_id)}">${escapeHtml(stats.collection_id)}</div>`;
  $("status-warning").hidden = stats.exists;

  const filter = $("source-filter");
  const current = filter.value;
  filter.innerHTML = '<option value="">(Tất cả tài liệu)</option>';
  for (const file of stats.files) {
    const opt = document.createElement("option");
    opt.value = file;
    opt.textContent = file;
    filter.appendChild(opt);
  }
  filter.value = current;
}

// ---------- documents ----------

async function uploadPdfs() {
  const input = $("file-input");
  if (!input.files || input.files.length === 0) {
    $("upload-result").textContent = "Chưa chọn file PDF nào.";
    return;
  }
  const form = new FormData();
  for (const file of input.files) form.append("files", file);

  $("upload-btn").disabled = true;
  try {
    const resp = await fetch(`${API_BASE}/api/documents/upload`, {
      method: "POST",
      body: form,
    });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || `HTTP ${resp.status}`);
    const lines = [];
    for (const f of body.saved || []) lines.push(`✓ Đã lưu ${f.name}.`);
    for (const f of body.rejected || []) lines.push(`✕ ${f.name}: ${f.error}`);
    if (lines.length) lines.push("Nhấn Index tài liệu để cập nhật.");
    $("upload-result").textContent = lines.join("\n");
    input.value = "";
  } catch (err) {
    $("upload-result").textContent = `Lỗi khi upload: ${err.message}`;
  } finally {
    $("upload-btn").disabled = false;
  }
}

async function runIngest(reset) {
  const progress = $("ingest-progress");
  const status = $("ingest-status");
  progress.hidden = false;
  progress.value = 0;
  status.textContent = "Đang chuẩn bị index…";
  $("index-btn").disabled = true;
  $("reset-index-btn").disabled = true;
  try {
    const resp = await fetch(`${API_BASE}/api/documents/ingest/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reset, config: currentConfig() }),
    });
    await readSse(resp, (event, data) => {
      if (event === "progress") {
        progress.max = Math.max(1, data.total);
        progress.value = data.current;
        status.textContent = `[${data.current}/${data.total}] ${data.rel_path}`;
      } else if (event === "done") {
        status.textContent =
          `Xong! Mới: ${data.indexed_files}, Bỏ qua: ${data.skipped_files}, ` +
          `Lỗi: ${data.failed_files.length}, Chunks: ${data.total_chunks} (${Number(data.elapsed_seconds).toFixed(1)}s)`;
      } else if (event === "error") {
        status.textContent = `Lỗi khi index: ${data.detail}`;
      }
    });
  } catch (err) {
    status.textContent = `Lỗi khi index: ${err.message}`;
  } finally {
    progress.hidden = true;
    $("index-btn").disabled = false;
    $("reset-index-btn").disabled = false;
    await loadStatus().catch(() => {});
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
      state.activeId = doneData.conversation_id;
      assistantEl.classList.add("md-content");
      assistantEl.innerHTML =
        renderMarkdown(doneData.answer) + renderCitations(doneData.citations);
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

  $("embedding-model-input").addEventListener("change", () =>
    loadStatus().catch((e) => addError(e.message))
  );

  $("upload-btn").addEventListener("click", uploadPdfs);
  $("index-btn").addEventListener("click", () => runIngest(false));
  $("reset-index-btn").addEventListener("click", () => {
    if (confirm("Xóa toàn bộ collection và index lại từ đầu?")) runIngest(true);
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
