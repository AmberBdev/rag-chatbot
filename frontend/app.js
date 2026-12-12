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

// ---------- helpers ----------

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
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
    source_filter: $("source-filter").value || null,
  };
}

function updateMemoryCounter(turnCount) {
  $("memory-counter").textContent =
    `🧠 Bộ nhớ hội thoại: đang nhớ ${turnCount}/${state.maxTurns} lượt`;
}

// ---------- rendering ----------

function renderCitations(citations) {
  if (!citations || citations.length === 0) return "";
  const items = citations
    .map(
      (c) =>
        `<li><strong>[${escapeHtml(c.source)} – trang ${escapeHtml(c.page)}]</strong> — <em>${escapeHtml(c.snippet)}</em></li>`
    )
    .join("");
  return `<details class="citations"><summary>Nguồn trích dẫn (${citations.length})</summary><ul>${items}</ul></details>`;
}

function addMessage(role, content, citations = []) {
  const el = document.createElement("div");
  el.className = `message ${role}`;
  el.innerHTML = escapeHtml(content) + renderCitations(citations);
  $("messages").appendChild(el);
  $("messages").scrollTop = $("messages").scrollHeight;
  return el;
}

function addError(message) {
  const el = document.createElement("div");
  el.className = "message error";
  el.textContent = message;
  $("messages").appendChild(el);
  $("messages").scrollTop = $("messages").scrollHeight;
}

function renderMessages(messages) {
  $("messages").innerHTML = "";
  for (const msg of messages || []) {
    addMessage(msg.role, msg.content, msg.citations || []);
  }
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
    selectBtn.textContent = (conv.id === state.activeId ? "▶ " : "") + conv.title;
    selectBtn.addEventListener("click", () => selectConversation(conv.id));

    const deleteBtn = document.createElement("button");
    deleteBtn.type = "button";
    deleteBtn.textContent = "🗑️";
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
  $("active-title").textContent = `💬 ${conv.title}`;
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
  $("topk-range").value = cfg.top_k;
  $("topk-value").textContent = cfg.top_k;
  if (cfg.has_api_key) {
    $("api-key-input").placeholder = "Đã cấu hình trong .env (để trống để dùng)";
  }
  updateMemoryCounter(0);
}

async function loadStatus() {
  const emb = $("embedding-model-input").value.trim();
  const path = emb ? `/api/status?embedding_model=${encodeURIComponent(emb)}` : "/api/status";
  const stats = await api(path);

  $("status-info").textContent =
    `Collection: ${stats.collection_id}\n` +
    `Đã index: ${stats.file_count} file · ${stats.page_count} trang · ${stats.chunk_count} chunks`;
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
    for (const f of body.saved || []) lines.push(`✅ Đã lưu ${f.name}.`);
    for (const f of body.rejected || []) lines.push(`❌ ${f.name}: ${f.error}`);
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
      assistantEl.innerHTML =
        escapeHtml(doneData.answer) + renderCitations(doneData.citations);
      updateMemoryCounter(doneData.turn_count);
      await refreshConversations();
      const conv = state.conversations.find((c) => c.id === state.activeId);
      if (conv) {
        $("active-title").textContent = `💬 ${conv.title}`;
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
      $("active-title").textContent = `💬 ${conv.title}`;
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
