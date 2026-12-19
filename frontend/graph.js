"use strict";

/*
 * Knowledge-graph explorer: the "Đồ thị tri thức" tab and the
 * "Xem trên đồ thị" button under each answer.
 *
 * Uses helpers from app.js ($, api, escapeHtml, escapeAttr) and the vendored
 * vis-network build (frontend/vendor/vis-network.min.js), loaded on first use
 * so the chat page does not pay for it.
 */

const ENTITY_TYPES = {
  disease: { label: "Bệnh", color: "#ef4444" },
  pathogen: { label: "Tác nhân gây bệnh", color: "#b45309" },
  drug: { label: "Thuốc", color: "#2563eb" },
  drugclass: { label: "Nhóm thuốc", color: "#0ea5e9" },
  mechanism: { label: "Cơ chế", color: "#8b5cf6" },
  adverseeffect: { label: "Tác dụng phụ", color: "#f97316" },
  treatmentregimen: { label: "Phác đồ", color: "#10b981" },
  symptomorsign: { label: "Triệu chứng", color: "#ec4899" },
  patientgroup: { label: "Nhóm bệnh nhân", color: "#a855f7" },
  diagnostictest: { label: "Xét nghiệm", color: "#14b8a6" },
  anatomy: { label: "Giải phẫu", color: "#84cc16" },
  guideline: { label: "Hướng dẫn", color: "#6366f1" },
  organization: { label: "Tổ chức", color: "#64748b" },
  other: { label: "Khác", color: "#94a3b8" },
};

const OVERVIEW_LABEL = "*";
const LABEL_MAX_CHARS = 28;

const graphState = {
  network: null,
  nodes: null, // vis.DataSet of drawn nodes
  edges: null, // vis.DataSet of drawn edges
  info: new Map(), // node id -> {type, description, files, degree}
  edgeInfo: new Map(), // edge id -> {source, target, description, keywords, files}
  answerGraphs: new Map(), // data-graph-id -> {entities, relations} of one answer
  nextAnswerId: 1,
  visPromise: null,
  labelTimer: null,
  loadedOnce: false,
};

function entityType(type) {
  const key = String(type || "other").toLowerCase();
  return ENTITY_TYPES[key] ? key : "other";
}

/** One id per undirected pair, so an answer's edge and LightRAG's copy of it do not both draw. */
function edgeKey(source, target) {
  return source < target ? `${source}\u0000${target}` : `${target}\u0000${source}`;
}

function shortLabel(text) {
  const value = String(text || "");
  return value.length > LABEL_MAX_CHARS ? `${value.slice(0, LABEL_MAX_CHARS - 1)}…` : value;
}

function loadVis() {
  if (window.vis) return Promise.resolve(window.vis);
  if (!graphState.visPromise) {
    graphState.visPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "vendor/vis-network.min.js";
      script.onload = () => resolve(window.vis);
      script.onerror = () => {
        graphState.visPromise = null;
        reject(new Error("Không tải được thư viện vẽ đồ thị (vendor/vis-network.min.js)."));
      };
      document.head.appendChild(script);
    });
  }
  return graphState.visPromise;
}

// ---------- tabs ----------

function switchView(view) {
  const isGraph = view === "graph";
  // #graph in the URL reopens this tab after a reload (handy for demos).
  if (!isGraph) history.replaceState(null, "", location.pathname + location.search);
  else if (!location.hash.startsWith("#graph")) history.replaceState(null, "", "#graph");
  $("graph-view").hidden = !isGraph;
  document.querySelector(".messages-wrap").hidden = isGraph;
  $("chat-form").hidden = isGraph;
  for (const tab of document.querySelectorAll(".view-tab")) {
    const active = tab.dataset.view === view;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  }
  if (isGraph && graphState.network) {
    // The canvas had zero size while hidden.
    requestAnimationFrame(() => graphState.network.redraw());
  }
}

async function openGraphTab(label) {
  switchView("graph");
  if (label) {
    $("graph-label-input").value = label;
    await loadSubgraph(label);
  } else if (!graphState.loadedOnce) {
    await loadSubgraph(OVERVIEW_LABEL);
  }
}

// ---------- drawing ----------

function setOverlay(html) {
  const overlay = $("graph-overlay");
  overlay.hidden = !html;
  overlay.innerHTML = html || "";
}

function setCaption(text) {
  $("graph-caption").textContent = text;
}

function nodeSize(degree) {
  return Math.min(8 + Math.sqrt(degree || 0) * 2.5, 30);
}

function toVisNode(node) {
  const type = entityType(node.type);
  const color = ENTITY_TYPES[type].color;
  return {
    id: node.id,
    label: shortLabel(node.id),
    size: nodeSize(node.degree),
    color: { background: color, border: color, highlight: { background: color, border: "#111827" } },
  };
}

function toVisEdge(edge) {
  return {
    id: edgeKey(edge.source, edge.target),
    from: edge.source,
    to: edge.target,
    width: Math.min(1 + Math.log1p(edge.weight || 1) * 0.6, 4),
  };
}

async function ensureNetwork() {
  if (graphState.network) return graphState.network;
  const vis = await loadVis();
  graphState.nodes = new vis.DataSet();
  graphState.edges = new vis.DataSet();
  const network = new vis.Network(
    $("graph-canvas"),
    { nodes: graphState.nodes, edges: graphState.edges },
    {
      nodes: {
        shape: "dot",
        borderWidth: 1.5,
        font: { size: 12, color: "#1f2937", strokeWidth: 3, strokeColor: "#ffffff" },
      },
      edges: {
        color: { color: "#cbd5e1", highlight: "#4f46e5", hover: "#818cf8" },
        smooth: false,
        selectionWidth: 2,
      },
      physics: {
        solver: "forceAtlas2Based",
        forceAtlas2Based: { gravitationalConstant: -60, springLength: 140, avoidOverlap: 0.4 },
        stabilization: { iterations: 250, fit: true },
      },
      interaction: { hover: true, tooltipDelay: 150, hideEdgesOnDrag: true },
    }
  );
  // Stop the simulation once laid out so large graphs stay responsive.
  network.on("stabilizationIterationsDone", () => network.setOptions({ physics: false }));
  network.on("click", (params) => {
    if (params.nodes.length) showNodeDetails(params.nodes[0]);
    else if (params.edges.length) showEdgeDetails(params.edges[0]);
  });
  network.on("doubleClick", (params) => {
    if (params.nodes.length) expandNode(params.nodes[0]).catch(() => {});
  });
  graphState.network = network;
  return network;
}

function storeGraph(graph) {
  for (const node of graph.nodes) {
    const previous = graphState.info.get(node.id);
    graphState.info.set(node.id, {
      type: entityType(node.type),
      description: node.description || previous?.description || "",
      files: node.files?.length ? node.files : previous?.files || [],
      degree: Math.max(node.degree || 0, previous?.degree || 0),
    });
  }
  for (const edge of graph.edges) {
    graphState.edgeInfo.set(edgeKey(edge.source, edge.target), edge);
  }
}

function renderLegend() {
  const counts = new Map();
  for (const id of graphState.nodes.getIds()) {
    const type = graphState.info.get(id)?.type || "other";
    counts.set(type, (counts.get(type) || 0) + 1);
  }
  $("graph-legend").innerHTML = [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(
      ([type, n]) =>
        `<span class="legend-item"><span class="legend-dot" style="background:${ENTITY_TYPES[type].color}"></span>${escapeHtml(ENTITY_TYPES[type].label)} <b>${n}</b></span>`
    )
    .join("");
}

async function drawGraph(graph, { merge = false, focus = null } = {}) {
  const network = await ensureNetwork();
  if (!merge) {
    graphState.nodes.clear();
    graphState.edges.clear();
    graphState.info.clear();
    graphState.edgeInfo.clear();
  }
  storeGraph(graph);
  graphState.nodes.update(graph.nodes.map(toVisNode));
  graphState.edges.update(graph.edges.map(toVisEdge));
  renderLegend();
  network.setOptions({ physics: { enabled: true } });
  network.stabilize(merge ? 120 : 250);
  if (focus && graphState.nodes.get(focus)) {
    network.selectNodes([focus]);
    showNodeDetails(focus);
  }
  graphState.loadedOnce = true;
}

function graphCaption(title, graph) {
  const truncated = graph.is_truncated ? " · đã cắt bớt theo số nút tối đa" : "";
  return `${title}: ${graph.nodes.length} thực thể · ${graph.edges.length} quan hệ${truncated}`;
}

async function fetchSubgraph(label, depth, maxNodes) {
  const params = new URLSearchParams({ label, max_depth: depth, max_nodes: maxNodes });
  return api(`/api/graph/subgraph?${params.toString()}`);
}

async function loadSubgraph(label) {
  const depth = $("graph-depth").value;
  const maxNodes = $("graph-max-nodes").value;
  setOverlay('<span class="spinner"></span><span>Đang tải đồ thị…</span>');
  try {
    const graph = await fetchSubgraph(label, depth, maxNodes);
    await drawGraph(graph, { focus: label === OVERVIEW_LABEL ? null : label });
    const title = label === OVERVIEW_LABEL ? "Tổng quan (thực thể nhiều liên kết nhất)" : `Quanh “${label}”`;
    setCaption(graphCaption(title, graph));
    setOverlay(graph.nodes.length ? "" : '<p class="graph-empty">Không có dữ liệu để hiển thị.</p>');
  } catch (err) {
    setOverlay(`<p class="preview-error">Không tải được đồ thị: ${escapeHtml(err.message)}</p>`);
  }
}

async function expandNode(id) {
  setOverlay('<span class="spinner"></span><span>Đang mở rộng…</span>');
  try {
    const graph = await fetchSubgraph(id, 1, $("graph-max-nodes").value);
    await drawGraph(graph, { merge: true, focus: id });
    setCaption(
      `${graphState.nodes.length} thực thể · ${graphState.edges.length} quan hệ (đã mở rộng “${id}”)`
    );
    setOverlay("");
  } catch (err) {
    setOverlay(`<p class="preview-error">Không mở rộng được: ${escapeHtml(err.message)}</p>`);
  }
}

/** Fill type/description/sources from the KG for nodes the answer only named. */
async function fillEntityDetails(nodes) {
  const params = new URLSearchParams();
  for (const node of nodes) params.append("name", node.id);
  if (![...params.keys()].length) return;
  try {
    const found = await api(`/api/graph/entities?${params.toString()}`);
    const byId = new Map(found.map((n) => [n.id, n]));
    for (const node of nodes) {
      const stored = byId.get(node.id);
      if (!stored) continue;
      node.type = stored.type;
      node.description = node.description || stored.description;
      node.files = stored.files;
    }
  } catch {
    // Older answers may name entities no longer in the graph; draw what we have.
  }
}

/** Draw the entities and relations one answer used, without calling the backend. */
async function showAnswerGraph(answerGraph) {
  switchView("graph");
  const nodes = new Map();
  const degree = new Map();
  for (const r of answerGraph.relations || []) {
    degree.set(r.source, (degree.get(r.source) || 0) + 1);
    degree.set(r.target, (degree.get(r.target) || 0) + 1);
  }
  for (const e of answerGraph.entities || []) {
    nodes.set(e.name, { id: e.name, type: e.type, description: e.description, files: [] });
  }
  for (const r of answerGraph.relations || []) {
    for (const name of [r.source, r.target]) {
      if (!nodes.has(name)) nodes.set(name, { id: name, type: "other", description: "", files: [] });
    }
  }
  const graph = {
    nodes: [...nodes.values()].map((n) => ({ ...n, degree: degree.get(n.id) || 0 })),
    edges: (answerGraph.relations || []).map((r) => ({
      id: edgeKey(r.source, r.target),
      source: r.source,
      target: r.target,
      description: r.description,
      keywords: r.keywords,
      weight: 1,
      files: [],
    })),
    is_truncated: false,
  };
  setOverlay('<span class="spinner"></span><span>Đang tải đồ thị…</span>');
  try {
    await fillEntityDetails(graph.nodes);
    setOverlay("");
    await drawGraph(graph);
    setCaption(graphCaption("Thực thể & quan hệ của câu trả lời", graph));
    $("graph-details").innerHTML =
      '<p class="graph-hint">Đây là phần đồ thị mà câu trả lời đã dùng. Bấm đúp vào một nút để xem thêm liên kết của nó trong toàn bộ knowledge graph.</p>';
  } catch (err) {
    setOverlay(`<p class="preview-error">${escapeHtml(err.message)}</p>`);
  }
}

// ---------- details panel ----------

function filesHtml(files) {
  if (!files || files.length === 0) return "";
  const items = files.map((f) => `<li>${escapeHtml(f)}</li>`).join("");
  return `<div class="kg-subtitle">Nguồn tài liệu (${files.length})</div><ul class="graph-files">${items}</ul>`;
}

function showNodeDetails(id) {
  const info = graphState.info.get(id) || { type: "other", description: "", files: [], degree: 0 };
  const type = ENTITY_TYPES[info.type];
  const neighbours = graphState.network ? graphState.network.getConnectedNodes(id).length : 0;
  $("graph-details").innerHTML =
    `<h3 class="graph-title">${escapeHtml(id)}</h3>` +
    `<span class="graph-type" style="background:${type.color}">${escapeHtml(type.label)}</span>` +
    `<p class="graph-meta">${neighbours} liên kết đang hiển thị</p>` +
    (info.description
      ? `<p class="graph-desc">${escapeHtml(info.description)}</p>`
      : '<p class="graph-desc muted-text">Chưa có mô tả (bấm “Tập trung” để tải từ đồ thị).</p>') +
    filesHtml(info.files) +
    `<div class="graph-actions">` +
    `<button type="button" data-graph-action="focus" data-entity="${escapeAttr(id)}">Tập trung</button>` +
    `<button type="button" data-graph-action="expand" data-entity="${escapeAttr(id)}">Mở rộng</button>` +
    `</div>`;
}

function showEdgeDetails(edgeId) {
  const edge = graphState.edgeInfo.get(edgeId);
  if (!edge) return;
  $("graph-details").innerHTML =
    `<h3 class="graph-title">${escapeHtml(edge.source)} → ${escapeHtml(edge.target)}</h3>` +
    (edge.keywords ? `<p class="graph-meta">${escapeHtml(edge.keywords)}</p>` : "") +
    (edge.description ? `<p class="graph-desc">${escapeHtml(edge.description)}</p>` : "") +
    filesHtml(edge.files);
}

// ---------- search ----------

async function refreshLabelOptions(query) {
  try {
    const params = new URLSearchParams({ q: query, limit: 20 });
    const labels = await api(`/api/graph/labels?${params.toString()}`);
    $("graph-label-options").innerHTML = labels
      .map((label) => `<option value="${escapeAttr(label)}"></option>`)
      .join("");
  } catch {
    // Suggestions are optional; the search still works without them.
  }
}

// ---------- wiring ----------

/** Register an answer's graph so its "Xem trên đồ thị" button can find it. */
function registerAnswerGraph(answerGraph) {
  const id = String(graphState.nextAnswerId++);
  graphState.answerGraphs.set(id, answerGraph);
  return id;
}

function initGraphView() {
  for (const tab of document.querySelectorAll(".view-tab")) {
    tab.addEventListener("click", () => {
      if (tab.dataset.view === "graph") openGraphTab().catch(() => {});
      else switchView("chat");
    });
  }

  $("graph-toolbar").addEventListener("submit", (e) => {
    e.preventDefault();
    const label = $("graph-label-input").value.trim();
    loadSubgraph(label || OVERVIEW_LABEL);
  });
  $("graph-overview-btn").addEventListener("click", () => {
    $("graph-label-input").value = "";
    loadSubgraph(OVERVIEW_LABEL);
  });
  $("graph-fit-btn").addEventListener("click", () => graphState.network?.fit({ animation: true }));
  $("graph-label-input").addEventListener("focus", () => {
    if (!$("graph-label-options").children.length) refreshLabelOptions("");
  });
  $("graph-label-input").addEventListener("input", (e) => {
    clearTimeout(graphState.labelTimer);
    graphState.labelTimer = setTimeout(() => refreshLabelOptions(e.target.value.trim()), 250);
  });

  $("graph-details").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-graph-action]");
    if (!btn) return;
    const id = btn.dataset.entity;
    if (btn.dataset.graphAction === "expand") expandNode(id).catch(() => {});
    else {
      $("graph-label-input").value = id;
      loadSubgraph(id);
    }
  });

  // #graph opens the overview, #graph=<entity> opens that entity's neighbourhood.
  const hash = decodeURIComponent(location.hash.slice(1));
  if (hash === "graph" || hash.startsWith("graph=")) {
    openGraphTab(hash.slice("graph=".length) || null).catch(() => {});
  }

  // Buttons rendered under answers (see renderGraph in app.js).
  $("messages").addEventListener("click", (e) => {
    const open = e.target.closest(".kg-open-graph");
    if (open) {
      const answerGraph = graphState.answerGraphs.get(open.dataset.graphId);
      if (answerGraph) showAnswerGraph(answerGraph);
      return;
    }
    const entity = e.target.closest(".kg-entity[data-entity]");
    if (entity) openGraphTab(entity.dataset.entity).catch(() => {});
  });
}
