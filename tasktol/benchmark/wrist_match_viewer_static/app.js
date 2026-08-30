"use strict";

const $ = selector => document.querySelector(selector);
const state = {catalog: null, run: null, task: null, seed: null, data: null, index: 0, timer: null};
const COLORS = {
  withPrediction: "#ff766f", withTruth: "#ffb0aa",
  withoutPrediction: "#57a8ff", withoutTruth: "#a5d1ff",
  accent: "#66e0bd", warning: "#ffb451", grid: "#263340", muted: "#8fa0ad",
};
const NS = "http://www.w3.org/2000/svg";

function svgElement(name, attributes = {}, text = "") {
  const node = document.createElementNS(NS, name);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
  if (text) node.textContent = text;
  return node;
}

async function fetchJSON(url) {
  const response = await fetch(url);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
  return payload;
}

function showError(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(showError.timer);
  showError.timer = setTimeout(() => toast.classList.remove("show"), 5000);
}

function setOptions(select, items, value, label) {
  select.replaceChildren(...items.map(item => new Option(label(item), value(item))));
}

function selectedRun() {
  return state.catalog.runs.find(item => item.path === $("#runSelect").value);
}

function selectedTask() {
  return selectedRun()?.tasks.find(item => item.directory === $("#taskSelect").value);
}

function populateTasks(preferred) {
  const run = selectedRun();
  setOptions($("#taskSelect"), run.tasks, item => item.directory, item => `${item.task_id} · ${item.task_name}`);
  if (run.tasks.some(item => item.directory === preferred)) $("#taskSelect").value = preferred;
  populateSeeds();
}

function populateSeeds(preferred) {
  const task = selectedTask();
  setOptions($("#seedSelect"), task.seeds, String, String);
  if (task.seeds.includes(Number(preferred))) $("#seedSelect").value = String(preferred);
}

function query(values) { return new URLSearchParams(values).toString(); }

async function loadPair() {
  stopPlayback();
  state.run = $("#runSelect").value;
  state.task = $("#taskSelect").value;
  state.seed = Number($("#seedSelect").value);
  const base = {run: state.run, task: state.task, seed: state.seed};
  try {
    state.data = await fetchJSON(`/api/pair?${query(base)}`);
    state.index = 0;
    $("#withoutVideo").src = `/media?${query({...base, condition: "no_tolerance"})}`;
    $("#withVideo").src = `/media?${query({...base, condition: "with_tolerance"})}`;
    $("#withoutVideo").load();
    $("#withVideo").load();
    $("#timeline").max = Math.max(0, state.data.records.length - 1);
    $("#timeline").value = 0;
    $("#emptyState").classList.add("hidden");
    $("#content").classList.remove("hidden");
    const summary = state.data.matching_summary;
    $("#pairSummary").textContent = `${state.data.records.length} 帧 · |偏移| P95 ${Number(summary.p95_absolute_frame_offset).toFixed(1)} 帧 · 边界命中 ${summary.radius_limit_hits} 帧`;
    renderFrame(0, true);
    const url = new URL(location.href);
    Object.entries(base).forEach(([key, value]) => url.searchParams.set(key, value));
    history.replaceState(null, "", url);
  } catch (error) { showError(error.message); }
}

function seekVideo(video, frame) {
  const fps = Number(state.data?.frequency_hz || 10);
  const target = Math.max(0, frame / fps + 0.001);
  video.dataset.pendingTime = String(target);
  if (!Number.isFinite(video.duration)) return;
  video.currentTime = Math.min(target, Math.max(0, video.duration - 0.001));
}

function applyPendingSeek(video) {
  const target = Number(video.dataset.pendingTime);
  if (!Number.isFinite(target) || !Number.isFinite(video.duration)) return;
  video.currentTime = Math.min(target, Math.max(0, video.duration - 0.001));
}

function actionDigits(index) { return index === 6 ? 4 : 6; }
function number(value, digits = 6) { return Number(value).toFixed(digits); }

function renderValues(record) {
  const body = $("#actionValues");
  body.replaceChildren(...state.data.action_labels.map((label, dimension) => {
    const a = record.no_tolerance;
    const b = record.with_tolerance;
    const row = document.createElement("tr");
    const values = [
      label,
      number(a.prediction[dimension], actionDigits(dimension)),
      number(a.nominal_action[dimension], actionDigits(dimension)),
      number(a.prediction_error[dimension], actionDigits(dimension)),
      number(b.prediction[dimension], actionDigits(dimension)),
      number(b.nominal_action[dimension], actionDigits(dimension)),
      number(b.prediction_error[dimension], actionDigits(dimension)),
      number(a.prediction[dimension] - b.prediction[dimension], actionDigits(dimension)),
    ];
    values.forEach((value, column) => {
      const cell = document.createElement(column === 0 ? "th" : "td");
      cell.textContent = value;
      if (column === 1) cell.className = "a";
      if (column === 4) cell.className = "b";
      if ([3, 6, 7].includes(column)) cell.className = "error";
      row.appendChild(cell);
    });
    return row;
  }));
}

function renderFrame(index, force = false) {
  if (!state.data?.records.length) return;
  const bounded = Math.max(0, Math.min(state.data.records.length - 1, Number(index)));
  if (!force && bounded === state.index) return;
  state.index = bounded;
  const record = state.data.records[bounded];
  seekVideo($("#withoutVideo"), record.no_tolerance_frame_index);
  seekVideo($("#withVideo"), record.with_tolerance_frame_index);
  $("#timeline").value = bounded;
  $("#withoutFrame").textContent = `FRAME ${record.no_tolerance_frame_index}`;
  $("#withFrame").textContent = `FRAME ${record.with_tolerance_frame_index}`;
  const sign = record.frame_offset >= 0 ? "+" : "";
  $("#timeReadout").textContent = `A ${record.no_tolerance_frame_index} → B ${record.with_tolerance_frame_index} · ${sign}${record.frame_offset} 帧`;
  $("#blockReadout").textContent = `A 无容差: block ${record.no_tolerance.source_frame_index} / row ${record.no_tolerance.action_row_index} · B 容差: block ${record.with_tolerance.source_frame_index} / row ${record.with_tolerance.action_row_index}`;
  renderValues(record);
  drawOffsetChart();
  drawActionChart();
}

function bounds(values, references = []) {
  const all = values.concat(references).filter(Number.isFinite);
  let low = Math.min(...all), high = Math.max(...all);
  if (low === high) { const pad = Math.max(1e-4, Math.abs(low) * .08); low -= pad; high += pad; }
  const pad = (high - low) * .08;
  return [low - pad, high + pad];
}

function linear(domainLow, domainHigh, rangeLow, rangeHigh) {
  const span = domainHigh - domainLow || 1;
  return value => rangeLow + (value - domainLow) / span * (rangeHigh - rangeLow);
}

function pathData(values, x, y) {
  return values.map((value, index) => `${index ? "L" : "M"}${x(index).toFixed(2)},${y(value).toFixed(2)}`).join(" ");
}

function timedPathData(points, x, y) {
  return points.map((point, index) => `${index ? "L" : "M"}${x(point.frame_index).toFixed(2)},${y(point.value).toFixed(2)}`).join(" ");
}

function chartClick(event, svg, left, right, domainMaximum = state.data.records.length - 1) {
  const rect = svg.getBoundingClientRect();
  const viewWidth = Number(svg.viewBox.baseVal.width);
  const localX = (event.clientX - rect.left) / rect.width * viewWidth;
  const plotWidth = viewWidth - left - right;
  return Math.round((localX - left) / plotWidth * Math.max(0, domainMaximum));
}

function drawOffsetChart() {
  const svg = $("#offsetChart");
  const width = Math.max(600, svg.clientWidth || 1000), height = 230;
  const margin = {left: 64, right: 18, top: 12, bottom: 38};
  const plotWidth = width - margin.left - margin.right, plotHeight = height - margin.top - margin.bottom;
  const offsets = state.data.records.map(record => record.frame_offset);
  const [low, high] = bounds(offsets, [-10, 10]);
  const x = linear(0, Math.max(1, offsets.length - 1), margin.left, margin.left + plotWidth);
  const y = linear(low, high, margin.top + plotHeight, margin.top);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.replaceChildren();
  svg.appendChild(svgElement("rect", {class: "frame", x: margin.left, y: margin.top, width: plotWidth, height: plotHeight}));
  [-10, 0, 10].forEach(value => {
    svg.appendChild(svgElement("line", {class: "grid", x1: margin.left, x2: margin.left + plotWidth, y1: y(value), y2: y(value)}));
    svg.appendChild(svgElement("text", {x: margin.left - 9, y: y(value) + 4, "text-anchor": "end"}, `${value > 0 ? "+" : ""}${value}`));
  });
  svg.appendChild(svgElement("path", {d: pathData(offsets, x, y), fill: "none", stroke: COLORS.withoutPrediction, "stroke-width": 2}));
  state.data.records.forEach((record, index) => {
    if (!record.radius_limit_hit) return;
    svg.appendChild(svgElement("circle", {cx: x(index), cy: y(record.frame_offset), r: 3.5, fill: COLORS.warning}));
  });
  svg.appendChild(svgElement("line", {class: "current", x1: x(state.index), x2: x(state.index), y1: margin.top, y2: margin.top + plotHeight}));
  svg.appendChild(svgElement("text", {class: "axis-title", x: margin.left + plotWidth / 2, y: height - 8, "text-anchor": "middle"}, "时间（容差轨迹帧 ID）"));
  svg.appendChild(svgElement("text", {class: "axis-title", transform: `translate(15 ${margin.top + plotHeight / 2}) rotate(-90)`, "text-anchor": "middle"}, "B − A [帧]"));
  const hit = svgElement("rect", {class: "click-layer", x: margin.left, y: margin.top, width: plotWidth, height: plotHeight});
  hit.addEventListener("click", event => renderFrame(chartClick(event, svg, margin.left, margin.right), true));
  svg.appendChild(hit);
}

function drawActionChart() {
  const svg = $("#actionChart");
  const width = Math.max(600, svg.clientWidth || 1000);
  const margin = {left: 82, right: 18, top: 8, bottom: 36};
  const rowHeight = 102, gap = 8;
  const height = margin.top + state.data.action_labels.length * (rowHeight + gap) + margin.bottom;
  const plotWidth = width - margin.left - margin.right;
  const aTimeline = state.data.condition_timelines.no_tolerance;
  const bTimeline = state.data.condition_timelines.with_tolerance;
  const maximumFrame = Math.max(
    aTimeline.at(-1)?.frame_index || 0,
    bTimeline.at(-1)?.frame_index || 0,
    1,
  );
  const x = linear(0, maximumFrame, margin.left, margin.left + plotWidth);
  const current = state.data.records[state.index];
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.replaceChildren();

  state.data.action_labels.forEach((label, dimension) => {
    const top = margin.top + dimension * (rowHeight + gap);
    const series = [
      {points: aTimeline.map(r => ({frame_index: r.frame_index, value: r.prediction[dimension]})), color: COLORS.withPrediction},
      {points: aTimeline.map(r => ({frame_index: r.frame_index, value: r.nominal_action[dimension]})), color: COLORS.withTruth, dash: "5 4"},
      {points: bTimeline.map(r => ({frame_index: r.frame_index, value: r.prediction[dimension]})), color: COLORS.withoutPrediction},
      {points: bTimeline.map(r => ({frame_index: r.frame_index, value: r.nominal_action[dimension]})), color: COLORS.withoutTruth, dash: "5 4"},
    ];
    const [low, high] = bounds(series.flatMap(item => item.points.map(point => point.value)));
    const y = linear(low, high, top + rowHeight, top);
    svg.appendChild(svgElement("rect", {class: "frame", x: margin.left, y: top, width: plotWidth, height: rowHeight}));
    [low, (low + high) / 2, high].forEach(value => {
      svg.appendChild(svgElement("line", {class: "grid", x1: margin.left, x2: margin.left + plotWidth, y1: y(value), y2: y(value)}));
    });
    svg.appendChild(svgElement("text", {class: "axis-title", x: 5, y: top + 15}, label));
    svg.appendChild(svgElement("text", {x: margin.left - 8, y: top + 4, "text-anchor": "end"}, number(high, dimension === 6 ? 2 : 4)));
    svg.appendChild(svgElement("text", {x: margin.left - 8, y: top + rowHeight, "text-anchor": "end"}, number(low, dimension === 6 ? 2 : 4)));
    series.forEach(item => svg.appendChild(svgElement("path", {
      d: timedPathData(item.points, x, y), fill: "none", stroke: item.color,
      "stroke-width": item.dash ? 1.5 : 2, "stroke-dasharray": item.dash || "",
    })));
    svg.appendChild(svgElement("line", {
      x1: x(current.no_tolerance_frame_index), x2: x(current.no_tolerance_frame_index),
      y1: top, y2: top + rowHeight, stroke: COLORS.withPrediction, "stroke-width": 1.5,
    }));
    svg.appendChild(svgElement("line", {
      x1: x(current.with_tolerance_frame_index), x2: x(current.with_tolerance_frame_index),
      y1: top, y2: top + rowHeight, stroke: COLORS.withoutPrediction,
      "stroke-width": 1.5, "stroke-dasharray": "4 3",
    }));
  });
  svg.appendChild(svgElement("text", {class: "axis-title", x: margin.left + plotWidth / 2, y: height - 8, "text-anchor": "middle"}, "各自轨迹时间（帧 ID）"));
  const hit = svgElement("rect", {class: "click-layer", x: margin.left, y: margin.top, width: plotWidth, height: height - margin.top - margin.bottom});
  hit.addEventListener("click", event => renderFrame(chartClick(event, svg, margin.left, margin.right, maximumFrame), true));
  svg.appendChild(hit);
}

function stopPlayback() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
  $("#playButton").textContent = "▶";
}

function togglePlayback() {
  if (state.timer) { stopPlayback(); return; }
  const interval = 1000 / Number(state.data?.frequency_hz || 10);
  $("#playButton").textContent = "Ⅱ";
  state.timer = setInterval(() => {
    if (state.index >= state.data.records.length - 1) { stopPlayback(); return; }
    renderFrame(state.index + 1, true);
  }, interval);
}

async function initialize() {
  try {
    state.catalog = await fetchJSON("/api/catalog");
    if (!state.catalog.runs.length) throw new Error("未找到包含腕部配对结果的离线实验");
    const params = new URLSearchParams(location.search);
    setOptions($("#runSelect"), state.catalog.runs, item => item.path, item => item.name);
    if (state.catalog.runs.some(item => item.path === params.get("run"))) $("#runSelect").value = params.get("run");
    populateTasks(params.get("task"));
    populateSeeds(params.get("seed"));
    await loadPair();
  } catch (error) {
    $("#emptyState").textContent = error.message;
    showError(error.message);
  }
}

$("#runSelect").addEventListener("change", () => { populateTasks(); loadPair(); });
$("#taskSelect").addEventListener("change", () => { populateSeeds(); loadPair(); });
$("#seedSelect").addEventListener("change", loadPair);
$("#timeline").addEventListener("input", event => { stopPlayback(); renderFrame(Number(event.target.value), true); });
$("#previousButton").addEventListener("click", () => { stopPlayback(); renderFrame(state.index - 1, true); });
$("#nextButton").addEventListener("click", () => { stopPlayback(); renderFrame(state.index + 1, true); });
$("#playButton").addEventListener("click", togglePlayback);
[$("#withVideo"), $("#withoutVideo")].forEach(video => {
  video.addEventListener("loadedmetadata", () => applyPendingSeek(video));
});
window.addEventListener("keydown", event => {
  if (event.target.matches("select,input")) return;
  if (event.key === "ArrowLeft") { stopPlayback(); renderFrame(state.index - 1, true); }
  if (event.key === "ArrowRight") { stopPlayback(); renderFrame(state.index + 1, true); }
  if (event.key === " ") { event.preventDefault(); togglePlayback(); }
});
new ResizeObserver(() => { if (state.data) { drawOffsetChart(); drawActionChart(); } }).observe($("#content"));
initialize();
