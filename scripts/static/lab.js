const byId = id => document.getElementById(id);
const put = (id, value) => { byId(id).textContent = value; };
const make = (tag, value, className) => {
  const element = document.createElement(tag);
  if (value != null) element.textContent = value;
  if (className) element.className = className;
  return element;
};
const statusLabels = {running: "运行中", complete: "已完成", trained: "已训练", failed: "失败",
  interrupted: "已中止", partial: "部分完成"};
const phases = {
  started: "准备数据", train_features: "提取训练特征",
  train: "训练 / 拟合", epoch: "本轮训练与验证完成",
  validate: "正常样本验证", validation_scores: "正常验证集评分",
  fitted: "本机型拟合完成", test_features: "提取测试特征",
  score: "测试集评分", complete: "运行完成 · 结果已入表",
  trained: "训练已完成", failed: "运行失败"
};
const protocols = {official: "官方 AE · 窗口级验证", section: "独立机型协议",
  legacy: "历史逐机型实验", joint: "历史合训 †"};
const names = {
  "temporal-ae-near": "Temporal AE · 近端",
  "noise-reference-ae": "NoiseRef-AE · 同步参考",
  "noise-reference-shift": "NoiseRef-AE · 时间移位",
  "dasheng-mean-knn": "Dasheng + kNN", "merl-nabeats-mean-knn": "NA-BEATs + kNN",
  "merl-naeat-mean-knn": "NA-EAT + kNN", "merl-nadasheng-mean-knn": "NA-Dasheng + kNN",
  "logmel-dense-ae": "Log-Mel Dense AE", "logmel-knn-near": "Log-Mel kNN · 近端",
  "logmel-knn-far": "Log-Mel kNN · 远端", "logmel-knn-both": "Log-Mel kNN · 拼接",
  "logmel-knn-difference": "Log-Mel kNN · 差值"
};
const datasetNames = {dcase2026: "DCASE 2026", dcase2025: "DCASE 2025", mimii_due: "MIMII-DUE"};
const timeFormat = new Intl.DateTimeFormat("zh-CN", {timeZone: "Asia/Shanghai",
  hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false});
const time = value => value ? timeFormat.format(new Date(value)) : "";
let runs = [], samples = [], selected = null, detail = null;
let chartSeries = [];
let lossHitTest = null;
let followActive = true;
let followCurve = true;
let runSamples = [], paperData = null;
let generation = 0;
let visibleRunSignature = "";
let completedSignature = null;
const openParadigms = new Set();

async function json(url) {
  const response = await fetch(url, {cache: "no-store"});
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

function seriesPlot(canvas, points, descriptors, fixedRange, xLabel) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const dpi = window.devicePixelRatio || 1;
  canvas.width = width * dpi;
  canvas.height = height * dpi;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpi, dpi);
  const margin = {top: 12, left: 45, right: 12, bottom: 23};
  const w = width - margin.left - margin.right;
  const h = height - margin.top - margin.bottom;
  const values = points.flatMap(point => descriptors.map(({key}) => point[key])).filter(Number.isFinite);
  const lower = fixedRange ? fixedRange[0] : Math.min(...values) * 0.92;
  const upper = fixedRange ? fixedRange[1] : Math.max(...values, lower + 0.001) * 1.04;
  const toX = index => margin.left + w * index / Math.max(1, points.length - 1);
  const toY = value => margin.top + h * (upper - value) / (upper - lower);
  ctx.font = '11px "Segoe UI", sans-serif';
  for (let i = 0; i < 5; i++) {
    const y = margin.top + h * i / 4;
    const tick = upper - (upper - lower) * i / 4;
    ctx.strokeStyle = "#e6edf3";
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(width - margin.right, y);
    ctx.stroke();
    ctx.fillStyle = "#536879";
    ctx.fillText(fixedRange ? Math.round(tick) + "%" : Number(tick.toPrecision(3)), 1, y + 4);
  }
  if (points.length && xLabel) {
    ctx.fillText(String(xLabel(points[0])), margin.left, height - 4);
    const right = String(xLabel(points[points.length - 1]));
    ctx.fillText(right, width - margin.right - ctx.measureText(right).width, height - 4);
  }
  for (const {key, color} of descriptors) {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.8;
    ctx.beginPath();
    points.forEach((point, i) => {
      if (i === 0) ctx.moveTo(toX(i), toY(point[key]));
      else ctx.lineTo(toX(i), toY(point[key]));
    });
    ctx.stroke();
    if (points.length) {
      ctx.beginPath();
      ctx.arc(toX(points.length - 1), toY(points[points.length - 1][key]), 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function tickStep(range, divisions) {
  const rough = range / divisions;
  const order = 10 ** Math.floor(Math.log10(rough));
  return [1, 2, 2.5, 5, 10].find(value => value >= rough / order) * order;
}

function matlabLossPlot(canvas, points) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return null;
  const dpi = window.devicePixelRatio || 1;
  canvas.width = width * dpi;
  canvas.height = height * dpi;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpi, dpi);
  const left = 73, right = width - 19, top = 16, bottom = height - 49;
  const xStart = points[0].epoch;
  const xStop = Math.max(xStart + 1, points.at(-1).epoch);
  const values = points.flatMap(row => [row.train_loss, row.validation_loss]);
  const low = Math.min(...values), high = Math.max(...values);
  const range = Math.max(high - low, Math.max(Math.abs(high) * 0.05, 1e-8));
  const yStep = tickStep(range * 1.15, 5);
  const yStart = Math.floor((low - range * 0.06) / yStep) * yStep;
  const yStop = Math.ceil((high + range * 0.06) / yStep) * yStep;
  const xStep = Math.max(1, Math.ceil(tickStep(xStop - xStart, Math.max(4, Math.floor(width / 117)))));
  const toX = value => left + (right - left) * (value - xStart) / (xStop - xStart);
  const toY = value => bottom - (bottom - top) * (value - yStart) / (yStop - yStart);
  ctx.font = '12px Arial, "Microsoft YaHei", sans-serif';
  ctx.fillStyle = "#262626";
  ctx.strokeStyle = "#d8d8d8";
  ctx.lineWidth = 0.7;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let value = yStart; value <= yStop + yStep * 0.01; value += yStep) {
    const y = toY(value);
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    ctx.fillText(Math.abs(value) < yStep * 0.01 ? "0" : Number(value.toPrecision(4)).toString(), left - 8, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const ticks = new Set([xStart, xStop]);
  for (let value = Math.ceil(xStart / xStep) * xStep; value < xStop; value += xStep) {
    if (Math.abs(toX(value) - left) >= 26 && Math.abs(toX(value) - right) >= 26) ticks.add(value);
  }
  for (const value of ticks) {
    const x = toX(value);
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
    ctx.fillText(String(value), x, bottom + 7);
  }
  ctx.strokeStyle = "#262626"; ctx.lineWidth = 1;
  ctx.strokeRect(left, top, right - left, bottom - top);
  ctx.font = '600 13px Arial, "Microsoft YaHei", sans-serif';
  ctx.fillText("训练轮次", (left + right) / 2, height - 17);
  ctx.save(); ctx.translate(13, (top + bottom) / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText("损失", 0, 0); ctx.restore();
  ctx.lineWidth = 1.7;
  for (const [key, color] of [["train_loss", "#0072bd"], ["validation_loss", "#d95319"]]) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    points.forEach((row, index) => {
      const x = toX(row.epoch), y = toY(row[key]);
      if (index) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.stroke();
    if (points.length === 1) {
      ctx.beginPath(); ctx.arc(toX(xStart), toY(points[0][key]), 3, 0, 2 * Math.PI);
      ctx.fillStyle = color; ctx.fill();
    }
  }
  return x => {
    const epoch = xStart + (x - left) / (right - left) * (xStop - xStart);
    return points.reduce((nearest, row) => Math.abs(row.epoch - epoch) < Math.abs(nearest.epoch - epoch) ? row : nearest);
  };
}

function gpuView() {
  const last = samples.at(-1);
  const fresh = last && Date.now() - Date.parse(last.time) < 15000;
  put("gpuFresh", fresh ? "最近 " + time(last.time) : last ? "采样已暂停" : "等待采样");
  if (!last) return;
  put("gpuPct", Math.round(last.util) + "%");
  put("gpuMem", (last.used / 1024).toFixed(1) + " / " + (last.total / 1024).toFixed(1) + " GiB");
  byId("gpuName").title = last.name;
  put("gpuPower", Math.round(last.power) + " W");
  put("gpuTemp", last.temp + " °C");
  const replay = byId("gpuMode").value === "run";
  const drawSamples = replay ? runSamples : samples;
  if (replay) {
    const avg = drawSamples.reduce((sum, row) => sum + row.util, 0) / drawSamples.length;
    put("gpuFresh", drawSamples.length ? "均值 " + avg.toFixed(1) + "%" : "此运行无历史采样");
  }
  const rows = drawSamples.filter(item => item.gpu === last.gpu)
    .map(item => ({...item, memory: 100 * item.used / item.total}));
  seriesPlot(byId("gpuPlot"), rows,
    [{key: "util", color: "#087763"}, {key: "memory", color: "#4669c6"}], [0, 100], row => time(row.time));
}

function runList() {
  const query = byId("search").value.toLowerCase().trim();
  const scope = byId("scope").value;
  const visible = runs.filter(run => {
    if (scope === "running" && run.status !== "running") return false;
    if (scope === "history" && run.protocol === "section") return false;
    if (scope === "current" && run.protocol !== "section") return false;
    const description = [run.experiment, names[run.experiment], run.dataset, run.split,
      run.seed, protocols[run.protocol], run.progress?.machine, run.key].join(" ");
    return description.toLowerCase().includes(query);
  });
  const signature = JSON.stringify([selected, visible.map(run => [run.key, run.status])]);
  if (signature === visibleRunSignature) return;
  visibleRunSignature = signature;
  const container = byId("runList");
  const scroll = container.scrollTop;
  container.replaceChildren();
  put("visibleCount", visible.length + " 次");
  for (const run of visible) {
    const button = make("button", null, "run");
    button.type = "button";
    button.setAttribute("aria-pressed", String(run.key === selected));
    button.title = (names[run.experiment] || run.experiment) + " · " + run.key;
    const title = make("div", names[run.experiment] || run.experiment, "run-name");
    const subtitle = make("div", null, "run-sub");
    subtitle.append(make("span", [datasetNames[run.dataset], run.split, run.seed == null ? "" : "s" + run.seed]
      .filter(Boolean).join(" · ")), make("span", statusLabels[run.status] || run.status));
    button.append(title, subtitle);
    button.addEventListener("click", () => {
      followActive = false;
      followCurve = true;
      selected = run.key;
      runList();
      refreshRun();
    });
    container.append(button);
  }
  container.scrollTop = scroll;
}

async function refreshGpuReplay() {
  if (byId("gpuMode").value !== "run") return gpuView();
  const key = selected;
  const [start, end] = detail?.time_window || [];
  runSamples = start ? await json("/api/lab/gpu?" + new URLSearchParams({start, end})) : [];
  if (key === selected) gpuView();
}

function lossView() {
  const run = detail?.run;
  chartSeries = detail?.curves[byId("curve").value] || [];
  const latest = chartSeries.at(-1);
  lossHitTest = null;
  byId("trainingCurve").hidden = !latest;
  if (!latest) return;
  const fitted = detail?.training?.[byId("curve").value];
  const best = chartSeries.reduce((lowest, row) => row.validation_loss < lowest.validation_loss ? row : lowest);
  const stopping = {patience: "验证早停", epoch_limit: "达到轮次上限"}[fitted?.stop_reason];
  put("lossReadout", ["已训练 " + latest.epoch + (run?.epochs ? " / " + run.epochs : "") + " 轮",
    "最低验证损失在第 " + (fitted?.selected_epoch ?? best.epoch) + " 轮", stopping,
    latest.train_loss.toPrecision(4) + " / " + latest.validation_loss.toPrecision(4)].filter(Boolean).join(" · "));
  lossHitTest = matlabLossPlot(byId("lossPlot"), chartSeries);
}

function cellRow(parent, values, element = "td") {
  const row = make("tr");
  for (const value of values) row.append(make(element, value));
  parent.append(row);
  return row;
}

async function refreshRun() {
  if (!selected) return;
  const key = selected;
  const data = await json("/api/lab/run?key=" + encodeURIComponent(key));
  if (key !== selected) return;
  detail = data;
  const run = data.run;
  put("runTitle", names[run.experiment] || run.experiment);
  put("runMeta", [datasetNames[run.dataset], run.split, run.seed == null ? "历史记录" : "Seed " + run.seed,
    run.epochs ? "上限 " + run.epochs + " 轮" : run.model === "fusion" ? "分数融合" : "冻结特征 / 正常参考"].join(" · "));
  put("runBadge", statusLabels[run.status] || run.status);
  byId("runBadge").className = "badge " + run.status;
  const latest = run.progress || data.events.at(-1);
  const training = run.status === "running" && run.epochs > 0 && latest?.unit === "epoch";
  byId("trainingProgress").hidden = !training;
  if (training) {
    put("phaseLabel", [latest.machine, phases[latest.phase]].filter(Boolean).join(" · "));
    put("phaseCount", latest.current + " / " + latest.total + " 轮");
    byId("phaseProgress").value = 100 * latest.current / latest.total;
  }

  const chooser = byId("curve");
  const old = chooser.value;
  const candidates = Object.keys(data.curves);
  const current = [...(run.protocol === "legacy" && latest?.split ? [latest.split] : []),
    latest?.machine, latest?.section].join("/");
  chooser.replaceChildren(...candidates.map(key => new Option(key, key)));
  if (followCurve && candidates.includes(current)) chooser.value = current;
  else if (old && candidates.includes(old)) chooser.value = old;
  chooser.hidden = !candidates.length;
  lossView();
  await refreshGpuReplay();

  const eventList = byId("events");
  eventList.replaceChildren();
  const repeated = new Set(["train_features", "test_features", "score"]);
  const events = data.events.filter((event, i, list) => {
    if (event.phase === "evaluate") return false;
    const next = list[i + 1];
    return !(event.train_clips == null && ["train", "validate"].includes(event.phase) && next?.machine === event.machine
      && ["train", "validate", "epoch"].includes(next.phase));
  });
  const recent = [];
  for (const event of events) {
    const previous = recent.at(-1);
    if (repeated.has(event.phase) && previous?.phase === event.phase && previous.machine === event.machine
      && previous.section === event.section && previous.cached === event.cached) recent[recent.length - 1] = event;
    else recent.push(event);
  }
  for (const event of recent.slice(-12).reverse()) {
    const li = make("li", null, event.phase === "failed" ? "event-failed" : "");
    li.append(make("time", time(event.time) || "—"));
    const body = make("div");
    const machine = event.machine ? event.machine + (event.section ? "/" + event.section : "") : "";
    const phase = phases[event.phase] || event.phase;
    body.append(make("span", [machine, phase].filter(Boolean).join(" · "), "event-title"));
    let description = "";
    if (event.phase === "epoch" && Number.isFinite(event.train_loss) && Number.isFinite(event.validation_loss)) {
      description = "第 " + event.epoch + (event.total ? " / " + event.total : "") + " 轮 · 训练 "
        + event.train_loss.toPrecision(4) + " · 验证 " + event.validation_loss.toPrecision(4);
      if (Number.isFinite(event.learning_rate)) description += " · 学习率 " + event.learning_rate.toPrecision(3);
    } else if (event.train_clips != null) {
      description = "正常训练 " + event.train_clips + " 段 · 正常验证 " + event.validation_clips + " 段";
    } else if (event.phase === "validation_scores") {
      description = "正常验证 " + event.current + " 段 · 均值 " + event.normal_score_mean?.toPrecision(4)
        + " · P95 " + event.normal_score_p95?.toPrecision(4);
    } else if (event.phase === "fitted" && event.trained_epochs != null) {
      description = "训练 " + event.trained_epochs + " 轮 · 最佳第 " + event.selected_epoch
        + " 轮 · " + (event.stop_reason === "patience" ? "验证早停" : "达到上限");
    } else if (event.error) {
      description = event.error;
    } else if (event.total) {
      const unit = {epoch: "轮", clip: "段", section: "组"}[event.unit] || "";
      description = event.current + " / " + event.total + " " + unit + (event.cached ? " · 缓存" : "");
    }
    if (event.section_index && event.section_total) {
      description = ["机型 " + event.section_index + " / " + event.section_total, description].filter(Boolean).join(" · ");
    }
    if (description) body.append(make("span", description, "event-detail"));
    li.append(body);
    eventList.append(li);
  }
  if (!recent.length) eventList.append(make("p", "无事件记录"));
  const links = byId("runFiles");
  links.replaceChildren();
  const available = [];
  if (data.has_events) available.push(["events.jsonl", "事件日志"]);
  if (data.has_predictions) available.push(["metrics.csv", "机型指标 CSV"], ["predictions.csv", "逐条分数 CSV"]);
  if (data.has_validation_scores) available.push(["validation_scores.csv", "正常验证分数 CSV"]);
  if (run.model === "fusion" && data.has_predictions) available.push(["calibration.csv", "融合权重 CSV"]);
  if (run.model !== "fusion" && run.protocol === "section" && data.has_predictions) {
    available.push(["split_manifest.csv", "训练验证清单"]);
  }
  if (run.protocol === "section" && candidates.length && run.status === "complete") {
    available.push(["history.csv", "训练曲线 CSV"]);
  }
  if (key.startsWith("run/")) {
    const route = "/api/research/" + key.split("/").slice(1).map(encodeURIComponent).join("/") + "/";
    for (const [file, label] of available) {
      const a = make("a", label);
      a.href = route + file;
      links.append(a);
    }
  }
}

async function refreshOverview() {
  try {
    const response = await json("/api/lab/overview");
    runs = response.runs.sort((a, b) => Number(b.status === "running") - Number(a.status === "running"));
    samples = response.gpu;
    const running = runs.filter(run => run.status === "running");
    if (!selected || (followActive && running.length)) {
      selected = running.find(run => run.key === selected)?.key || running[0]?.key || runs[0]?.key;
    }
    put("activeCount", running.length);
    const completed = runs.filter(run => run.status === "complete");
    put("completeCount", completed.length);
    const nextSignature = completed.map(run => run.key).join("|");
    if (completedSignature !== null && completedSignature !== nextSignature) refreshTable();
    completedSignature = nextSignature;
    put("connection", "实时连接");
    runList();
    gpuView();
    await refreshRun();
  } catch (error) {
    put("connection", "连接重试");
    byId("connection").title = error.message;
  }
}

function paperParadigms(rows) {
  const groups = new Map();
  for (const row of rows) {
    const label = row.paradigm || "其他方法";
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push(row);
  }
  return groups;
}

function updateFoldButton(groups) {
  put("paperFoldAll", [...groups.keys()].every(label => openParadigms.has(label)) ? "折叠全部" : "展开全部");
}

function renderPaper(data) {
  const columns = [...data.machines, "Total"];
  const groups = paperParadigms(data.rows);
  const best = {};
  for (const row of data.rows.filter(row => row.protocol === "section")) {
    for (const [column, cell] of Object.entries({...row.machines, Total: row.total})) {
      best[column] = Math.max(best[column] ?? -Infinity, cell.mean);
    }
  }
  const table = make("table", null, "paper-table");
  const head = cellRow(table.createTHead(),
    ["范式", "方法", "运行数", ...columns, "运行时间（秒）", "首次开始（北京时间）"], "th");
  head.children[1].className = "method";
  for (const [paradigm, rows] of groups) {
    const body = table.createTBody();
    body.className = "paradigm-body";
    const control = make("button", paradigm, "paradigm-toggle");
    control.type = "button";
    function renderGroup() {
      body.replaceChildren();
      const open = openParadigms.has(paradigm);
      const category = make("th", null, "paradigm-cell");
      category.scope = "rowgroup";
      category.rowSpan = open ? rows.length : 1;
      control.setAttribute("aria-expanded", String(open));
      category.append(control);
      if (!open) {
        const tr = body.insertRow();
        const empty = make("td");
        empty.colSpan = columns.length + 4;
        empty.setAttribute("aria-hidden", "true");
        tr.append(category, empty);
        return;
      }
      rows.forEach((row, index) => {
        const formatted = row.method.replace(" (joint Dev/Eval)", " †");
        const tr = cellRow(body, [names[formatted] || formatted, row.n]);
        tr.firstChild.className = "method";
        tr.firstChild.title = protocols[row.protocol] || row.protocol;
        if (!index) tr.prepend(category);
        const cells = {...row.machines, Total: row.total};
        for (const column of columns) {
          const cell = cells[column];
          const output = cell ? cell.mean.toFixed(2) + (cell.std == null ? "" : " ± " + cell.std.toFixed(2)) : "—";
          const td = make("td");
          if (row.protocol === "section" && cell && best[column] === cell.mean) td.append(make("strong", output));
          else td.textContent = output;
          tr.append(td);
        }
        const duration = row.runtime_seconds;
        const timeCell = make("td", duration ? duration.mean.toFixed(1) : "—");
        if (duration) timeCell.title = duration.n + " 次计时" + (duration.std == null ? "" : " · 标准差 " + duration.std.toFixed(1) + " 秒");
        tr.append(timeCell);
        const start = row.started_at;
        const startCell = make("td", start ? start.slice(0, 19).replace("T", " ") : "—");
        if (start) startCell.title = start;
        tr.append(startCell);
      });
    }
    control.addEventListener("click", () => {
      if (openParadigms.has(paradigm)) openParadigms.delete(paradigm);
      else openParadigms.add(paradigm);
      renderGroup();
      updateFoldButton(groups);
      control.focus({preventScroll: true});
    });
    renderGroup();
  }
  const container = byId("paperTable");
  const left = container.scrollLeft;
  const focused = container.contains(document.activeElement) ? document.activeElement.textContent : null;
  container.replaceChildren(table);
  container.scrollLeft = left;
  if (focused) {
    const control = [...table.querySelectorAll(".paradigm-toggle")].find(button => button.textContent === focused);
    control?.focus({preventScroll: true});
  }
  updateFoldButton(groups);
}

async function refreshTable() {
  const token = ++generation;
  const dataset = byId("dataset").value;
  const study = dataset === "dcase2026" ? byId("paperStudy").value : "all";
  byId("paperStudyFilter").hidden = dataset !== "dcase2026";
  const query = new URLSearchParams({dataset, split: byId("split").value, metric: byId("metric").value, study});
  const url = "/api/lab/table?" + query.toString();
  byId("csvExport").href = url + "&format=csv";
  byId("texExport").href = url + "&format=tex";
  try {
    const data = await json(url);
    if (token !== generation) return;
    byId("numberedReports").hidden = study !== "numbered" || !data.report_ready;
    byId("temporalReports").hidden = study !== "temporal" || !data.report_ready;
    const container = byId("paperTable");
    paperData = data;
    byId("paperFoldAll").hidden = !data.rows.length;
    if (!data.rows.length) {
      container.replaceChildren(make("div", study === "numbered" ? "此划分暂无已锁定且完成的 E0–E7 结果。" : "此划分暂无已完成实验。", "empty"));
      return;
    }
    renderPaper(data);
  } catch (error) {
    if (token === generation) byId("paperTable").replaceChildren(make("div", error.message, "empty"));
  }
}

byId("search").addEventListener("input", runList);
byId("scope").addEventListener("change", runList);
byId("curve").addEventListener("change", () => { followCurve = false; lossView(); });
byId("gpuMode").addEventListener("change", refreshGpuReplay);
byId("paperFoldAll").addEventListener("click", () => {
  if (!paperData?.rows.length) return;
  const groups = [...paperParadigms(paperData.rows).keys()];
  if (groups.every(label => openParadigms.has(label))) {
    for (const label of groups) openParadigms.delete(label);
  } else {
    for (const label of groups) openParadigms.add(label);
  }
  renderPaper(paperData);
});
for (const id of ["dataset", "split", "metric", "paperStudy"]) byId(id).addEventListener("change", refreshTable);
byId("lossPlot").addEventListener("pointermove", event => {
  const point = lossHitTest?.(event.offsetX);
  if (point) put("lossReadout", "第 " + point.epoch + " 轮 · " + point.train_loss.toPrecision(4)
    + " / " + point.validation_loss.toPrecision(4));
});
window.addEventListener("resize", () => { lossView(); gpuView(); });
async function poll() {
  await refreshOverview();
  setTimeout(poll, 2000);
}
poll();
refreshTable();
setInterval(refreshTable, 15000);
