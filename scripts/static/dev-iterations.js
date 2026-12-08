(() => {
  let data, selected;
  const get = id => document.getElementById(id);
  const node = (tag, text) => Object.assign(document.createElement(tag), {textContent: text});
  function draw() {
    if (!data?.rows.length) return;
    const metric = get("iterMetric").value;
    const table = document.createElement("table");
    const machines = Object.keys(data.rows[0].cells);
    const header = table.createTHead().insertRow();
    for (const title of ["方法", "种子", ...machines, "总分"]) header.append(node("th", title));
    const body = table.createTBody();
    for (const row of data.rows) {
      const line = body.insertRow();
      line.append(node("th", row.method), node("td", row.seeds.length + "/3"));
      for (const machine of machines) {
        const value = row.cells[machine][metric];
        const cell = line.insertCell(), button = node("button", value.toFixed(2));
        button.style.backgroundColor = value < 50 ? "#f4e2db" : "hsl(170 38% " + (96 - Math.min(40, value-50)*0.7) + "%)";
        button.setAttribute("aria-pressed", String(selected?.method === row.method && selected.machine === machine));
        button.onclick = () => {selected={method:row.method,machine};draw();};
        cell.append(button);
      }
      line.append(node("td", row.total[metric].toFixed(2)));
    }
    get("iterGrid").replaceChildren(table);
    const complete = data.rows.filter(r => !r.previous && r.seeds.length === 3);
    get("iterationBest").textContent = complete.length ? "本轮最高 Ω " + Math.max(...complete.map(r=>r.total.omega)).toFixed(2) + "% / 目标 75%" : "等待三个种子";
    const row = data.rows.find(r=>r.method===selected?.method) || data.rows[data.rows.length-1];
    const machine = selected?.machine || machines.reduce((a,b)=>row.cells[a].pauc<row.cells[b].pauc?a:b);
    const detail = get("iterDetail");
    detail.replaceChildren(node("strong", machine + " · " + row.method));
    const v = row.cells[machine];
    detail.append(node("p", "源域 " + v.auc_source.toFixed(2) + " · 目标域 " + v.auc_target.toFixed(2) + " · pAUC " + v.pauc.toFixed(2)));
    for (const x of row.examples[machine] || []) {
      detail.append(node("p", (x.label ? "漏检" : "误报") + " · seed " + row.example_seed + " · " + x.file +
        " · 分数 " + x.score.toPrecision(4) + " / 正常验证 P95 " + x.threshold.toPrecision(4)));
    }
    get("iterNotes").replaceChildren(...data.notes.slice().reverse().map(n=>node("p", n.round + " · " + n.finding + " " + n.next)));
  }
  async function refresh() {
    try {
      const response = await fetch("/api/lab/dev-iterations");
      if (response.ok) { data=await response.json(); draw(); }
    } finally {setTimeout(refresh,12000);}
  }
  get("iterMetric").onchange=draw;
  refresh();
})();
