(() => {
  let data, selected;
  const get = id => document.getElementById(id);
  const node = (tag, text) => Object.assign(document.createElement(tag), {textContent: text});
  function distribution(summary) {
    const plot=document.createElementNS("http://www.w3.org/2000/svg","svg");
    plot.setAttribute("viewBox","0 0 360 128");
    plot.setAttribute("role","img");
    plot.setAttribute("aria-label","源域和目标域正常与异常分数分布，虚线为正常验证 P95");
    const marks=(tag,attrs)=>{
      const e=document.createElementNS(plot.namespaceURI,tag);
      for(const [k,v] of Object.entries(attrs)) e.setAttribute(k,v);
      plot.append(e);return e;
    };
    const values=[summary.threshold,...Object.values(summary.groups).flat()];
    const min=Math.min(...values),max=Math.max(...values);
    const pos=x=>85+263*(x-min)/(max-min||1);
    const line=(x1,y1,x2,y2,extra={})=>marks("line",{x1,y1,x2,y2,stroke:"#28495b",...extra});
    for(const [i,k] of ["source0","target0","source1","target1"].entries()){
      const q=summary.groups[k];if(!q) continue;
      const y=16+23*i;
      marks("text",{x:0,y:y+4,"font-size":11,fill:"#27404c"}).textContent=["源域正常","目标域正常","源域异常","目标域异常"][i];
      line(pos(q[0]),y,pos(q[4]),y);
      marks("rect",{x:pos(q[1]),y:y-6,width:Math.max(1,pos(q[3])-pos(q[1])),height:12,fill:i<2?"#9bd8ce":"#f1ba96"});
      line(pos(q[2]),y-7,pos(q[2]),y+7);
    }
    line(pos(summary.threshold),4,pos(summary.threshold),96,{"stroke-dasharray":"3 3",stroke:"#b24a31"});
    marks("text",{x:85,y:114,"font-size":10}).textContent=min.toPrecision(3);
    marks("text",{x:348,y:114,"font-size":10,"text-anchor":"end"}).textContent=max.toPrecision(3);
    return plot;
  }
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
    const summary=row.distributions?.[machine];
    if(summary) detail.append(node("small","异常分数 · seed "+row.example_seed+" · 须线 P5–P95 · 虚线为正常验证 P95"),distribution(summary));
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
    } catch {get("iterationBest").textContent="连接中，正在重试";} finally {setTimeout(refresh,12000);}
  }
  get("iterMetric").onchange=draw;
  refresh();
})();
