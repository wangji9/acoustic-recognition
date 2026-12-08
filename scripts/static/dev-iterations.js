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
    const runSelect=get("specRun"), current=runSelect.value;
    runSelect.replaceChildren(new Option("P1 · 预测模型自身",""),...data.rows.filter(r=>r.run).map(r=>new Option(r.method+" · s"+r.example_seed,r.run)));
    if ([...runSelect.options].some(o=>o.value===current)) runSelect.value=current;
    const diag=get("diagRun"), choice=diag.value;
    diag.replaceChildren(...data.rows.filter(r=>r.run).map(r=>new Option(r.method+" · s"+r.example_seed,r.run)));
    const fallback=data.rows.find(r=>r.method==="Fusion-NA-BEATs-CyclicStereo-Density");
    if ([...diag.options].some(o=>o.value===choice)) diag.value=choice;
    else if(fallback)diag.value=fallback.run;
    if (!choice && location.hash==="#diagnostics" && diag.value) showDiagnostics();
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
    const inspect=node("button","查看该方法的录音诊断");
    inspect.onclick=()=>{get("specRun").value=row.run;get("specMachine").value=machine;location.hash="spectra";loadSpectra();};
    const plot=node("button","查看 ROC 与频带");
    plot.onclick=()=>{diag.value=row.run;get("diagMachine").value=machine;location.hash="diagnostics";showDiagnostics();};
    detail.append(inspect,plot);
    get("iterNotes").replaceChildren(...data.notes.slice().reverse().map(n=>node("p", n.round + " · " + n.finding + " " + n.next)));
  }
  async function refresh() {
    try {
      const response = await fetch("/api/lab/dev-iterations");
      if (response.ok) { data=await response.json(); draw(); }
    } catch {get("iterationBest").textContent="连接中，正在重试";} finally {setTimeout(refresh,12000);}
  }
  get("iterMetric").onchange=draw;
  function showDiagnostics(){
    const run=get("diagRun").value;
    if(!run)return;
    const img=node("img","");
    const output=get("diagOutput");
    const msg=node("p","正在载入跨域和频带诊断…");
    img.alt="官方分域 ROC、分数直方图、各机型箱线图和 E6 频带贡献";
    img.onload=()=>{if(output.contains(img))msg.remove();};
    img.onerror=()=>{if(output.contains(img))output.textContent="该运行的诊断图暂不可用";};
    output.replaceChildren(msg,img);
    img.src="/api/lab/dev-diagnostic-plot?"+new URLSearchParams({run,machine:get("diagMachine").value});
  }
  get("diagShow").onclick=showDiagnostics;
  let requestId=0;
  function windowTrace(pair) {
    const region=get("specTrace"), select=node("select",""), range=node("input",""), label=node("output","");
    select.append(new Option("异常录音","1"),new Option("正常录音","0"));
    select.setAttribute("aria-label","逐窗查看录音");
    range.type="range";range.min=0;range.max=pair[0].diagnosis.trace.forecast.length-1;
    range.setAttribute("aria-label","逐窗预测时间");
    range.value=0;
    const plot=document.createElementNS("http://www.w3.org/2000/svg","svg");
    plot.setAttribute("viewBox","0 0 920 195");plot.setAttribute("role","img");plot.setAttribute("aria-label","所选窗口实测和预测频谱");
    region.replaceChildren(node("h3","逐窗频谱回放"),select,range,label,plot);
    const traces=pair.map(x=>x.diagnosis.trace);
    const bounds=traces.flatMap(t=>[...t.observed.flat(),...t.forecast.flat()]);
    const low=5*Math.floor(Math.min(...bounds)/5),high=5*Math.ceil(Math.max(...bounds)/5);
    function redraw(){
      const trace=traces[Number(select.value)],index=Number(range.value),start=(index+trace.first_window)*trace.window_seconds;
      label.textContent=start.toFixed(3)+"–"+(start+trace.window_seconds).toFixed(3)+" s ｜ 双通道窗 NLL "+trace.window_nll[index].toFixed(3);
      plot.replaceChildren();
      function mark(tag,attrs,text="") {
        const e=document.createElementNS(plot.namespaceURI,tag);
        for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);
        e.textContent=text;plot.append(e);
      }
      const y=v=>148-122*(v-low)/(high-low||1),x=hz=>64+825*hz/8000;
      for(let v=low;v<=high;v+=10){
        mark("line",{x1:64,x2:889,y1:y(v),y2:y(v),stroke:"#dbe3e8"});
        mark("text",{x:58,y:y(v)+4,"text-anchor":"end"},v);
      }
      for(let v=0;v<=8;v+=2) mark("text",{x:x(v*1000),y:171,"text-anchor":"middle"},v);
      mark("text",{x:64,y:17},"FFT 频带功率 (dB re 1)");
      mark("text",{x:450,y:190},"频率 (kHz)");
      for (const [key,color,title,lx] of [["observed","#0072b2","实测",700],["forecast","#d55e00","预测",792]]){
        const points=trace[key][index].map((v,i)=>x(trace.frequency_hz[i]).toFixed(1)+","+y(v).toFixed(1)).join(" ");
        mark("polyline",{points,fill:"none",stroke:color,"stroke-width":1.6});
        mark("line",{x1:lx,x2:lx+22,y1:12,y2:12,stroke:color,"stroke-width":2});
        mark("text",{x:lx+26,y:17},title);
      }
    }
    select.onchange=redraw;range.oninput=redraw;redraw();
  }
  async function loadSpectra() {
    const id=++requestId;
    const query=new URLSearchParams({run:get("specRun").value,machine:get("specMachine").value,domain:get("specDomain").value,
      channel:get("specChannel").value,focus:get("specFocus").value});
    const url="/api/lab/dev-spectra?"+query;
    get("specStatus").textContent="正在读取录音并生成频谱…";
    get("specCases").replaceChildren();get("specFigures").replaceChildren();get("specTrace").replaceChildren();
    try {
      const response=await fetch(url);
      if (!response.ok) throw Error("HTTP "+response.status);
      const info=await response.json();
      if(id!==requestId)return;
      get("specStatus").textContent=info.machine+" · "+(info.domain==="source"?"源域":"目标域")+" · 通道 "+info.channel+" ｜ 个案运行 "+info.run+" ｜ 频谱预测器 "+info.predictor+" ｜ ";
      const raw=node("a","逐窗数据 JSON");raw.href=url;raw.download=info.machine+"-"+info.domain+"-ch"+info.channel+"-case.json";get("specStatus").append(raw);
      windowTrace(info.pair);
      for (const r of info.pair) {
        const score=Number(r.score), label=Number(r.label), d=r.diagnosis, threshold=info.threshold;
        const outcome=threshold===null?"缺少验证阈值":score>threshold?(label?"检出":"误报"):(label?"漏检":"正确接受");
        const card=node("article","");
        card.append(node("strong",(label?"异常":"正常")+" · "+outcome),node("p",r.file),
          node("p","个案方法得分 "+score.toFixed(4)+(threshold===null?"":" ｜ 正常验证 P95 "+threshold.toFixed(4))),
          node("p","P1 最大相对偏差 "+d.t0.toFixed(2)+"–"+d.t1.toFixed(2)+" s，"+d.hz0.toFixed(0)+"–"+d.hz1.toFixed(0)+" Hz，为该频带正常验证窗 P95 的 "+d.p95_ratio.toFixed(2)+" 倍"),
          node("p","平均绝对误差 "+d.residual_db.toFixed(2)+" dB ｜ PCA 投影误差 "+d.projection_mae_db.toFixed(2)+" dB ｜ 投影内预测误差 "+d.dynamics_mae_db.toFixed(2)+" dB"));
        if(r.branches){
          const table=document.createElement("table"),head=table.createTHead().insertRow();
          for(const title of ["融合分支","权重","异常分贡献"])head.append(node("th",title));
          const body=table.createTBody();
          for(const b of r.branches){const tr=body.insertRow();for(const v of [b.method,b.weight.toFixed(2),b.contribution.toFixed(4)])tr.insertCell().textContent=v;}
          card.append(table);
        }
        get("specCases").append(card);
      }
      for(const [asset,title,caption] of [
        ["comparison","实测声学对照","同域完整录音，共用波形纵轴和频谱色标。"],
        ["forecast","P1 逐窗预测","灰色为前两窗历史。黑框为相对验证集偏差最大的区域。底部为双通道原始模型逐窗负对数似然，录音分数取其均值。"]]){
        const figure=node("figure",""), link=node("a",""), img=node("img","");
        img.alt=title;link.href=url+"&asset="+asset;link.target="_blank";link.rel="noopener";img.src=link.href;
        link.append(img);figure.append(node("h3",title),link,node("figcaption",caption));get("specFigures").append(figure);
      }
    } catch(e){if(id===requestId)get("specStatus").textContent="频谱读取失败 · "+e.message;}
  }
  get("specLoad").onclick=loadSpectra;
  new IntersectionObserver((entries,observer)=>{if(entries.some(e=>e.isIntersecting)){observer.disconnect();if(!requestId)loadSpectra();}}).observe(get("spectra"));
  refresh();
})();
