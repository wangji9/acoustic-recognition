(() => {
  const get = id => document.getElementById(id);
  const percent = value => value!==null && value!=="" && Number.isFinite(Number(value)) ? (Number(value)*100).toFixed(2) : "—";
  let data;
  const names = {
    "dcase2026-dev":"DCASE 2026 Dev · 目标域", "dcase2026-dev-far":"DCASE 2026 Dev · 远端麦克风",
    "dcase2026-official-eval":"DCASE 2026 官方 Eval", "mimii_due-dev":"MIMII DUE",
    "dcase2025-dev":"DCASE 2025 Dev", "CWRU":"CWRU 振动", "SMD":"SMD 服务器遥测"
  };

  function table(id, headers, rows) {
    if (!rows.length) {
      get(id).textContent = "此条件暂无完成记录";
      return;
    }
    const grid = document.createElement("table");
    const head = grid.createTHead().insertRow();
    for (const title of headers) {
      const cell = document.createElement("th");
      cell.textContent = title;
      head.append(cell);
    }
    const body = grid.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      for (const value of row) tr.insertCell().textContent = value;
    }
    get(id).replaceChildren(grid);
  }

  function renderTransfer() {
    if (!data) return;
    const dataset=get("gnlDataset").value,budget=get("gnlBudget").value,policy=get("gnlPolicy").value;
    const rows=data.transfer.filter(r=>r.dataset===dataset&&r.shots===budget&&r.policy===policy)
      .sort((a,b)=>Number(b.auroc)-Number(a.auroc));
    table("gnlTransfer",["方法","域数","种子","AUROC %","pAUC %","AUPRC %","最差域 AUC %","FPR@95TPR %","FPR@α=.05 %","校准误差 %"],
      rows.map(r=>[r.method,r.domains,r.seeds,...["auroc","pauc","auprc","worst_domain_auc","fpr_at_tpr95","fpr05","calibration_error"].map(k=>percent(r[k]))]));
  }

  function renderOfficial() {
    const rows=data.official.map(r=>[r.method,"全量",r.seeds,percent(r.auc_source),percent(r.auc_target),
      percent(r.pauc),percent(r.omega)+" ± "+percent(r.omega_sd)]);
    const groups=new Map();
    for (const entry of data.gnl_eval) {
      const key=entry.method+"|"+entry.shots;
      if(!groups.has(key)) groups.set(key,[]);
      groups.get(key).push(entry);
    }
    for (const group of groups.values()) {
      const row=group[0];
      const avg=key=>percent(group.reduce((sum,r)=>sum+Number(r[key]),0)/group.length);
      rows.push([row.method,row.shots,group.length,avg("auc_source"),avg("auc_target"),avg("pauc"),avg("omega")]);
    }
    table("gnlOfficial",["官方 Eval 方法","正常样本预算","种子","源域 AUC %","目标域 AUC %","pAUC %","Ω %"],rows);
    table("gnlSplits",["划分","机型","源域训练","目标域训练","测试正常","测试异常"],
      data.splits.map(r=>[r.split,r.machine,r.source_train,r.target_train,r.test_normal,r.test_anomaly]));
  }

  let replay;
  const evalMachines=["ToyDrone","ToothBrush","SewingMachine","Sander","BlowerDustCollector"];
  const devMachines=["fan","gearboxEmu","bearingEmu","sliderEmu","ToyCarEmu","ToyCar","valveEmu"];
  function renderReplay() {
    if (!replay) return;
    const view=get("replayView").value,query=get("replaySearch").value.toLowerCase();
    const coverage=new Map(replay.coverage.map(r=>[r.method,r]));
    const tracked=replay.leaderboard.filter(r=>!r.archive_protocol);
    const done=tracked.filter(r=>r.Eval?.seeds===r.expected).length;
    const seeds=tracked.reduce((a,r)=>a+(r.Eval?.seeds||0),0);
    const total=tracked.reduce((a,r)=>a+r.expected,0);
    get("replayCoverage").textContent=done+"/"+tracked.length+" 个模型完整 · "+seeds+"/"+total+" 个种子";
    get("replayDownload").href="/api/lab/official-replay/leaderboard-"+view+".csv";
    get("replayTex").href="/api/lab/official-replay/leaderboard-"+view+".tex";
    const fields={
      auc:[["auc","AUC"],["pauc","pAUC"]],
      domains:[["auc_source","源域 AUC"],["auc_target","目标域 AUC"],["pauc","合并 pAUC"]],
      threshold:[["f1","F1"],["recall","召回率"],["precision","精确率"]]
    }[view];
    const splits=view==="threshold"?[["Eval",evalMachines]]:[["Eval",evalMachines],["Dev",devMachines]];
    const grid=document.createElement("table"),head=grid.createTHead();
    const group=head.insertRow(),machineRow=head.insertRow(),metric=head.insertRow();
    function th(row,text,colspan=1,rowspan=1,kind="") {
      const cell=document.createElement("th");
      cell.textContent=text;cell.colSpan=colspan;cell.rowSpan=rowspan;
      cell.className=kind;row.append(cell);
    }
    th(group,"模型 / Submission Code",1,3,"replay-model");
    th(group,"Eval 种子",1,3);
    for(const [split,machines] of splits){
      th(group,split==="Eval"?"Evaluation Dataset · 官方 Eval":"Development Dataset · Dev",
        1+machines.length*fields.length,1,"replay-"+split.toLowerCase());
      th(machineRow,"Ω",1,2);
      for(const machine of machines){
        th(machineRow,machine,fields.length);
        for(const [,label] of fields)th(metric,label);
      }
    }
    const body=grid.createTBody();
    const ranked=replay.leaderboard.filter(row=>row.method.toLowerCase().includes(query));
    const bestOmega=Object.fromEntries(splits.map(([split])=>[split,
      Math.max(...tracked.filter(r=>r[split]?.seeds===r.expected).map(r=>r[split].omega))]));
    for (const row of ranked) {
      const tr=body.insertRow(),state=coverage.get(row.method);
      const label=tr.insertCell();label.className="replay-model";label.textContent=row.method;
      if(row.archive_protocol){
        tr.className="replay-archive";
        label.title=row.archive_protocol==="joint"?"历史合训成绩":"已归档结果";
      }
      const seed=tr.insertCell();
      seed.textContent=(row.Eval?.seeds||0)+"/"+row.expected;
      if(state?.issues.length) seed.title=state.issues.map(i=>i.seed+" · "+i.status+" "+i.error).join("\n");
      for (const [split,machines] of splits){
        const data=row[split];
        const omega=tr.insertCell();omega.textContent=percent(data?.omega);
        if(data?.seeds===row.expected&&data?.omega===bestOmega[split])omega.className="replay-best";
        omega.title=data?.omega_sd==null?"":"种子标准差 "+percent(data.omega_sd)+"%";
        for(const machine of machines){
          for(const [key] of fields){
            tr.insertCell().textContent=percent(data?.machines[machine]?.[key]);
          }
        }
      }
    }
    get("replayTable").replaceChildren(grid);
    get("replayNote").textContent={
      auc:"单位为 %。单机型 AUC 是源域与目标域 AUC 的调和均值。Ω 每个划分分别计算。",
      domains:"单位为 %。每个域 AUC 使用该域正常录音和全部异常录音，pAUC 使用两域合并的测试集。",
      threshold:"单位为 %。F1、召回率和精确率使用各模型正常验证分数的 P95 阈值。"
    }[view];
  }

  async function refreshReplay() {
    try {
      const response=await fetch("/api/lab/official-replay");
      if(response.ok){replay=await response.json();renderReplay();}
    } finally {
      setTimeout(refreshReplay,30000);
    }
  }

  async function refresh() {
    try {
      const response=await fetch("/api/lab/gnl");
      if (!response.ok) return;
      data=await response.json();
      const picker=get("gnlDataset"),old=picker.value;
      const options=[...new Set(data.transfer.map(r=>r.dataset))];
      picker.replaceChildren(...options.map(key=>new Option(names[key]||key,key)));
      if (options.includes(old)) picker.value=old;
      else if (options.includes("dcase2026-official-eval")) picker.value="dcase2026-official-eval";
      renderOfficial();
      renderTransfer();
      table("gnlProgress",["适配器","轮次","训练损失","正常验证损失"],
        data.training.map(r=>[r.run,r.epoch,Number(r.train_loss).toFixed(4),Number(r.validation_loss).toFixed(4)]));
    } finally {
      setTimeout(refresh,20000);
    }
  }
  for (const id of ["gnlDataset","gnlBudget","gnlPolicy"]) get(id).onchange=renderTransfer;
  get("replayView").onchange=renderReplay;
  get("replaySearch").oninput=renderReplay;
  refresh();
  refreshReplay();
})();
