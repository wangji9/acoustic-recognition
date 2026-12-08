(() => {
  const get = id => document.getElementById(id);
  const percent = value => Number.isFinite(Number(value)) ? (Number(value)*100).toFixed(2) : "—";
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
  function renderReplay() {
    if (!replay) return;
    const split=get("replaySplit").value,query=get("replaySearch").value.toLowerCase();
    const coverage=new Map(replay.coverage.map(r=>[r.method,r]));
    const scored=new Map(replay[split].map(r=>[r.method,r]));
    const methods=replay.dev.map(r=>r.method).filter(name=>name.toLowerCase().includes(query));
    methods.sort((a,b)=>(Number(scored.get(b)?.omega)||0)-(Number(scored.get(a)?.omega)||0));
    const done=replay.coverage.filter(r=>r.complete===r.expected).length;
    const seeds=replay.coverage.reduce((a,r)=>a+r.complete,0);
    const total=replay.coverage.reduce((a,r)=>a+r.expected,0);
    get("replayCoverage").textContent=done+"/"+replay.coverage.length+" 个模型完整 · "+seeds+"/"+total+" 个种子";
    get("replayDownload").href="/api/lab/official-replay/all-methods-"+split+".csv";
    table("replayTable",["方法","有效种子","源域 AUC %","目标域 AUC %","pAUC %","Ω %","状态"],methods.map(method=>{
      const r=scored.get(method),state=coverage.get(method);
      const status=split==="dev"?"已归档":state?.complete===state?.expected?"完整":
        state?.issues.length ? "待复验 · "+state.issues[0].status : "排队 / 运行中";
      return [method,r?.seeds||0,...["auc_source","auc_target","pauc","omega"].map(k=>percent(r?.[k])),status];
    }));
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
  get("replaySplit").onchange=renderReplay;
  get("replaySearch").oninput=renderReplay;
  refresh();
  refreshReplay();
})();
