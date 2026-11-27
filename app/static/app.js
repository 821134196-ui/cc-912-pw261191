/* 模拟 GPU 训练调度台前端（原生 JS，无构建步骤） */
const $ = (sel) => document.querySelector(sel);
let state = null;

const STATE_LABEL = { queued: "排队中", running: "运行中", preempted: "被抢占",
  completed: "已完成", failed: "已取消" };
const TOPO_LABEL = { any: "同机优先/可跨机", single_node: "强制同机" };

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({}))).detail || res.statusText;
    throw new Error(detail);
  }
  return res.json();
}

function flash(msg, isErr = false) {
  const el = $("#flash");
  el.textContent = msg;
  el.className = "flash" + (isErr ? " err" : "");
  clearTimeout(flash._t);
  flash._t = setTimeout(() => el.classList.add("hidden"), 4000);
}

async function refresh() {
  [state] = await Promise.all([api("/api/state")]);
  render();
}

/* ---------------- KPI ---------------- */
function renderKpis() {
  const s = state.summary;
  const items = [
    ["GPU 总数", s.gpu_total], ["空闲", s.gpu_free],
    ["运行占用", s.gpu_allocated], ["残留预留", s.gpu_reserved],
    ["运行作业", s.jobs_running], ["待处理作业", s.jobs_pending],
  ];
  $("#kpis").innerHTML = items.map(([l, v]) =>
    `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
}

/* ---------------- 集群 ---------------- */
function renderNodes() {
  $("#nodes").innerHTML = state.nodes.map(n => {
    const gpus = n.gpus.map(g => `
      <div class="gpu ${g.state}">
        <div class="gid">${g.id}</div>
        <div class="mem">${g.memory_gb} GB</div>
        <div class="owner">${g.job_name ? g.job_name + (g.state === "reserved" ? "（预留）" : "") : "空闲"}</div>
      </div>`).join("");
    const localPairs = n.gpus.length * (n.gpus.length - 1) / 2;
    return `<div class="node">
      <div class="node-head">
        <span class="node-name">🖥 ${n.name}</span>
        <span class="gpu-mini">${n.gpus.length} 卡 · ${n.gpus.filter(g => g.state === "free").length} 空闲</span>
      </div>
      <div class="gpu-row">${gpus}</div>
      <div class="link-note">机内 ${localPairs} 对 GPU 走 local 高速互联；与其他节点之间仅 network</div>
    </div>`;
  }).join("");
}

/* ---------------- 团队配额 ---------------- */
function renderTeams() {
  $("#teams").innerHTML = state.teams.map(t => {
    const pct = t.gpu_quota ? Math.min(100, Math.round(t.used / t.gpu_quota * 100)) : 0;
    const over = t.used > t.gpu_quota;
    return `<div class="team-row">
      <div class="team-top">
        <b>${t.name}</b>
        <span class="quota-edit">
          配额 <input type="number" min="0" value="${t.gpu_quota}" data-team="${t.id}" class="quota-input"> GPU
          <button class="small" data-quota-team="${t.id}">调整</button>
        </span>
      </div>
      <div class="meter"><i class="${over ? "over" : ""}" style="width:${pct}%"></i></div>
      <div class="quota-text">已用 ${t.used} / ${t.gpu_quota}（含预留）· ${t.job_count} 个作业</div>
    </div>`;
  }).join("");

  $("#formTeam").innerHTML = state.teams.map(t =>
    `<option value="${t.id}">${t.name}（配额 ${t.gpu_quota}）</option>`).join("");

  document.querySelectorAll("[data-quota-team]").forEach(btn => {
    btn.onclick = async () => {
      const teamId = btn.dataset.quotaTeam;
      const input = document.querySelector(`.quota-input[data-team="${teamId}"]`);
      try {
        const r = await api(`/api/teams/${teamId}/quota`, {
          method: "PATCH", body: JSON.stringify({ gpu_quota: Number(input.value) }),
        });
        flash(`配额已调整：${r.old_quota} → ${r.new_quota}，当前使用 ${r.used}`);
        await refresh();
      } catch (e) { flash(e.message, true); }
    };
  });
}

/* ---------------- 队列诊断 ---------------- */
function groupDetailHtml(d) {
  if (!d || !d.type) return "";
  if (d.type === "single_node")
    return `<div>组内全部同机：<b>${d.node_name || ""}</b>，${d.local_links} 对 local 连接，0 跨机</div>`;
  const nodes = Object.entries(d.nodes || {}).map(([k, v]) => `${k}×${v}`).join("，");
  return `<div>跨机组：${nodes} — <b>${d.local_links}</b> 对 local，<b>${d.network_links}</b> 对 network 连接</div>`;
}

async function renderDiagnostics() {
  const diag = await api("/api/queue/diagnostics");
  if (!diag.length) {
    $("#diagnostics").innerHTML = `<p class="hint">队列为空，所有作业均已落地。</p>`;
    return;
  }
  $("#diagnostics").innerHTML = diag.map(d => {
    const picked = new Set(d.candidate_group);
    const reasons = d.feasible
      ? `<ul class="reasons"><li class="ok-item">✓ 可成组启动：显存、拓扑与团队配额均满足</li></ul>`
      : `<ul class="reasons">${d.reasons.map(r => `<li>${r}</li>`).join("")}</ul>`;
    const chips = d.gpu_candidates.map(g => {
      const cls = ["chip", g.usable ? "usable" : "blocked", picked.has(g.gpu_id) ? "picked" : ""]
        .filter(Boolean).join(" ");
      return `<span class="${cls}">
        <b>${g.gpu_id}</b>
        <small>${g.node_name} · ${g.memory_gb}GB</small>
        <small class="${g.usable ? "r-ok" : "r-bad"}">${g.reason}</small>
      </span>`;
    }).join("");
    return `<div class="diag ${d.feasible ? "ok" : "bad"}">
      <div class="diag-head">
        <div><b>${d.job_name}</b> <span class="gpu-mini">（${d.team_name}）</span></div>
        <div>
          <span class="badge state-${d.state}">${STATE_LABEL[d.state]}</span>
          <span class="badge ${d.feasible ? "ok" : "bad"}">${d.feasible ? "可整组启动" : "暂不可调度"}</span>
        </div>
      </div>
      <div class="gpu-mini" style="margin-top:6px">
        需要 <b>${d.device_count}</b> 块显存≥${d.min_memory_gb}GB · ${TOPO_LABEL[d.topology]}
        · 优先级 ${d.priority} · 团队配额 ${d.quota_used}/${d.quota}（剩 ${d.quota_remaining}）
        ${d.reserved_gpu_ids.length ? `· 残留预留 ${d.reserved_gpu_ids.join(", ")}` : ""}
      </div>
      ${reasons}
      <div class="group-box">
        <div class="ttl">逐组设备诊断（蓝框为选中的候选组；红框设备给出不可用原因）</div>
        ${chips}
        ${groupDetailHtml(d.group_detail)}
      </div>
    </div>`;
  }).join("");
}

/* ---------------- 作业 ---------------- */
function gpuListHtml(ids) {
  if (!ids.length) return '<span class="gpu-mini">—</span>';
  return ids.map(id => {
    const g = state.nodes.flatMap(n => n.gpus).find(x => x.id === id);
    return `<b>${id}</b>(${g ? g.node_name : "?"}/${g ? g.memory_gb : "?"}GB)`;
  }).join(" ");
}

function renderJobs() {
  const rows = state.jobs.map(j => {
    const nodeOptions = state.nodes.map(n =>
      `<option value="${n.id}">${n.name}</option>`).join("");
    const running = j.state === "running";
    return `<tr>
      <td><b>${j.name}</b><br><span class="gpu-mini">${j.id}</span>
        <details class="gpu-mini"><summary>事件流水</summary>${j.history.map(h => `<div>${h}</div>`).join("")}</details>
      </td>
      <td>${j.team_name}</td>
      <td>${j.device_count} 卡<br><span class="gpu-mini">≥${j.min_memory_gb}GB · ${TOPO_LABEL[j.topology]}</span></td>
      <td>${j.priority}</td>
      <td><span class="badge state-${j.state}">${STATE_LABEL[j.state]}</span></td>
      <td class="gpu-mini">运行: ${gpuListHtml(j.allocated_gpu_ids)}<br>预留: ${gpuListHtml(j.reserved_gpu_ids)}</td>
      <td class="actions">
        ${running ? `
          <button class="small danger" data-preempt="${j.id}">抢占</button>
          <button class="small" data-migrate="${j.id}">迁移到</button>
          <select class="node-select" data-migrate-node="${j.id}">
            <option value="">任意可行节点</option>${nodeOptions}
          </select>
          <button class="small" data-complete="${j.id}">完成</button>` : ""}
        <button class="small danger" data-cancel="${j.id}">取消</button>
      </td>
    </tr>`;
  }).join("");
  $("#jobs").innerHTML = `<table>
    <thead><tr><th>作业</th><th>团队</th><th>需求</th><th>优先级</th><th>状态</th><th>GPU</th><th>操作</th></tr></thead>
    <tbody>${rows}</tbody></table>`;

  document.querySelectorAll("[data-preempt]").forEach(b => b.onclick = async () => {
    try { await api(`/api/jobs/${b.dataset.preempt}/preempt`, { method: "POST" });
      flash("已抢占：调度器将尝试整组接回，接不回则释放残留预留"); await refresh();
    } catch (e) { flash(e.message, true); }
  });
  document.querySelectorAll("[data-migrate]").forEach(b => b.onclick = async () => {
    const sel = document.querySelector(`[data-migrate-node="${b.dataset.migrate}"]`);
    try {
      const r = await api(`/api/jobs/${b.dataset.migrate}/migrate`, {
        method: "POST", body: JSON.stringify({ target_node_id: sel.value || null }),
      });
      flash(r.migration.status === "migrated"
        ? `作业已迁移至 ${r.migration.node_name || (r.migration.node_names || []).join(", ")}`
        : `目标位置放不下整组，作业已回队：${r.migration.reason}`);
      await refresh();
    } catch (e) { flash(e.message, true); }
  });
  document.querySelectorAll("[data-complete]").forEach(b => b.onclick = async () => {
    await api(`/api/jobs/${b.dataset.complete}/complete`, { method: "POST" });
    flash("作业完成，资源释放并触发调度"); await refresh();
  });
  document.querySelectorAll("[data-cancel]").forEach(b => b.onclick = async () => {
    await api(`/api/jobs/${b.dataset.cancel}`, { method: "DELETE" });
    flash("作业已取消"); await refresh();
  });
}

async function render() {
  renderKpis();
  renderNodes();
  renderTeams();
  renderJobs();
  await renderDiagnostics();
  $("#autoPreempt").checked = state.auto_preemption;
}

/* ---------------- 事件 ---------------- */
$("#btnRun").onclick = async () => {
  const r = await api("/api/scheduler/run", { method: "POST" });
  const { started, reservations_released } = r.result;
  flash(`调度完成：启动 ${started.length} 项，释放残留预留 ${reservations_released.length} 项`);
  await refresh();
};
$("#autoPreempt").onchange = async (e) => {
  await api("/api/scheduler/auto-preemption", {
    method: "POST", body: JSON.stringify({ enabled: e.target.checked }),
  });
  flash(`自动抢占已${e.target.checked ? "开启" : "关闭"}`);
};
$("#jobForm").onsubmit = async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const body = Object.fromEntries(fd.entries());
  body.device_count = Number(body.device_count);
  body.min_memory_gb = Number(body.min_memory_gb);
  body.priority = Number(body.priority);
  try {
    await api("/api/jobs", { method: "POST", body: JSON.stringify(body) });
    flash(`作业「${body.name}」已提交并入队`);
    e.target.reset();
    await refresh();
  } catch (err) { flash(err.message, true); }
};

refresh().catch(e => flash(e.message, true));
