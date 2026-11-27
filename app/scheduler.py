"""调度核心：成组（gang）分配、抢占与队列诊断。

关键规则
--------
1. 多设备任务必须 *成组* 拿到资源：要么一次拿到满足显存、同机连接拓扑与团队配额
   的整组 GPU，要么一台都不拿（全有或全无）。
2. 被抢占作业的 GPU 先转为 RESERVED（残留预留）；下一轮调度若无法为它凑齐完整
   的一组（含其残留预留），则释放全部残留预留，避免占着位置饿死队列。
3. 同机 GPU 之间为 local 高速连接，跨机为 network；single_node 任务强制同机组。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .models import Cluster, GPU, GPUState, Job, JobState, Topology


@dataclass
class Feasibility:
    """一次成组可行性检查的结构化结果，供排程页逐组展示原因。"""
    feasible: bool
    candidate_gpu_ids: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)          # 不可用原因
    per_gpu: dict[str, dict] = field(default_factory=dict)    # 每块候选 GPU 的状态
    quota_remaining: int = 0
    quota_used: int = 0
    group_detail: dict = field(default_factory=dict)          # 选中组的连接拓扑说明


def _gpu_reason(cluster: Cluster, gpu: GPU, min_mem: int) -> str | None:
    """单块 GPU 对某个作业不可用的原因；None 表示可用。"""
    if gpu.memory_gb < min_mem:
        return f"显存不足（{gpu.memory_gb}GB < {min_mem}GB）"
    if gpu.state == GPUState.ALLOCATED:
        owner = cluster.jobs.get(gpu.job_id)
        owner_name = owner.name if owner else gpu.job_id
        return f"已分配给运行作业 {owner_name}"
    if gpu.state == GPUState.RESERVED:
        owner = cluster.jobs.get(gpu.job_id)
        owner_name = owner.name if owner else gpu.job_id
        return f"被 {owner_name} 残留预留（抢占可夺取）"
    return None


def _annotate(cluster: Cluster, gpus: list[GPU], min_mem: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for g in gpus:
        reason = _gpu_reason(cluster, g, min_mem)
        out[g.id] = {
            "node_id": g.node_id,
            "node_name": cluster.nodes[g.node_id].name,
            "memory_gb": g.memory_gb,
            "state": g.state.value,
            "usable": reason is None,
            "reason": reason or "空闲可用",
        }
    return out


def find_feasible_group(cluster: Cluster, job: Job,
                        allow_steal_reserved: bool = False,
                        extra_stealable: frozenset[str] | None = None) -> Feasibility:
    """为作业寻找一组可行 GPU。不修改集群状态（纯检查）。

    搜索顺序：先尝试把作业已有的残留预留 GPU 纳入组（接回优先），
    再在满足显存的空闲 GPU 中按节点聚合挑选。

    allow_steal_reserved=True 时（抢占路径），其他作业的残留预留卡也可被
    选入候选组——夺取后受害者将在本轮调度中重新裁决接回或释放。
    extra_stealable 用于抢占 *干跑*：把指定的、当前仍 ALLOCATED 的 GPU
    视为“抢占后可得”，从而在不动集群状态的前提下验证抢占能否成组。
    """
    extra_stealable = extra_stealable or frozenset()
    reasons: list[str] = []
    need = job.device_count
    used = cluster.team_usage(job.team_id)
    quota = cluster.teams[job.team_id].gpu_quota
    already_held = set(job.held_gpu_ids)
    # 干跑时，同团队受害者被抢占后会释放配额，需从投影用量中扣除
    dry_run_freed = 0
    if extra_stealable:
        dry_run_freed = sum(
            len(v.allocated_gpu_ids) for v in cluster.jobs.values()
            if v.state == JobState.RUNNING and v.priority < job.priority
            and v.team_id == job.team_id)
    # 分配后团队总持有量 = 现有用量 - 本作业已持有 - 干跑释放 + 新申请总量
    projected_usage = used - len(already_held) - dry_run_freed + need
    quota_remaining = max(0, quota - used)

    def _stealable(g: GPU) -> bool:
        if g.id in extra_stealable:
            return True
        return (allow_steal_reserved and g.state == GPUState.RESERVED
                and g.job_id != job.id)

    def _selectable(g: GPU) -> bool:
        # 空闲卡、抢占路径下可夺取的他人预留、以及作业自己的残留预留都可入组
        return (g.state == GPUState.FREE or _stealable(g)
                or (g.state == GPUState.RESERVED and g.job_id == job.id))

    # 1) 显存过滤：统计集群中所有显存达标的 GPU
    memory_ok = [g for g in cluster.gpus.values() if g.memory_gb >= job.min_memory_gb]
    if len(memory_ok) < need:
        reasons.append(
            f"全集群满足显存≥{job.min_memory_gb}GB 的 GPU 仅 {len(memory_ok)} 块，"
            f"少于需要的 {need} 块"
        )

    # 2) 残留预留是否仍然有效（显存达标且仍属于本作业）
    reserved_gpus = [cluster.gpus[gid] for gid in job.reserved_gpu_ids
                     if gid in cluster.gpus]
    stale = [g.id for g in reserved_gpus if g.memory_gb < job.min_memory_gb
             or g.job_id != job.id or g.state != GPUState.RESERVED]
    if stale:
        reasons.append(f"残留预留已失效: {', '.join(stale)}")

    # 可选池：空闲卡（+ 抢占路径下可夺取的他人预留卡 + 自有预留）
    selectable = [g for g in memory_ok if _selectable(g)]

    # 3) 拓扑：按节点分组
    by_node: dict[str, list[GPU]] = {}
    for g in selectable:
        by_node.setdefault(g.node_id, []).append(g)
    for g in reserved_gpus:
        by_node.setdefault(g.node_id, [])

    # 4) 配额检查（按分配后的总持有量判定，覆盖配额收缩场景）
    if projected_usage > quota:
        reasons.append(
            f"团队配额不足：成组后将持有 {projected_usage} 块，"
            f"超过配额 {quota}（当前已用 {used}，本作业已持有 {len(already_held)}）"
        )

    # 5) 选组
    selected: list[GPU] = list(reserved_gpus)
    detail: dict = {}

    if job.topology == Topology.SINGLE_NODE:
        # 强制同机：找一个能容纳整组（含已有预留）的节点
        candidate_nodes = set(by_node) | {g.node_id for g in selected}
        best_node = None
        for node_id in candidate_nodes:
            avail_here = [g for g in by_node.get(node_id, [])
                          if _selectable(g)]
            held_here = [g for g in selected if g.node_id == node_id]
            if len(held_here) + len(avail_here) >= need and \
                    all(g.node_id == node_id for g in selected):
                best_node = node_id
                break
        if best_node is None:
            held_nodes = {cluster.nodes[g.node_id].name for g in selected}
            if selected and len(held_nodes) > 1:
                reasons.append("残留预留跨多台机器，无法满足强制同机要求")
            else:
                node_caps = [
                    f"{cluster.nodes[nid].name} 可用 {len(gs)} 块"
                    for nid, gs in by_node.items()
                ]
                reasons.append(
                    f"没有单台节点能提供 {need} 块达标 GPU"
                    + ("（各节点: " + "；".join(node_caps) + "）" if node_caps else "")
                )
        else:
            avail_here = [g for g in by_node[best_node]
                          if _selectable(g)]
            selected.extend(avail_here[: need - len(selected)])
            detail = {
                "type": "single_node",
                "node_name": cluster.nodes[best_node].name,
                "local_links": need * (need - 1) // 2,
                "network_links": 0,
            }
    else:
        # ANY：同机优先 —— 先尝试最大的单节点，不够再跨节点补齐
        reserved_nodes = {g.node_id for g in selected}
        ordered_nodes = sorted(
            by_node,
            key=lambda nid: (nid in reserved_nodes,
                             len([g for g in by_node[nid]
                                  if _selectable(g)])),
            reverse=True,
        )
        for node_id in ordered_nodes:
            if len(selected) >= need:
                break
            avail_here = [g for g in by_node[node_id]
                          if (_selectable(g))
                          and g not in selected]
            selected.extend(avail_here[: need - len(selected)])
        if len(selected) < need:
            reasons.append(
                f"可用达标 GPU 共 {len(selectable)} 块，无法凑齐 {need} 块"
            )
        else:
            node_counts: dict[str, int] = {}
            for g in selected:
                node_counts[g.node_id] = node_counts.get(g.node_id, 0) + 1
            local = sum(c * (c - 1) // 2 for c in node_counts.values())
            total_pairs = need * (need - 1) // 2
            detail = {
                "type": "cross_node" if len(node_counts) > 1 else "single_node",
                "nodes": {cluster.nodes[nid].name: c for nid, c in node_counts.items()},
                "local_links": local,
                "network_links": total_pairs - local,
            }

    feasible = not reasons and len(selected) == need and projected_usage <= quota
    # 每块 GPU 的明细（全集群，含显存不足者，便于页面逐卡解释）
    annotated = _annotate(cluster, list(cluster.gpus.values()), job.min_memory_gb)

    return Feasibility(
        feasible=feasible,
        candidate_gpu_ids=[g.id for g in selected[:need]],
        reasons=reasons,
        per_gpu=annotated,
        quota_remaining=quota_remaining,
        quota_used=used,
        group_detail=detail,
    )


def _assign_group(cluster: Cluster, job: Job, gpu_ids: list[str]) -> None:
    """把一整组 GPU 分配给作业：自有预留转正式分配，空闲/夺取的卡直接占用。

    若组内含其他作业的残留预留卡，先从受害者的预留清单中摘除
    （受害者随后由调度循环裁决能否接回，不能则释放剩余预留）。
    """
    gpu_idset = set(gpu_ids)
    # 释放作业不在新组内的旧预留
    for gid in list(job.reserved_gpu_ids):
        if gid not in gpu_idset:
            _release_gpu(cluster, gid)
    job.reserved_gpu_ids = [gid for gid in job.reserved_gpu_ids if gid in gpu_idset]

    for gid in gpu_ids:
        gpu = cluster.gpus[gid]
        # 夺取他人预留：从原持有者清单摘除
        if gpu.state == GPUState.RESERVED and gpu.job_id != job.id:
            owner = cluster.jobs.get(gpu.job_id)
            if owner and gid in owner.reserved_gpu_ids:
                owner.reserved_gpu_ids.remove(gid)
        gpu.state = GPUState.ALLOCATED
        gpu.job_id = job.id
        if gid in job.reserved_gpu_ids:
            job.reserved_gpu_ids.remove(gid)
        job.allocated_gpu_ids.append(gid)
    job.state = JobState.RUNNING
    job.preempted_at = None
    job.log(f"成组分配 {len(gpu_ids)} 块 GPU: {', '.join(sorted(gpu_ids))}")


def _release_gpu(cluster: Cluster, gpu_id: str) -> None:
    gpu = cluster.gpus[gpu_id]
    gpu.state = GPUState.FREE
    gpu.job_id = None


def release_job_all(cluster: Cluster, job: Job) -> None:
    """释放作业持有的全部 GPU（含残留预留）。"""
    for gid in job.held_gpu_ids:
        if gid in cluster.gpus:
            _release_gpu(cluster, gid)
    job.allocated_gpu_ids.clear()
    job.reserved_gpu_ids.clear()


def preempt_job(cluster: Cluster, job: Job) -> None:
    """抢占一个运行作业：GPU 转为残留预留，作业进入 PREEMPTED。"""
    assert job.state == JobState.RUNNING
    for gid in job.allocated_gpu_ids:
        gpu = cluster.gpus[gid]
        gpu.state = GPUState.RESERVED  # 残留预留，等待接回
    job.reserved_gpu_ids = list(job.allocated_gpu_ids)
    job.allocated_gpu_ids.clear()
    job.state = JobState.PREEMPTED
    job.preempted_at = time.time()
    job.log(f"被抢占，{len(job.reserved_gpu_ids)} 块 GPU 转为残留预留")


def _try_preempt_for(cluster: Cluster, job: Job) -> bool:
    """通过抢占低优先级运行作业为 job 腾位——规划式抢占。

    先在 *干跑* 中逐步把候选受害者的 GPU 标记为“抢占后可得”，只有确认能为
    job 凑成完整的一组时，才真正抢占这组受害者；避免“抢了却放不下”导致
    受害者白白变成无法接回的残留预留。
    受害者被抢占后进入 PREEMPTED（残留预留），由 scheduling_pass 统一裁决
    能否成组接回，接不回则释放预留。
    """
    # 只有更高优先级（数值更大）的作业才有资格抢占
    victims = sorted(
        (j for j in cluster.jobs.values()
         if j.state == JobState.RUNNING and j.priority < job.priority),
        key=lambda j: (j.priority, j.created_at),  # 先牺牲优先级低、创建早的
    )
    chosen: list[Job] = []
    stealable: set[str] = set()
    for victim in victims:
        chosen.append(victim)
        stealable.update(victim.allocated_gpu_ids)
        # 干跑：这些 GPU 抢占后可得，集群状态保持不变
        feas = find_feasible_group(
            cluster, job,
            allow_steal_reserved=True,
            extra_stealable=frozenset(stealable))
        if feas.feasible:
            break
    else:
        return False  # 抢占所有更低优先级作业仍无法成组 → 一块都不抢

    # 精确抢占规划出的受害者
    for victim in chosen:
        preempt_job(cluster, victim)

    # 真实状态下复检并成组（正常必可行；失败则回滚，保证不留下无意义抢占）
    feas = find_feasible_group(cluster, job, allow_steal_reserved=True)
    if not feas.feasible:
        for victim in chosen:
            for gid in list(victim.reserved_gpu_ids):
                gpu = cluster.gpus[gid]
                gpu.state = GPUState.ALLOCATED
                gpu.job_id = victim.id
                victim.allocated_gpu_ids.append(gid)
            victim.reserved_gpu_ids.clear()
            victim.state = JobState.RUNNING
        return False

    _assign_group(cluster, job, feas.candidate_gpu_ids)
    names = "、".join(v.name for v in chosen)
    job.log(f"通过抢占 {names} 获得资源并启动")
    return True


def scheduling_pass(cluster: Cluster) -> dict:
    """执行调度直到固定点：按优先级、创建时间依次尝试成组分配排队/被抢占作业。

    被抢占作业（带残留预留）优先于普通排队作业处理，尽快接回。抢占可能在
    循环中产生新的 PREEMPTED 作业，因此反复执行直到没有新变化为止
    （优先级严格递减保证收敛）。
    """
    started: list[str] = []
    released: list[str] = []

    def _order_key(j: Job) -> tuple:
        # 被抢占且持有预留的最先接回；然后按优先级降序、创建时间升序
        return (0 if j.state == JobState.PREEMPTED else 1,
                -j.priority, j.created_at)

    for _ in range(len(cluster.jobs) + 2):  # 安全上限，正常远早于它收敛
        pending = [j for j in cluster.jobs.values()
                   if j.state in (JobState.QUEUED, JobState.PREEMPTED)]
        if not pending:
            break
        pending.sort(key=_order_key)
        changed = False

        for job in pending:
            feas = find_feasible_group(cluster, job)
            if feas.feasible:
                _assign_group(cluster, job, feas.candidate_gpu_ids)
                if job.id not in started:
                    started.append(job.id)
                changed = True
                continue

            # 接回失败且持有残留预留 → 释放残留，重新普通排队
            if job.state == JobState.PREEMPTED and job.reserved_gpu_ids:
                n = len(job.reserved_gpu_ids)
                release_job_all(cluster, job)
                job.state = JobState.QUEUED
                job.log(f"无足够位置成组接回，释放 {n} 块残留预留并重新排队")
                if job.id not in released:
                    released.append(job.id)
                changed = True
                # 释放后再试一次（此时它和普通作业一样从空闲池申请）
                feas2 = find_feasible_group(cluster, job)
                if feas2.feasible:
                    _assign_group(cluster, job, feas2.candidate_gpu_ids)
                    if job.id not in started:
                        started.append(job.id)
                    continue

            # 预留已被其他作业夺取、无卡可接的被抢占作业，回到普通排队
            if job.state == JobState.PREEMPTED and not job.reserved_gpu_ids:
                job.state = JobState.QUEUED
                job.log("残留预留已被其他作业夺取，转为普通排队")
                changed = True

            # 自动抢占：高优先级作业可抢占低优先级运行作业
            if cluster.auto_preemption and job.state == JobState.QUEUED:
                if _try_preempt_for(cluster, job):
                    if job.id not in started:
                        started.append(job.id)
                    changed = True

        if not changed:
            break

    return {"started": started, "reservations_released": released}


def diagnose_queue(cluster: Cluster) -> list[dict]:
    """为队列中每个待处理作业生成逐组可用性诊断（排程页使用）。"""
    out = []
    pending = [j for j in cluster.jobs.values()
               if j.state in (JobState.QUEUED, JobState.PREEMPTED)]
    pending.sort(key=lambda j: (0 if j.state == JobState.PREEMPTED else 1,
                                -j.priority, j.created_at))
    for job in pending:
        feas = find_feasible_group(cluster, job)
        team = cluster.teams[job.team_id]
        out.append({
            "job_id": job.id,
            "job_name": job.name,
            "team_id": job.team_id,
            "team_name": team.name,
            "state": job.state.value,
            "priority": job.priority,
            "device_count": job.device_count,
            "min_memory_gb": job.min_memory_gb,
            "topology": job.topology.value,
            "feasible": feas.feasible,
            "reasons": feas.reasons,
            "quota": team.gpu_quota,
            "quota_used": feas.quota_used,
            "quota_remaining": feas.quota_remaining,
            "reserved_gpu_ids": list(job.reserved_gpu_ids),
            "candidate_group": feas.candidate_gpu_ids,
            "group_detail": feas.group_detail,
            "gpu_candidates": [
                {"gpu_id": gid, **info} for gid, info in feas.per_gpu.items()
            ],
        })
    return out


def migrate_job(cluster: Cluster, job: Job, target_node_id: str | None = None) -> dict:
    """迁移一项运行中的作业：先整体腾空，再在（指定的）目标节点上重新成组。

    全有或全无语义同样适用——目标位置放不下则作业回队并释放原分配。
    """
    if job.state != JobState.RUNNING:
        raise ValueError("只能迁移运行中的作业")
    old_gpus = list(job.allocated_gpu_ids)
    old_nodes = sorted({cluster.nodes[cluster.gpus[g].node_id].name for g in old_gpus})
    # 整体腾空
    for gid in old_gpus:
        _release_gpu(cluster, gid)
    job.allocated_gpu_ids.clear()
    job.state = JobState.QUEUED
    job.log(f"开始迁移，腾空原节点 {', '.join(old_nodes)}")

    if target_node_id is not None:
        if target_node_id not in cluster.nodes:
            raise KeyError(f"目标节点不存在: {target_node_id}")
        # 临时强制同机到目标节点做检查
        saved_topo = job.topology
        job.topology = Topology.SINGLE_NODE
        # 仅允许目标节点：通过临时检查实现——直接构造候选
        node = cluster.nodes[target_node_id]
        free = [g for g in node.gpus if g.state == GPUState.FREE
                and g.memory_gb >= job.min_memory_gb]
        # 作业此时已腾空，团队当前用量即重新分配后的持有量基数
        projected = cluster.team_usage(job.team_id) + job.device_count
        if len(free) >= job.device_count and \
                projected <= cluster.teams[job.team_id].gpu_quota:
            picked = free[:job.device_count]
            job.topology = saved_topo
            _assign_group(cluster, job, [g.id for g in picked])
            job.log(f"迁移至节点 {node.name}")
            return {"status": "migrated", "node_name": node.name,
                    "gpu_ids": [g.id for g in picked]}
        job.topology = saved_topo
        job.log(f"目标节点 {node.name} 无法容纳整组，作业留在队列等待调度")
        return {"status": "queued", "reason": "目标节点空闲达标 GPU 或配额不足"}

    # 不指定目标：走正常调度，任意可行位置接回
    feas = find_feasible_group(cluster, job)
    if feas.feasible:
        _assign_group(cluster, job, feas.candidate_gpu_ids)
        new_nodes = {cluster.nodes[cluster.gpus[g].node_id].name
                     for g in feas.candidate_gpu_ids}
        job.log(f"迁移完成，新位置: {', '.join(sorted(new_nodes))}")
        return {"status": "migrated", "node_names": sorted(new_nodes),
                "gpu_ids": feas.candidate_gpu_ids}
    job.log("集群当前无位置整组接回，作业留在队列")
    return {"status": "queued", "reason": "集群无足够资源成组接回"}
