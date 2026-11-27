"""调度核心规则测试。"""
from app.models import Cluster, GPUState, JobState, Topology
from app.scheduler import (diagnose_queue, find_feasible_group, migrate_job,
                           preempt_job, scheduling_pass)


def make_cluster():
    c = Cluster()
    c.add_node("n-a100", [80] * 4)   # gpu-1..4
    c.add_node("n-v100", [32] * 4)   # gpu-5..8
    c.add_node("n-l40", [48] * 2)    # gpu-9..10
    c.add_team("alpha", quota=4)
    c.add_team("beta", quota=12)
    return c


# ---------- 1. 成组分配：全有或全无 ----------
def test_gang_all_or_nothing():
    c = make_cluster()
    t = list(c.teams.values())[0]   # alpha 配额 4
    runner = c.submit_job("runner", t.id, 3, 40, 10, Topology.SINGLE_NODE)
    scheduling_pass(c)
    assert runner.state == JobState.RUNNING

    job = c.submit_job("gang4", t.id, 4, 40, 5)
    scheduling_pass(c)
    # 配额已用 3，4 卡整组放不下 → 不允许部分分配
    assert job.state == JobState.QUEUED
    assert job.allocated_gpu_ids == [] and job.reserved_gpu_ids == []
    # 集群空闲卡数量不变（A100 剩 1 + L40 2 + V100 4 = 7）
    assert sum(1 for g in c.gpus.values() if g.state == GPUState.FREE) == 7


def test_gang_success_when_whole_group_available():
    c = make_cluster()
    t = list(c.teams.values())[1]   # beta 配额 10
    job = c.submit_job("gang4", t.id, 4, 40, 5)
    scheduling_pass(c)
    assert job.state == JobState.RUNNING
    assert len(job.allocated_gpu_ids) == 4
    # 同机优先：4 块全落在同一个节点
    nodes = {c.gpus[g].node_id for g in job.allocated_gpu_ids}
    assert len(nodes) == 1


# ---------- 2. 显存约束 ----------
def test_memory_filter():
    c = make_cluster()
    t = list(c.teams.values())[1]
    job = c.submit_job("bigmem", t.id, 8, 48, 5)  # 仅 4×80 + 2×48 = 6 块达标
    result = find_feasible_group(c, job)
    assert not result.feasible
    assert any("显存" in r for r in result.reasons)


# ---------- 3. 拓扑：强制同机与跨机连接标注 ----------
def test_single_node_enforced():
    c = make_cluster()
    t = list(c.teams.values())[1]
    # A100(4) + L40(2) 共 6 块 ≥48GB，但没有单节点能放 6 块
    job = c.submit_job("six-same-node", t.id, 6, 48, 5, Topology.SINGLE_NODE)
    result = find_feasible_group(c, job)
    assert not result.feasible
    assert any("单台节点" in r for r in result.reasons)


def test_cross_node_group_records_network_links():
    # 让每个节点的空闲达标卡都凑不满 3 块，强制跨机选组
    c = make_cluster()
    t = list(c.teams.values())[1]
    c.submit_job("f-a100", t.id, 3, 40, 10, Topology.SINGLE_NODE)  # A100 剩 1
    c.submit_job("f-v100", t.id, 3, 24, 10, Topology.SINGLE_NODE)  # V100 剩 1
    c.submit_job("f-l40", t.id, 1, 40, 10, Topology.SINGLE_NODE)   # L40 剩 1
    scheduling_pass(c)
    job = c.submit_job("x", t.id, 3, 32, 5)  # 1×A100 + 1×V100 + 1×L40 跨三机
    result = find_feasible_group(c, job)
    assert result.feasible
    assert result.group_detail["type"] == "cross_node"
    assert result.group_detail["network_links"] >= 1
    assert result.group_detail["local_links"] >= 0


def test_local_connectivity_within_node():
    c = make_cluster()
    t = list(c.teams.values())[1]
    job = c.submit_job("local4", t.id, 4, 32, 5)
    result = find_feasible_group(c, job)
    assert result.feasible
    assert result.group_detail["local_links"] == 6  # C(4,2)
    assert result.group_detail["network_links"] == 0


# ---------- 4. 团队配额（预留也计入） ----------
def test_team_quota_blocks_assignment():
    c = make_cluster()
    alpha, beta = list(c.teams.values())
    runner = c.submit_job("alpha-runner", alpha.id, 4, 24, 10)
    scheduling_pass(c)
    assert c.team_usage(alpha.id) == 4  # 配额打满
    blocked = c.submit_job("alpha-more", alpha.id, 1, 16, 5)
    result = find_feasible_group(c, blocked)
    assert not result.feasible
    assert any("配额" in r for r in result.reasons)
    # beta 不受影响
    free_beta = c.submit_job("beta-1", beta.id, 1, 16, 5)
    assert find_feasible_group(c, free_beta).feasible


def test_reserved_gpus_count_against_quota():
    c = make_cluster()
    alpha = list(c.teams.values())[0]  # 配额 4
    job = c.submit_job("alpha-4", alpha.id, 4, 24, 10)
    scheduling_pass(c)
    preempt_job(c, job)
    assert job.state == JobState.PREEMPTED
    assert c.team_usage(alpha.id) == 4  # 残留预留仍占配额
    other = c.submit_job("alpha-other", alpha.id, 1, 16, 5)
    assert not find_feasible_group(c, other).feasible


# ---------- 5. 抢占与残留预留释放 ----------
def test_preemption_resumes_when_room_exists():
    # 专用异构集群：A 节点 4×80GB，B 节点 2×48GB
    c = Cluster()
    c.add_node("node-A", [80] * 4)
    c.add_node("node-B", [48] * 2)
    t_victim = c.add_team("victim-team", quota=4)
    t_agg = c.add_team("agg-team", quota=4)
    node_a, node_b = list(c.nodes.values())

    # 受害者占满 A 节点 4 卡（拓扑 ANY，允许日后跨机接回）
    victim = c.submit_job("victim", t_victim.id, 4, 40, 5)
    scheduling_pass(c)
    assert {c.gpus[g].node_id for g in victim.allocated_gpu_ids} == {node_a.id}

    # 抢占者要求 64GB 显存 → 只有 A 节点达标且全满，必须抢占
    agg = c.submit_job("aggressor", t_agg.id, 1, 64, 20)
    scheduling_pass(c)

    assert agg.state == JobState.RUNNING
    assert c.gpus[agg.allocated_gpu_ids[0]].node_id == node_a.id
    # 受害者被抢 1 卡后持 3 块预留，在 B 节点补 1 块整组接回（跨机组）
    assert victim.state == JobState.RUNNING
    assert len(victim.allocated_gpu_ids) == 4
    victim_nodes = {c.gpus[g].node_id for g in victim.allocated_gpu_ids}
    assert victim_nodes == {node_a.id, node_b.id}
    assert not set(victim.allocated_gpu_ids) & set(agg.allocated_gpu_ids)
    # 接回后无残留预留遗留
    assert all(g.state != GPUState.RESERVED for g in c.gpus.values())


def test_preemption_releases_reservation_when_cannot_resume():
    c = make_cluster()
    alpha, beta = list(c.teams.values())
    # alpha 4 卡强制同机跑满 A100
    victim = c.submit_job("alpha-4node", alpha.id, 4, 40, 5, Topology.SINGLE_NODE)
    scheduling_pass(c)
    victim_gpus = set(victim.allocated_gpu_ids)

    # beta 高优作业抢占 3 块 A100 → alpha 同机 4 卡无处接回 → 预留必须释放
    agg = c.submit_job("beta-take3", beta.id, 3, 40, 20, Topology.SINGLE_NODE)
    scheduling_pass(c)

    assert agg.state == JobState.RUNNING
    assert victim.state == JobState.QUEUED
    assert victim.reserved_gpu_ids == [] and victim.allocated_gpu_ids == []
    # 原 GPU 要么被新作业占用，要么回到空闲，绝无 RESERVED 残留
    for gid in victim_gpus:
        assert c.gpus[gid].state in (GPUState.ALLOCATED, GPUState.FREE)
    assert not any(g.state == GPUState.RESERVED for g in c.gpus.values())
    assert any("残留预留" in h for h in victim.history)


def test_manual_preempt_then_resume_or_release():
    c = make_cluster()
    alpha, beta = list(c.teams.values())
    victim = c.submit_job("v", alpha.id, 4, 40, 10, Topology.SINGLE_NODE)
    scheduling_pass(c)
    # 手动抢占：位置仍空着 → 应原样接回
    preempt_job(c, victim)
    assert len(victim.reserved_gpu_ids) == 4
    scheduling_pass(c)
    assert victim.state == JobState.RUNNING

    # 再让高优作业抢走 3 块 → 无法接回 → 释放
    agg = c.submit_job("agg", beta.id, 3, 40, 30, Topology.SINGLE_NODE)
    scheduling_pass(c)
    assert agg.state == JobState.RUNNING
    assert victim.state == JobState.QUEUED
    assert victim.reserved_gpu_ids == []


def test_quota_shrink_releases_unplaceable_reservation():
    c = make_cluster()
    alpha = list(c.teams.values())[0]  # 配额 4
    job = c.submit_job("j", alpha.id, 4, 24, 10)
    scheduling_pass(c)
    preempt_job(c, job)
    assert job.state == JobState.PREEMPTED
    # 配额收缩到 2：4 卡预留接回后将超配额 → 释放预留并回队
    alpha.gpu_quota = 2
    scheduling_pass(c)
    assert job.state == JobState.QUEUED
    assert job.reserved_gpu_ids == []
    assert all(g.state == GPUState.FREE for g in c.gpus.values())


# ---------- 6. 迁移 ----------
def test_migrate_to_target_node_success():
    c = make_cluster()
    beta = list(c.teams.values())[1]
    job = c.submit_job("mig", beta.id, 2, 32, 5)
    scheduling_pass(c)
    target = next(n for n in c.nodes.values() if n.name == "n-v100")
    result = migrate_job(c, job, target.id)
    assert result["status"] == "migrated"
    assert all(c.gpus[g].node_id == target.id for g in job.allocated_gpu_ids)


def test_migrate_to_full_node_returns_to_queue():
    c = make_cluster()
    beta = list(c.teams.values())[1]
    v100 = next(n for n in c.nodes.values() if n.name == "n-v100")
    # 占满 V100 的 4 块（同机优先可能先落到 A100，提交后显式迁入）
    fill = c.submit_job("fill-v100", beta.id, len(v100.gpus), 24, 10,
                        Topology.SINGLE_NODE)
    scheduling_pass(c)
    migrate_job(c, fill, v100.id)
    assert all(g.state == GPUState.ALLOCATED for g in v100.gpus)

    job = c.submit_job("mig", beta.id, 2, 24, 5)
    scheduling_pass(c)
    assert job.state == JobState.RUNNING
    result = migrate_job(c, job, v100.id)
    assert result["status"] == "queued"
    assert job.state == JobState.QUEUED
    assert job.allocated_gpu_ids == []  # 原分配已腾空，不留残留
    assert not any(g.state == GPUState.RESERVED for g in c.gpus.values())


# ---------- 7. 诊断与调度公平性 ----------
def test_diagnostics_per_gpu_reasons():
    c = make_cluster()
    alpha = list(c.teams.values())[0]
    c.submit_job("runner", alpha.id, 4, 40, 10, Topology.SINGLE_NODE)
    scheduling_pass(c)
    blocked = c.submit_job("blocked", alpha.id, 1, 64, 5)
    diag = diagnose_queue(c)
    entry = next(x for x in diag if x["job_id"] == blocked.id)
    assert not entry["feasible"]
    # 全集群每块 GPU 都带原因
    assert len(entry["gpu_candidates"]) == len(c.gpus)
    assert all("reason" in g for g in entry["gpu_candidates"])
    reasons = " ".join(g["reason"] for g in entry["gpu_candidates"])
    assert "显存不足" in reasons and "已分配" in reasons


def test_priority_ordering():
    c = make_cluster()
    beta = list(c.teams.values())[1]
    # 占掉 A100 3 块、L40 2 块后，≥40GB 空闲卡只剩 A100 1 块
    c.submit_job("r1", beta.id, 3, 40, 10)
    c.submit_job("r2", beta.id, 2, 48, 10)
    scheduling_pass(c)
    low = c.submit_job("low", beta.id, 1, 40, 1)
    high = c.submit_job("high", beta.id, 1, 40, 99)
    scheduling_pass(c)
    assert high.state == JobState.RUNNING
    assert low.state == JobState.QUEUED


# ---------- 8. 回归：固定点循环幂等、无僵尸 PREEMPTED ----------
def test_scheduling_pass_is_idempotent_and_no_zombie_preempted():
    # 满集群 + 高优作业触发连锁抢占的压力场景
    c = Cluster()
    c.add_node("A", [80] * 4)
    c.add_node("B", [80] * 4)
    t1 = c.add_team("t1", quota=8)
    t2 = c.add_team("t2", quota=8)
    for i in range(4):
        c.submit_job(f"low-{i}", t1.id, 2, 40, 5)
    scheduling_pass(c)
    assert all(g.state == GPUState.ALLOCATED for g in c.gpus.values())

    c.auto_preemption = True
    for i in range(3):
        c.submit_job(f"high-{i}", t2.id, 2, 40, 20)
    result = scheduling_pass(c)

    # started / released 中每个作业至多出现一次
    assert len(result["started"]) == len(set(result["started"]))
    assert len(result["reservations_released"]) == \
        len(set(result["reservations_released"]))
    # 不存在“无任何预留”的僵尸 PREEMPTED 作业
    assert all(
        not (j.state == JobState.PREEMPTED and not j.reserved_gpu_ids)
        for j in c.jobs.values()
    )
    # 再跑一轮必须是幂等空操作
    again = scheduling_pass(c)
    assert again == {"started": [], "reservations_released": []}
    # GPU 占用关系始终一致：每块被持有的卡都能追溯到持有作业
    for g in c.gpus.values():
        if g.is_held():
            owner = c.jobs[g.job_id]
            assert g.id in owner.held_gpu_ids


def test_stolen_reservation_owner_list_stays_consistent():
    # 夺取他人预留后，受害者预留清单与 GPU.job_id 必须保持双向一致
    c = Cluster()
    c.add_node("A", [80] * 4)
    t1 = c.add_team("t1", quota=4)
    t2 = c.add_team("t2", quota=4)
    victim = c.submit_job("victim", t1.id, 4, 40, 5, Topology.SINGLE_NODE)
    scheduling_pass(c)
    preempt_job(c, victim)
    agg = c.submit_job("agg", t2.id, 2, 40, 20, Topology.SINGLE_NODE)
    c.auto_preemption = True
    scheduling_pass(c)
    assert agg.state == JobState.RUNNING
    # 被夺走的卡不能还留在受害者预留清单里
    assert not set(victim.reserved_gpu_ids) & set(agg.allocated_gpu_ids)
    for g in c.gpus.values():
        if g.state == GPUState.RESERVED:
            assert g.id in c.jobs[g.job_id].reserved_gpu_ids
