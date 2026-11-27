"""API 端到端测试：配额调整、迁移、抢占、诊断与静态页。"""
import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.models import JobState


@pytest.fixture()
def client():
    # 每个测试用全新种子状态：通过重新导入模块实现
    import app.main as m
    m.cluster = m.build_seed_cluster()
    return TestClient(app)


def test_index_and_state(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "调度台" in r.text
    s = client.get("/api/state").json()
    assert s["summary"]["gpu_total"] == 16
    assert len(s["nodes"]) == 3 and len(s["teams"]) == 3


def test_diagnostics_structure(client):
    diag = client.get("/api/queue/diagnostics").json()
    assert diag, "种子场景应有排队作业"
    entry = diag[0]
    assert {"job_id", "feasible", "reasons", "gpu_candidates",
            "quota", "quota_used", "quota_remaining"} <= set(entry)
    # 每块 GPU 都带逐卡原因
    assert len(entry["gpu_candidates"]) == 16
    assert all("reason" in g for g in entry["gpu_candidates"])


def test_quota_adjust_blocks_then_allows(client):
    state = client.get("/api/state").json()
    beta = next(t for t in state["teams"] if "Beta" in t["name"])
    # 收缩到当前用量：排队的 beta 作业依然受配额阻挡
    r = client.patch(f"/api/teams/{beta['id']}/quota",
                     json={"gpu_quota": beta["used"]})
    assert r.json()["new_quota"] == beta["used"]
    diag = client.get("/api/queue/diagnostics").json()
    blocked = next(d for d in diag if d["job_name"] == "beta-data-eval")
    assert any("配额" in x for x in blocked["reasons"])

    # 放开配额后该作业仍可能受物理资源限制，但配额原因应消失
    client.patch(f"/api/teams/{beta['id']}/quota", json={"gpu_quota": 16})
    diag = client.get("/api/queue/diagnostics").json()
    blocked = next(d for d in diag if d["job_name"] == "beta-data-eval")
    assert not any("配额" in x for x in blocked["reasons"])


def test_migrate_running_job_via_api(client):
    state = client.get("/api/state").json()
    job = next(j for j in state["jobs"] if j["state"] == "running")
    nodes = state["nodes"]
    # 迁到当前所在节点之外的节点（若放不下应回队，两种结果都合法且字段完整）
    current_node = next(g["node_id"] for n in nodes for g in n["gpus"]
                        if g["id"] == job["allocated_gpu_ids"][0])
    target = next(n["id"] for n in nodes if n["id"] != current_node)
    r = client.post(f"/api/jobs/{job['id']}/migrate",
                    json={"target_node_id": target})
    assert r.status_code == 200
    assert r.json()["migration"]["status"] in ("migrated", "queued")


def test_manual_preempt_and_reservation_release(client):
    # 开启自动抢占，让高优先级排队作业驱动一次完整抢占链
    client.post("/api/scheduler/auto-preemption", json={"enabled": True})
    r = client.post("/api/scheduler/run")
    assert r.status_code == 200
    state = client.get("/api/state").json()
    # 高优先级 beta-dpo 必须启动
    dpo = next(j for j in state["jobs"] if j["name"] == "beta-dpo-highpri")
    assert dpo["state"] == JobState.RUNNING.value
    # 集群中不允许出现“无主”的残留预留（每个 RESERVED 都挂在一个待处理作业上）
    reserved = [g for n in state["nodes"] for g in n["gpus"]
                if g["state"] == "reserved"]
    pending_ids = {j["id"] for j in state["jobs"]
                   if j["state"] in ("queued", "preempted")}
    for g in reserved:
        assert g["job_id"] in pending_ids


def test_manual_preempt_button_on_running_job(client):
    state = client.get("/api/state").json()
    job = next(j for j in state["jobs"] if j["state"] == "running")
    r = client.post(f"/api/jobs/{job['id']}/preempt", json={})
    assert r.status_code == 200
    # 手动抢占后调度器立刻裁决：能接回则 running，不能则 queued 且无预留遗留
    assert r.json()["state"] in ("running", "queued")
    state2 = client.get("/api/state").json()
    for n in state2["nodes"]:
        for g in n["gpus"]:
            if g["state"] == "reserved":
                assert g["job_id"] != job["id"] or r.json()["state"] == "preempted"


def test_submit_job_validation(client):
    state = client.get("/api/state").json()
    team_id = state["teams"][0]["id"]
    r = client.post("/api/jobs", json={
        "name": "x", "team_id": team_id, "device_count": 0,
        "min_memory_gb": 10, "priority": 1,
    })
    assert r.status_code == 422
    r = client.post("/api/jobs", json={
        "name": "api-job", "team_id": team_id, "device_count": 1,
        "min_memory_gb": 10, "priority": 1, "topology": "any",
    })
    assert r.status_code == 201


def test_complete_job_frees_capacity(client):
    state = client.get("/api/state").json()
    # 选最小的运行作业，避免完成后被其他排队作业立刻整批接回造成波动
    job = min((j for j in state["jobs"] if j["state"] == "running"),
              key=lambda j: j["device_count"])
    r = client.post(f"/api/jobs/{job['id']}/complete")
    assert r.status_code == 200
    after = client.get("/api/state").json()
    done = next(j for j in after["jobs"] if j["id"] == job["id"])
    assert done["state"] == "completed"
    assert done["allocated_gpu_ids"] == []
    # 该作业的 GPU 不再挂在它名下
    held = {g["id"] for n in after["nodes"] for g in n["gpus"]
            if g["job_id"] == job["id"]}
    assert held == set()
