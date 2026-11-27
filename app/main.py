from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .models import GPUState, JobState, Topology
from .scheduler import (diagnose_queue, migrate_job, preempt_job,
                        release_job_all, scheduling_pass)
from .seed import build_seed_cluster

app = FastAPI(title="模拟 GPU 训练调度系统", version="1.0.0")
cluster = build_seed_cluster()


# ---------------- 序列化 ----------------
def gpu_view(g):
    job = cluster.jobs.get(g.job_id) if g.job_id else None
    node = cluster.nodes[g.node_id]
    return {
        "id": g.id,
        "node_id": g.node_id,
        "node_name": node.name,
        "memory_gb": g.memory_gb,
        "state": g.state.value,
        "job_id": g.job_id,
        "job_name": job.name if job else None,
    }


def job_view(j):
    return {
        "id": j.id,
        "name": j.name,
        "team_id": j.team_id,
        "team_name": cluster.teams[j.team_id].name,
        "device_count": j.device_count,
        "min_memory_gb": j.min_memory_gb,
        "priority": j.priority,
        "topology": j.topology.value,
        "state": j.state.value,
        "allocated_gpu_ids": list(j.allocated_gpu_ids),
        "reserved_gpu_ids": list(j.reserved_gpu_ids),
        "history": list(j.history),
    }


def state_view():
    return {
        "nodes": [
            {
                "id": n.id, "name": n.name,
                "gpus": [gpu_view(g) for g in n.gpus],
            }
            for n in cluster.nodes.values()
        ],
        "teams": [
            {
                "id": t.id, "name": t.name, "gpu_quota": t.gpu_quota,
                "used": cluster.team_usage(t.id),
                "job_count": len(cluster.team_jobs(t.id)),
            }
            for t in cluster.teams.values()
        ],
        "jobs": [job_view(j) for j in sorted(
            cluster.jobs.values(), key=lambda x: x.created_at)],
        "auto_preemption": cluster.auto_preemption,
        "summary": {
            "gpu_total": len(cluster.gpus),
            "gpu_free": sum(1 for g in cluster.gpus.values()
                            if g.state == GPUState.FREE),
            "gpu_allocated": sum(1 for g in cluster.gpus.values()
                                 if g.state == GPUState.ALLOCATED),
            "gpu_reserved": sum(1 for g in cluster.gpus.values()
                                if g.state == GPUState.RESERVED),
            "jobs_running": sum(1 for j in cluster.jobs.values()
                                if j.state == JobState.RUNNING),
            "jobs_pending": sum(1 for j in cluster.jobs.values()
                                if j.state in (JobState.QUEUED,
                                               JobState.PREEMPTED)),
        },
    }


# ---------------- 请求模型 ----------------
class JobIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    team_id: str
    device_count: int = Field(gt=0)
    min_memory_gb: int = Field(gt=0)
    priority: int = 0
    topology: Topology = Topology.ANY


class QuotaIn(BaseModel):
    gpu_quota: int = Field(ge=0)


class MigrateIn(BaseModel):
    target_node_id: Optional[str] = None



# ---------------- 集群与状态 ----------------
@app.get("/api/state")
def get_state():
    return state_view()


@app.get("/api/queue/diagnostics")
def get_diagnostics():
    return diagnose_queue(cluster)


@app.post("/api/scheduler/run")
def run_scheduler():
    result = scheduling_pass(cluster)
    return {"result": result, "state": state_view()}


class AutoPreemptIn(BaseModel):
    enabled: bool


@app.post("/api/scheduler/auto-preemption")
def set_auto_preemption(body: AutoPreemptIn):
    cluster.auto_preemption = body.enabled
    return {"auto_preemption": cluster.auto_preemption}


# ---------------- 作业 ----------------
@app.post("/api/jobs", status_code=201)
def create_job(body: JobIn):
    if body.team_id not in cluster.teams:
        raise HTTPException(404, f"团队不存在: {body.team_id}")
    job = cluster.submit_job(
        body.name, body.team_id, body.device_count,
        body.min_memory_gb, body.priority, body.topology)
    scheduling_pass(cluster)
    return job_view(job)


@app.post("/api/jobs/{job_id}/preempt")
def preempt(job_id: str):
    job = cluster.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "作业不存在")
    if job.state != JobState.RUNNING:
        raise HTTPException(409, f"作业当前状态 {job.state.value}，无法抢占")
    preempt_job(cluster, job)
    # 立即执行调度：能整组接回则恢复，否则按规则释放残留预留
    scheduling_pass(cluster)
    return job_view(job)


@app.post("/api/jobs/{job_id}/migrate")
def migrate(job_id: str, body: MigrateIn):
    job = cluster.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "作业不存在")
    if job.state != JobState.RUNNING:
        raise HTTPException(409, f"作业当前状态 {job.state.value}，无法迁移")
    try:
        result = migrate_job(cluster, job, body.target_node_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    scheduling_pass(cluster)  # 若迁移后留在队列，尝试重新接回
    return {"migration": result, "job": job_view(job)}


@app.post("/api/jobs/{job_id}/complete")
def complete(job_id: str):
    job = cluster.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "作业不存在")
    if job.state != JobState.RUNNING:
        raise HTTPException(409, "只有运行中的作业可以完成")
    release_job_all(cluster, job)
    job.state = JobState.COMPLETED
    job.log("作业完成，资源已释放")
    scheduling_pass(cluster)
    return job_view(job)


@app.delete("/api/jobs/{job_id}")
def cancel(job_id: str):
    job = cluster.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "作业不存在")
    release_job_all(cluster, job)
    job.state = JobState.FAILED
    job.log("作业已取消")
    scheduling_pass(cluster)
    return job_view(job)


# ---------------- 团队配额 ----------------
@app.patch("/api/teams/{team_id}/quota")
def update_quota(team_id: str, body: QuotaIn):
    team = cluster.teams.get(team_id)
    if not team:
        raise HTTPException(404, "团队不存在")
    old = team.gpu_quota
    team.gpu_quota = body.gpu_quota
    # 配额收缩可能使持有预留的被抢占作业无法接回 → 触发调度裁决释放
    scheduling_pass(cluster)
    return {"team_id": team.id, "old_quota": old,
            "new_quota": team.gpu_quota, "used": cluster.team_usage(team.id)}


# ---------------- 前端静态页 ----------------
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def index():
    return FileResponse(static_dir / "index.html")
