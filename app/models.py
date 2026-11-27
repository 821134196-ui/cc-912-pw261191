"""模拟 GPU 训练调度系统的领域模型。"""
from __future__ import annotations

import itertools
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


def _new_id() -> str:
    return uuid.uuid4().hex[:8]


class GPUState(str, Enum):
    FREE = "free"              # 空闲可分配
    ALLOCATED = "allocated"    # 已分配给运行中的作业
    RESERVED = "reserved"      # 预留给排队/被抢占的作业（残留预留）


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    PREEMPTED = "preempted"    # 被抢占，等待成组接回
    COMPLETED = "completed"
    FAILED = "failed"


class Topology(str, Enum):
    ANY = "any"                # 允许跨节点（同机优先）
    SINGLE_NODE = "single_node"  # 强制全部 GPU 在同一台机器


class Connectivity(str, Enum):
    LOCAL = "local"      # 同机：NVLink/PCIe 高速互联
    NETWORK = "network"  # 跨机：仅网络连接


@dataclass
class GPU:
    id: str
    node_id: str
    memory_gb: int
    state: GPUState = GPUState.FREE
    job_id: Optional[str] = None  # 占用或预留它的作业

    def is_held(self) -> bool:
        return self.state in (GPUState.ALLOCATED, GPUState.RESERVED)


@dataclass
class Node:
    id: str
    name: str
    gpus: list[GPU] = field(default_factory=list)

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)


@dataclass
class Team:
    id: str
    name: str
    gpu_quota: int  # 该团队最多同时持有的 GPU 数（含 allocated + reserved）

    def __post_init__(self) -> None:
        if self.gpu_quota < 0:
            raise ValueError("配额不能为负数")


@dataclass
class Job:
    id: str
    name: str
    team_id: str
    device_count: int
    min_memory_gb: int
    priority: int                       # 数值越大优先级越高
    topology: Topology = Topology.ANY
    state: JobState = JobState.QUEUED
    allocated_gpu_ids: list[str] = field(default_factory=list)
    reserved_gpu_ids: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    preempted_at: Optional[float] = None
    history: list[str] = field(default_factory=list)  # 事件流水

    def log(self, event: str) -> None:
        self.history.append(f"[{time.strftime('%H:%M:%S')}] {event}")

    @property
    def held_gpu_ids(self) -> list[str]:
        return list(self.allocated_gpu_ids) + list(self.reserved_gpu_ids)


@dataclass
class Cluster:
    nodes: dict[str, Node] = field(default_factory=dict)
    teams: dict[str, Team] = field(default_factory=dict)
    jobs: dict[str, Job] = field(default_factory=dict)
    gpus: dict[str, GPU] = field(default_factory=dict)
    auto_preemption: bool = True
    _counter: itertools.count = field(default_factory=lambda: itertools.count(1))

    # ---------- 基础查询 ----------
    def gpu(self, gpu_id: str) -> GPU:
        return self.gpus[gpu_id]

    def node_of(self, gpu_id: str) -> Node:
        return self.nodes[self.gpus[gpu_id].node_id]

    def team_usage(self, team_id: str) -> int:
        """团队当前持有的 GPU 数（运行分配 + 预留都计入配额）。"""
        return sum(
            1 for g in self.gpus.values()
            if g.is_held() and self.jobs.get(g.job_id) is not None
            and self.jobs[g.job_id].team_id == team_id
        )

    def team_jobs(self, team_id: str) -> list[Job]:
        return [j for j in self.jobs.values() if j.team_id == team_id]

    def available_gpus(self) -> list[GPU]:
        return [g for g in self.gpus.values() if g.state == GPUState.FREE]

    def connectivity_between(self, a: str, b: str) -> Connectivity:
        return Connectivity.LOCAL if self.gpus[a].node_id == self.gpus[b].node_id \
            else Connectivity.NETWORK

    # ---------- 构造辅助 ----------
    def add_node(self, name: str, gpu_memories: list[int]) -> Node:
        node = Node(id=f"node-{next(self._counter)}", name=name)
        for mem in gpu_memories:
            gpu = GPU(id=f"gpu-{next(self._counter)}", node_id=node.id, memory_gb=mem)
            node.gpus.append(gpu)
            self.gpus[gpu.id] = gpu
        self.nodes[node.id] = node
        return node

    def add_team(self, name: str, quota: int) -> Team:
        team = Team(id=f"team-{next(self._counter)}", name=name, gpu_quota=quota)
        self.teams[team.id] = team
        return team

    def submit_job(self, name: str, team_id: str, device_count: int,
                   min_memory_gb: int, priority: int,
                   topology: Topology = Topology.ANY) -> Job:
        if team_id not in self.teams:
            raise KeyError(f"团队不存在: {team_id}")
        if device_count <= 0:
            raise ValueError("设备数必须大于 0")
        job = Job(
            id=f"job-{next(self._counter)}",
            name=name, team_id=team_id, device_count=device_count,
            min_memory_gb=min_memory_gb, priority=priority, topology=topology,
        )
        job.log(f"作业提交，需要 {device_count} 块显存≥{min_memory_gb}GB 的 GPU")
        self.jobs[job.id] = job
        return job
