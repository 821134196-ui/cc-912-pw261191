"""构造演示用的初始集群：异构显存节点、团队配额与一组互相争抢的作业。"""
from __future__ import annotations

from .models import Cluster, JobState, Topology
from .scheduler import scheduling_pass


def build_seed_cluster() -> Cluster:
    c = Cluster()

    # 三台机器：8 卡 A100(80GB)、4 卡 V100(32GB)、4 卡 L40(48GB)
    c.add_node("node-a100-01", [80] * 8)
    c.add_node("node-v100-02", [32] * 4)
    c.add_node("node-l40-03", [48] * 4)

    t_alpha = c.add_team("Alpha 团队", quota=10)
    t_beta = c.add_team("Beta 团队", quota=6)
    t_gamma = c.add_team("Gamma 团队", quota=6)

    # 先铺两个正在运行的作业，制造资源竞争
    j1 = c.submit_job("alpha-pretrain-8b", t_alpha.id, device_count=6,
                      min_memory_gb=40, priority=10, topology=Topology.SINGLE_NODE)
    j2 = c.submit_job("beta-sft-lora", t_beta.id, device_count=2,
                      min_memory_gb=24, priority=5)
    # 首轮调度：6 块 A100 给 alpha-pretrain，2 块 V100 给 beta-sft
    scheduling_pass(c)
    assert j1.state == JobState.RUNNING and j2.state == JobState.RUNNING

    # 再铺两个运行作业，把 A100 剩余 2 块与 L40 4 块占掉，使队列全面受阻
    j3 = c.submit_job("alpha-cc-2gpu", t_alpha.id, device_count=2,
                      min_memory_gb=64, priority=4)                   # 占 A100 剩 2 块
    j4 = c.submit_job("gamma-bert-4gpu", t_gamma.id, device_count=4,
                      min_memory_gb=40, priority=4,
                      topology=Topology.SINGLE_NODE)                  # 占满 L40
    j5 = c.submit_job("gamma-v100-1gpu", t_gamma.id, device_count=1,
                      min_memory_gb=16, priority=2)                   # 占 1 块 V100
    scheduling_pass(c)
    assert j3.state == JobState.RUNNING and j4.state == JobState.RUNNING
    assert j5.state == JobState.RUNNING

    # ---- 队列：每个作业的受阻原因都不同，便于排程页逐组解释 ----
    c.submit_job("beta-dpo-highpri", t_beta.id, device_count=4,
                 min_memory_gb=40, priority=20)                       # 高优先级，手动抢占演示
    c.submit_job("gamma-vision-4gpu", t_gamma.id, device_count=4,
                 min_memory_gb=40, priority=8, topology=Topology.SINGLE_NODE)  # 拓扑+配额
    c.submit_job("beta-data-eval", t_beta.id, device_count=4,
                 min_memory_gb=24, priority=6)                        # 团队配额打满
    c.submit_job("alpha-bigmem-2gpu", t_alpha.id, device_count=2,
                 min_memory_gb=64, priority=3)                        # 80GB 卡全被占
    c.submit_job("gamma-small-1gpu", t_gamma.id, device_count=1,
                 min_memory_gb=16, priority=1)                        # V100 剩 1 块，可落地

    # 种子构建期关闭自动抢占，保持“运行作业 + 受阻队列”的清晰初始画面；
    # 抢占行为由排程页按钮（手动/自动开关）驱动演示
    c.auto_preemption = False
    scheduling_pass(c)
    return c
