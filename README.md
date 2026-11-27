# 模拟 GPU 训练调度系统

一个把 **模拟 GPU 显存、同机连接（local/network）与团队配额** 纳入训练任务分配的
调度器 + 排程页。多设备任务按 **成组（gang，全有或全无）** 方式拿资源；抢占产生
残留预留，若无法整组接回则自动释放；排程页可调整配额、迁移作业，并逐组解释队列中
每组设备为何可用或不可用。

## 领域模型与核心规则

| 概念 | 说明 |
| --- | --- |
| GPU / 节点 | 每块 GPU 有显存（GB）和所属节点；同机 GPU 之间是 `local`（NVLink/PCIe）高速连接，跨机仅 `network` |
| 团队配额 | 每个团队有 GPU 配额，**运行分配与残留预留都计入**；成组后总持有量不得超过配额 |
| 作业需求 | 设备数、显存下限、优先级、拓扑（`any` 同机优先可跨机 / `single_node` 强制同机） |
| 成组分配 | 多设备任务必须一次拿到满足显存、拓扑、配额的整组 GPU，否则一台都不分配 |
| 抢占 | 高优先级作业可抢占低优先级运行作业，受害者 GPU 转为**残留预留**（RESERVED） |
| 接回 / 释放 | 被抢占作业优先整组接回；若无足够位置（含拓扑/配额变化）接回，则**释放全部残留预留**并回普通队列 |

### 规划式抢占（避免“抢了却放不下”）

抢占前先做**干跑**：逐步把候选受害者的 GPU 标记为“抢占后可得”，只有确认能为抢占者
凑成完整的一组，才真正抢占这组受害者；否则一块都不抢。这样不会产生无意义的残留预留。

## 目录结构

```
app/
  models.py      # GPU / Node / Team / Job / Cluster 领域模型
  scheduler.py   # 成组可行性、调度循环、规划式抢占、迁移、队列诊断
  seed.py        # 演示用初始集群（异构显存 + 受阻队列）
  main.py        # FastAPI 应用与 REST API
  static/        # 排程页（原生 HTML/CSS/JS，无构建步骤）
tests/
  test_scheduler.py  # 调度核心规则（18 项）
  test_api.py        # API 端到端（8 项）
```

## 运行

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000/
.venv/bin/python -m pytest tests/ -q
```

## 主要 API

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| GET | `/api/state` | 集群/团队/作业全量状态 |
| GET | `/api/queue/diagnostics` | 队列逐组可用性诊断（每块 GPU 的可用/不可用原因） |
| POST | `/api/scheduler/run` | 运行一轮调度（跑到固定点） |
| POST | `/api/scheduler/auto-preemption` | 开关自动抢占 |
| POST | `/api/jobs` | 提交训练作业 |
| POST | `/api/jobs/{id}/preempt` | 手动抢占一项运行作业 |
| POST | `/api/jobs/{id}/migrate` | 迁移作业（可指定目标节点） |
| POST | `/api/jobs/{id}/complete` | 完成作业并释放资源 |
| DELETE | `/api/jobs/{id}` | 取消作业 |
| PATCH | `/api/teams/{id}/quota` | 调整团队配额 |

## 排程页能看到什么

- **集群拓扑**：每块 GPU 的显存、状态（空闲/运行占用/残留预留）、所属节点与机内 local 连接数。
- **团队配额**：实时用量条（含预留），可直接改配额；收缩到无法接回预留时会触发释放。
- **队列诊断**：每个排队/被抢占作业给出选中候选组（蓝框）、每块 GPU 不可用的具体原因
  （显存不足 / 已分配给某作业 / 被某作业残留预留），以及组内 local/network 连接对数。
- **作业操作**：抢占、迁移（指定节点或任意可行位置）、完成、取消，附事件流水。
