> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Woodblock Ink — 梨木雕版油墨滚筒择配精排微批数值对齐引擎

`woodblock_ink` 面向传统版画工坊的梨木雕版与油墨滚筒择配精排场景，解决多台印版并发打样时微批拆分、空槽填充、测色异常值、分片乱序折叠与规则版本回滚引起的排序分数及梯度漂移问题。全工程仅使用 Python 3.11 标准库实现，可直接本地运行单元测试、命令行核验与 HTTP 服务。

## 本地快速运行与测试

在项目根目录执行以下纯 Python 命令即可运行全量单元测试与核心命令行诊断工具：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

运行完整工坊演练、线性性能基准与五态一致性复现：

```bash
PYTHONPATH=src python3 -m woodblock_ink.cli demo
PYTHONPATH=src python3 -m woodblock_ink.cli bench --items 1000 --batch-size 32
PYTHONPATH=src python3 -m woodblock_ink.cli fault-replay
```

启动本地 HTTP 服务（默认端口 `18619`）：

```bash
PYTHONPATH=src python3 -m woodblock_ink.cli serve --host 127.0.0.1 --port 18619
```

## 领域架构与模块职责

系统按单向依赖有向无环图划分为七个物理独立子包：

- `block_batcher`：版画工坊雕版与油墨滚筒候选流微批切片、空槽填充掩码构造、严格半开套印时段切分与确定性分片路由。
- `pigment_scale`：油墨黏度（`ink_tack`）、梨木含水率（`pearwood_rh`）、滚筒邵氏硬度（`shore_a`）、宣纸克重（`paper_gsm`）及木纹深度特征的锚点偏移缩放、零方差保护、测色失灵哨兵隔离与填充零贡献约束。
- `brayer_fold`：多印版台候选精排得分与梯度的确定性分片折叠，基于规范配对键排序与定点整数精确归约，保障逐条、微批、合批、乱序、含空槽多分片五种执行形态输出一致。
- `press_updater`：滚筒择配精排权重的微批梯度累积、全局 L2 范数步长裁剪、工坊环境湿度衰减调度及规则版本严格校验。
- `grain_filter`：跨批次转印匹配分漂移检测、异常透墨洇染分片隔离降权、迟到印样复评撤回补偿及版本回滚保护。
- `atelier_store`：基于 SQLite WAL 模式的规则版本登记表、检查点账本、幂等批次提交记录、隔离分片与迟到撤回持久化存储，支持乐观锁并发更新。
- `print_verify`：端到端精排编排、批次前后守恒对账摘要、五态一致性对拍器与 O(N) 线性吞吐/内存基准。

## HTTP 接口说明

服务基于标准库 `ThreadingHTTPServer` 提供轻量化 JSON 接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务健康状态与活跃规则版本检查 |
| `GET` | `/routes` | 查询已注册的全部业务路由清单 |
| `POST` | `/api/brayers/rank-batches` | 提交雕版油墨滚筒候选批次并执行精排与微批更新 |
| `GET` | `/api/brayers/checkpoints` | 查询当前活跃规则版本及历史检查点权重与修订号 |
| `POST` | `/api/brayers/versions/rollback` | 回滚活跃排序规则版本并清理未提交微批缓冲 |
| `POST` | `/api/brayers/reconcile` | 执行批次前后守恒对账与五态等价性核验 |

详细架构设计与字段约定请参阅 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## 可选容器化启动

如需在隔离容器环境中拉起常驻 HTTP 服务，可使用仓库自带编排文件（无需联网安装第三方依赖）：

```bash
docker compose up -d --build
docker compose down --remove-orphans
```
