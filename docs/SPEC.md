# 数据字典与接口规格说明书

## 1. 核心数据模型

### 1.1 候选试印样本 (`BrayerImpressionSample`)
| 字段 | 类型 | 物理含义 | 有效物理区间 / 约束 |
| --- | --- | --- | --- |
| `edition_run` | `str` | 套印版次编号，如 `ED-2026-04` | 非空字符串 |
| `studio_id` | `str` | 版画工坊标识，如 `ATELIER-SUZHOU` | 非空字符串 |
| `plate_id` | `str` | 梨木雕版编号，如 `PEAR-017` | 非空字符串 |
| `brayer_sku` | `str` | 油墨滚筒型号，如 `BRY-S45-OIL` | 非空字符串 |
| `sample_seq` | `int` | 版台采样序号 | `>= 0` |
| `event_ts` | `int` | 采样 Unix 秒级时间戳 | 半开窗口 `[start_ts, end_ts)` 判定 |
| `ink_tack` | `float` | 油墨黏度指标 | `[0.5, 45.0]`，`-999.0` 为失灵哨兵 |
| `pearwood_rh` | `float` | 梨木含水率百分比 | `[4.0, 28.0]`，`-999.0` 为失灵哨兵 |
| `shore_a` | `float` | 滚筒邵氏 A 硬度 | `[15.0, 90.0]` |
| `paper_gsm` | `float` | 宣纸/版画纸克重 (g/m²) | `[25.0, 420.0]` |
| `grain_depth_um` | `float` | 梨木刻线深度 (μm) | `[40.0, 1800.0]` |
| `transfer_score` | `float` | 试印转印匹配标签分 | `[0.0, 1.0]` |
| `is_padded` | `bool` | 是否为固定槽位补齐空槽 | `True` 时强制 `valid_mask = 0` |
| `valid_mask` | `int` | 有效性掩码 | `1` 有效，`0` 忽略且零贡献 |

### 1.2 排序规则版本 (`RuleVersionRecord`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `rule_version` | `str` | 规则版本标识，如 `v1.0.0`、`v2.0.0` |
| `status` | `str` | `active` / `superseded` / `rolled_back` |
| `base_lr` | `float` | 基准学习率 |
| `grad_clip_norm` | `float` | 全局 L2 梯度裁剪阈值 |
| `humidity_decay` | `float` | 高湿衰减系数 |
| `created_at` | `int` | 注册时间戳 |

### 1.3 检查点账本 (`RankerCheckpoint`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `rule_version` | `str` | 关联规则版本 |
| `revision` | `int` | 乐观锁单调递增修订号 |
| `weights` | `tuple[float, ...]` | 五维排序特征权重 |
| `bias` | `float` | 偏置项 |
| `total_valid_samples` | `int` | 累计参与更新的有效样本数 |
| `mean_transfer_score` | `float` | 累计有效样本转印得分基线 |
| `digest_sha256` | `str` | 权重与修订状态摘要 |

## 2. 数值边界与门控规则

1. **哨兵与越界检测**：当任一核心特征为 `NaN`、`Inf`、`-999.0` 或超出上表物理区间时，样本在 `pigment_scale` 被标记为掩码失效（`valid_mask=0`），特征向量清零且不进入校准统计与梯度累加。
2. **套印窗口边界**：窗口按严格半开区间 `[window_start_ts, window_end_ts)` 归属；`event_ts == window_end_ts` 归属下一套印窗口；`event_ts < window_start_ts` 标记为迟到样本并进入撤回/复评路径。
3. **透墨洇染异常与漂移门控**：
   - 分片内有效样本转印分相对历史基线绝对偏移超过 `max_mean_drift`（默认 `0.28`），或分片残差中位绝对偏差异常比超过 `bleed_z_threshold`（默认 `3.5`）时，触发异常透墨隔离；
   - 被隔离分片写入 `quarantined_shards` 表，降权系数置为 `0.0`，禁止污染活跃权重检查点。
4. **幂等与并发约束**：
   - 相同 `(batch_id, rule_version)` 二次提交返回幂等重放标记，不重复修改检查点；
   - 检查点提交携带 `expected_revision`，与数据库当前修订号不一致时拒绝提交。

## 3. CLI 与 HTTP 契约

### 3.1 CLI 命令
- `python3 -m woodblock_ink.cli demo`：运行工坊完整示例流水线，输出 JSON（含活跃版本、漂移指标、隔离数量、对账摘要）。
- `python3 -m woodblock_ink.cli bench --items 1000 --batch-size 32`：输出处理吞吐（items/s）、P95 单批耗时（ms）、`tracemalloc` 峰值内存（KB）与线性扩展判定。
- `python3 -m woodblock_ink.cli fault-replay`：运行五态等价对拍与规则版本切换脏批拦截演练，输出 JSON 核验报告。
- `python3 -m woodblock_ink.cli serve --host 0.0.0.0 --port 18619`：启动 HTTP 服务。

### 3.2 HTTP 响应约定
- 所有接口返回 `application/json; charset=utf-8`；
- 成功返回 `200`，请求参数非法返回 `400`，路由不存在返回 `404`，版本冲突或乐观锁冲突返回 `409`。

## 4. 二期演进规格预留
- 批量导入/导出接口预留 `format=jsonl` 参数扩展位，支持离线试印样本档案回灌；
- `CalibrationProfile` 预留工坊季节温湿度先验表字段，二期可按梅雨季/冬季自动切换校准基线。
