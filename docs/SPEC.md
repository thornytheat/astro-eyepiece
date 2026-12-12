# 接口与契约规格说明 — astro_eyepiece

## 1. 核心数据契约

### 1.1 候选目镜记录 (`EyepieceCandidate`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `eyepiece_sku` | `str` | 候选目镜规范型号标识（如 `TELEVUE-DELOS-12`） |
| `station_id` | `str` | 上报观测站编号（如 `Lijiang-240`） |
| `session_id` | `str` | 观测夜精排会话标识 |
| `obs_epoch_s` | `int` | 观测采样的 Unix 秒级时间戳 |
| `focal_mm` | `float` | 目镜焦距（毫米），合法值 `> 0` |
| `afov_deg` | `float` | 表观视场角（度），合法值 `> 0` |
| `exit_pupil_mm` | `float` | 出瞳直径（毫米），合法值 `> 0` |
| `limiting_mag` | `float` | 实测极限星等，`<= -90.0` 视为遮云失效哨兵 |
| `seeing_arcsec` | `float` | 大气视宁度（角秒），合法值 `> 0` |
| `guide_rms` | `float` | 赤道仪导星均方根误差（角秒），合法值 `>= 0` |
| `sky_sqm` | `float` | 天光背景亮度（mag/arcsec^2） |
| `is_padding` | `bool` | 是否为分片补齐空槽 |
| `cloud_obscured` | `bool` | 是否因云层遮挡标记失效 |
| `is_late_review` | `bool` | 是否为迟到补报复评样本 |

### 1.2 排序规则版本 (`OpticRuleVersion`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `version_id` | `str` | 规则版本唯一标识（如 `v1.0-f5`） |
| `focal_weight` | `float` | 焦比特征权重 |
| `afov_weight` | `float` | 视场角特征权重 |
| `pupil_weight` | `float` | 出瞳直径特征权重 |
| `mag_weight` | `float` | 极限星等特征权重 |
| `rms_penalty` | `float` | 导星均方根误差惩罚权重 |
| `clip_norm` | `float` | 等效批次梯度 L2 范数裁剪阈值 |
| `base_lr` | `float` | 基础学习率 |
| `seeing_decay` | `float` | 视宁度指数衰减系数 |
| `drift_tolerance` | `float` | 跨批精排得分允许相对偏移上限 |
| `sky_sqm_floor` | `float` | 正常观测天光背景最低阈值 |
| `status` | `str` | `active` / `staged` / `rolled_back` |

## 2. 命令行接口规范 (`astro_eyepiece.cli`)

| 子命令 | 参数 | 输出 |
| --- | --- | --- |
| `demo` | `--db <path>` (默认 `:memory:`) | JSON，包含 `session_id`、`active_version`、`top_eyepiece`、`batch_drift`、`quarantine_count`、`board_checksum`、`reconciled` |
| `bench` | `--items <N>` `--batch-size <B>` | JSON，包含 `item_count`、`batch_size`、`elapsed_ms`、`throughput_items_per_sec`、`p95_batch_ms`、`peak_memory_kb`、`board_checksum` |
| `fault-replay` | `--db <path>` (默认 `:memory:`) | JSON，包含五种模式摘要、`all_modes_match`、`max_cross_mode_delta`、`version_swap_isolated`、`quarantine_count` |
| `serve` | `--host <addr>` `--port <port>` `--db <path>` | 启动多线程标准库 HTTP 服务 |

## 3. HTTP API 规范 (`astro_eyepiece.http_api`)

| 方法与路径 | 请求体 / 查询参数 | 响应字段 |
| --- | --- | --- |
| `GET /healthz` | 无 | `{"status": "ok", "active_version": "...", "db_mode": "..."}` |
| `GET /routes` | 无 | `{"routes": [{"method": "...", "path": "...", "summary": "..."}]}` |
| `POST /api/eyepieces/rank-batches` | `{"batch_id", "session_id", "version_id"?, "window_start_s", "window_end_s", "candidates": [...]}` | 200 返回精排结果、隔离状态与检查点修订号；版本冲突或校验失败返回 400/409 |
| `GET /api/eyepieces/checkpoints` | `?session_id=<id>` | 返回指定会话的当前权重检查点与版本信息；不存在返回 404 |
| `POST /api/eyepieces/versions/rollback` | `{"session_id", "target_version_id"}` | 执行规则回滚并隔离旧版本提交，返回 `RollbackOutcome` |
| `GET /api/eyepieces/reconcile` | `?session_id=<id>` | 返回账本提交统计、隔离数、撤回数与精排对账摘要 |

## 4. 关键不变量验收标准

1. 五种批处理形态（逐条、微批、合批、乱序、多站空槽分片）产生的 `board_checksum` 与逐项 `rank_score` 最大差值严格为 `0.0`。
2. 相同 `(batch_id, session_id)` 与相同 `payload_digest` 重复提交保持幂等不重复累加；同键不同载荷抛出冲突异常。
3. 检查点更新携带过期 `revision` 时触发 `OptimisticLockError`，绝不静默覆盖较新权重。
4. 规则回滚或版本切换后，携带旧 `version_id` 的微批提交被拒绝，确保活跃检查点与排序榜单零污染。
5. 吞吐基准在 `1000` 条候选目镜规模下保持线性时间与有界内存占用。
