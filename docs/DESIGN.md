# 架构设计文档 — astro_eyepiece

## 1. 业务背景与目标

在多观测站协同开展深空摄影赤道仪导星目镜选配时，各站会按观测夜时段持续上报候选目镜的光学参数与实测导星指标（焦距 `focal_mm`、表观视场角 `afov_deg`、出瞳直径 `exit_pupil_mm`、极限星等 `limiting_mag`、视宁度 `seeing_arcsec`、导星均方根误差 `guide_rms` 与天光背景 `sky_sqm`）。

由于不同观测站上报节奏、微批大小、网络乱序、定长分片补齐（空槽填充）以及突发云层遮挡的影响，传统的直接浮点聚合会导致跨分片精排得分漂移、空槽稀释有效梯度以及旧版排序规则污染活跃检查点。本系统以纯 Python 3.11 标准库构建确定性数值对齐管线与 SQLite WAL 状态账本，保障全链路数值可复现与状态可审计。

## 2. 模块依赖拓扑（严格有向无环）

```text
ephem_store      frame_catalog
   │    │            │
   │    ├────────────┼──► focal_scaler
   │    │            │         │
   │    │            └────┬────┘
   │    │                 ▼
   │    │           guide_merger
   │    │            │    │
   │    ├────────────┼────┘
   │    ▼            │
   │ mount_ranker ◄──┘
   │    │
   ▼    ▼
seeing_guard
   │
   ▼
optic_replay (统一对拍、对账与基准入口)
```

- **门面隔离约定**：跨子包调用仅允许引用目标子包的 `__init__.py`、`contracts.py` 或 `service.py`，禁止跨包直接导入内部计算核模块（`ephem_wal.py`、`cand_packer.py`、`optic_norm.py`、`score_fold.py`、`rank_accum.py`、`sky_arbiter.py`）。
- **无共享杂物模块**：所有数据结构归属各自领域的 `contracts.py`，无全局 `utils.py` / `common.py` / `helpers.py`。

## 3. 核心数值对齐设计

### 3.1 半开观测夜时间窗与掩码构造 (`frame_catalog`)
- 观测夜时间窗严格采用半开区间 `[window_start_s, window_end_s)`，避免跨夜边界样本重复计入。
- 分片定长补齐时插入带极端数值的占位目镜槽（`is_padding=True`），同时产出布尔有效掩码 `validity_mask`，供下游全链路强制屏蔽。

### 3.2 跨批光学标准化与零方差保护 (`focal_scaler`)
- 统计特征均值与方差时先剔除 `is_padding=True`、`cloud_obscured=True` 以及无效哨兵（`focal_mm <= 0`、`limiting_mag <= -90`、`guide_rms < 0` 或非有限值）。
- 均值与平移二阶中心矩采用高精度十进制按规范键序累积，并支持多分片统计量的精确合并；标准差低于阈值时零方差轴直接归零，避免除零溢出；超出软阈值的标准化特征采用对数阻尼限幅至安全区间。

### 3.3 确定性精排得分归约 (`guide_merger`)
- 每个有效观测的精排得分在固定精度十进制上下文下计算，按 `(eyepiece_sku, station_id, obs_epoch_s)` 规范键序折叠，并保留精确分子与有效观测计数用于跨站分片二次合并。
- 由于精确十进制加法与规范排序消除浮点结合律误差，逐条、微批、合批、乱序及多站带空位分片五种模式输出的 `rank_score`、`exact_score_str` 与 `board_checksum` 完全一致。

### 3.4 微批梯度累积与视宁度衰减调度 (`mount_ranker`)
- 微批梯度以精确十进制向量累加，归一化分母严格取有效观测数 `valid_obs_count` 而非原始槽位数，避免填充槽稀释权重更新。
- 范数裁剪在等效批次累积完成时统一执行一次，保证多微批累加与单次合批更新等价；学习率随观测视宁度均值与步数按确定性指数衰减调度。

### 3.5 光污染隔离、迟到撤回与版本回滚 (`seeing_guard` & `ephem_store`)
- `ephem_store` 使用 SQLite WAL 持久化焦比排序规则版本、精排检查点（带乐观锁 `revision`）、幂等批次提交记录及异常隔离日志。
- `seeing_guard` 检测低 `sky_sqm` 光污染或极端视宁度分片并执行降权或全量隔离；检测跨批得分偏移超限时触发拦截；迟到星点复评在关闭窗口或旧版本下会被清晰撤回且不留脏状态；版本切换或回滚时自动使陈旧版本的累加批次失效。

## 4. 后续演进扩展点

- **多波段滤镜联合选配**：在 `OpticRuleVersion` 中扩展窄带滤镜（H-alpha / OIII / SII）透射率权重字段，复用现有精确十进制归约管线。
- **观测站自动校准快照**：在 `ephem_store` 检查点表扩展站级温漂标定摘要，支持按站灰度切换焦比规则版本。
- **异步流式观测回放**：基于现有 `optic_replay` 对拍接口扩展分时段回放导出，用于夜间实测复盘。
