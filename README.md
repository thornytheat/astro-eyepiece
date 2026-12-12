> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# astro_eyepiece — 深空摄影赤道仪导星目镜焦比选配微批分片聚合与数值对齐

面向深空摄影赤道仪多观测站导星目镜候选集的微批分片精排与数值对齐服务，基于 Python 3.11 纯标准库实现，无任何第三方运行时依赖。系统聚焦赤道仪导星目镜在焦距、表观视场角、出瞳直径、极限星等与导星均方根误差等光学指标下的跨分片稳定排序，确保逐条流式、微批切分、合批计算、乱序输入以及带空位填充的多观测站分片五种执行路径输出完全一致的精排结果。

## 本地快速启动与验证

无需安装外部包，使用本地 Python 3.11 环境即可直接运行全部单元测试、命令行演练、性能基准与五态等价对拍：

```bash
# 运行全量标准库单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 兼容 pytest 执行方式
pytest -q

# 运行完整端到端深空导星选配演练（输出结构化 JSON 诊断）
PYTHONPATH=src python3 -m astro_eyepiece.cli demo

# 运行 O(N) 吞吐、P95 延迟与内存峰值基准
PYTHONPATH=src python3 -m astro_eyepiece.cli bench --items 1000 --batch-size 32

# 运行五态等价对拍与规则版本切换隔离演练
PYTHONPATH=src python3 -m astro_eyepiece.cli fault-replay

# 启动本地 HTTP 精排服务（默认监听 18616 端口）
PYTHONPATH=src python3 -m astro_eyepiece.cli serve --host 127.0.0.1 --port 18616
```

## 系统架构与子包职责

源码位于 `src/astro_eyepiece/`，按严格有向无环依赖划分为七个独立业务子包：

| 子包 | 职责说明 |
| --- | --- |
| `ephem_store` | SQLite WAL 焦比排序规则版本账本、精排检查点持久化、幂等批次提交与乐观锁版本回滚 |
| `frame_catalog` | 赤道仪导星候选目镜多批分片接入、观测夜半开时间窗裁剪与定长空位填充掩码构造 |
| `focal_scaler` | 焦比、视场角、出瞳直径与极限星等跨批标准化缩放、遮云缺失哨兵隔离、零方差防爆保护 |
| `guide_merger` | 多观测站候选精排得分确定性分片归约、规范编号排序与精确十进制累加校验 |
| `mount_ranker` | 导星选配权重微批梯度累积、等效批次范数裁剪与视宁度衰减步长调度 |
| `seeing_guard` | 跨批精排得分偏移裁决、异常光污染分片降权隔离、迟到星点复评撤回与版本污染防护 |
| `optic_replay` | 选配精排批前后对账报告、五态等价对拍器与线性复杂度吞吐内存基准 |

详细接口协议与架构约束见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 服务接口

启动 `serve` 子命令后提供以下 JSON 接口：

- `GET /healthz`：服务健康检查与当前激活规则版本状态
- `GET /routes`：已注册业务路由与方法清单
- `POST /api/eyepieces/rank-batches`：提交赤道仪导星候选目镜批次，完成缩放、分片归约、光污染门控与权重检查点更新
- `GET /api/eyepieces/checkpoints`：查询指定观测会话的精排权重检查点、修订号与得分摘要
- `POST /api/eyepieces/versions/rollback`：执行焦比排序规则版本回滚并隔离旧版本未决或脏批次
- `GET /api/eyepieces/reconcile`：生成会话级提交账本、隔离分片与精排结果一致性的对账报告

## 数值一致性与状态隔离保证

1. **五态等价归约**：通过规范 `(eyepiece_sku, station_id, obs_epoch_s)` 键序与精确十进制累加，消除浮点结合律差异，确保逐条、微批、合批、乱序与带空槽多站分片输出完全一致的 `rank_score` 与 `board_checksum`。
2. **掩码零贡献**：空位填充槽、遮云失效哨兵与非有限观测值在特征统计、得分归约及微批梯度累积阶段贡献恒为零。
3. **版本与并发隔离**：规则版本切换或回滚在 SQLite WAL 账本内原子提交，检查点写入受乐观锁修订号保护，陈旧版本微批无法混入当前活跃排序状态。

## 可选容器化部署

如需在隔离容器中运行 HTTP 精排服务，可使用内置编排配置一键启动与清理：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18616/healthz
docker compose down --remove-orphans
```
