# Milvus 3.0 DuckDB 扩展架构设计方案（轻量 FDAV/P · 零历史债版）

> **核心原则**：面向 **Milvus 3.0 StorageV3 + DuckDB 2.0.1+ + Rust Edition 2024 + Arrow 58 + Vortex** 一次性按最新标准设计，**彻底切掉所有历史格式与旧 ABI 技术债**。
>
> **版本核验基准（2026-12-07）**：
> - DuckDB：`v2.0.1`（C Extension API v2，`duckdb-neo ~0.20001.0`）
> - Milvus：`master`（`37f36f6096`）
> - `milvus-storage`：`main`（`953f0b5f3701f59b2e15793ca4d67a5c6ce203ca`）
> - Vortex：`zilliztech/vortex`（`rev = 059feb02ddb7463370f25a1f2416ba4def37b61a`）
> - Arrow / Parquet：`58.0.0` | `object_store`：`0.13` | Rust：`1.94.1+`（Edition 2024）

---

## 1. 零历史债切割线（Explicit Cut-Line）

为了保证架构极致干净、可维护、性能不打折，以下历史包袱**全部明确不做**：

| 维度 | 坚决舍弃（历史债） | 本方案唯一标准（最新基线） |
| :--- | :--- | :--- |
| **存储版本** | Storage V1（`0xfffabc` event envelope）、Storage V2 散列 binlog | **仅支持 StorageV3**（`milvus-storage` `_metadata/manifest-<ver>.avro` OCF） |
| **文件格式** | 手写迷你 Parquet/Thrift/RLE 解码器 | **Vortex 一等公民**（`vortex` + `milvus.v2_zoned_row_group`）+ **`arrow-rs parquet 58`**（标准列组与 deltalog） |
| **Manifest 协议** | Snapshot format `< 6` 的静态 raw Avro schema（v1~v5 补丁链）、`milvus-backup` 历史 binlog JSON | **仅支持自描述 Avro OCF**（StorageV3 manifest OCF + Snapshot format `>= 6` OCF） |
| **删除日志** | Legacy v1 JSON deltalog、`MULTI_FIELD` envelope deltalog | **仅支持 StorageV3 `_delta/` 与标准 2 列 `{pk, ts}` Parquet L0 deltalog** |
| **DuckDB ABI** | DuckDB 1.x、C API v1、WASM 裁剪折中 | **仅面向 DuckDB 2.0.1+ C API v2**（原生 Filter Pushdown + Projection Pushdown + `claim_batch` + Arrow C Data Interface Importer），Native（Linux / macOS）优先 |
| **SQL 引擎分工** | 在 DuckDB 内再嵌一套完整 DataFusion 执行器 | **DuckDB 独占 SQL 规划与关系运算**；Rust Core 只负责存储直读、谓词剪枝、延迟物化、墓碑对齐与 Arrow 流输出 |

---

## 2. 源码核验的 3 条最新技术事实

1. **Milvus Vortex v2 自定义布局（必须对齐）**
   - `milvus-storage` `main` 固定依赖 `zilliztech/vortex`（`059feb02`）+ `vortex-btrblocks` + `vortex-compressor`，并在 `VortexSession` 中注册了 **`milvus.v2_zoned_row_group`（`RowGroupZoneMap`）** 布局（区别于上游 `vortex.stats`）。
   - 插件必须将 `milvus.v2_zoned_row_group` 注册进 `VortexSession`，既能无损读取 Milvus 写出的 Vortex 文件，也能直接复用它的 **RowGroup ZoneMap 统计剪枝**。
2. **StorageV3 Manifest 能力持续增强**
   - 每个 Segment 的 `_metadata/manifest-<ver>.avro`（OCF）声明了该 Segment 全部 `column_groups`（每组独立 `format: "vortex" | "parquet"`、列列表、文件路径、以及最新 `953f0b5f` 新增的 `column_uncompressed_sizes` 统计，可用于更精准的代价估算与预取决策）。
3. **在线读取与 GC 边界**
   - 线上对象存储桶内包含未提交文件、Compaction 旧 Segment 与待 GC 孤儿对象（见 Milvus `docs/agent_guides/storage/path_contract.md`）。**禁止扫桶枚举文件**，所有读取必须经 `CatalogResolver` 拿到已提交的固定版本 Manifest 集合（在线场景配合 Snapshot / Read Lease 保护）。

---

## 3. 总体架构与 Workspace 分层

采用 **3-Crate 极简清晰 Workspace**（+1 个按需编译的可选 `flight` feature），严格单向 DAG 依赖：

```mermaid
flowchart TB
    SQL["DuckDB 2.0.1+ SQL 引擎<br/>(SQL 解析 / JOIN / 聚合 / 向量距离算子 / Limit)"]

    subgraph Ext["crates/milvus-duckdb-ext (cdylib, ~薄胶水层)"]
        TF["Table Functions<br/>milvus_scan / milvus_manifest_info"]
        FP["DuckDB 2.0 Filter Pushdown Adapter<br/>(v2 callback -> FilterExpr)"]
        ABI["Arrow C Data Interface Bridge<br/>(RecordBatch -> DuckDB 2.0 Arrow Importer)"]
        RT["Tokio Runtime + Interrupt Cancel Bridge"]
        SEC["DuckDB Secret -> object_store Config"]
    end

    subgraph Core["crates/milvus-reader-core (纯 Rust, 零 DuckDB 依赖)"]
        Cat["CatalogResolver Trait<br/>(DirectManifest / SnapshotV6+ / LiveMilvusAPI)"]
        Plan["SplitPlanner<br/>(Partition & TS 剪枝 -> Segment/RowGroup Splits)"]
        TwoPhase["TwoPhaseSegmentReader<br/>(Phase 1 窄列过滤+墓碑 -> Phase 2 宽列延迟物化)"]
        Tomb["TombstoneEngine<br/>(Segment _delta + 作用域 L0, 紧凑排序数组)"]
        Expr["FilterExpr IR<br/>(翻译为 Vortex Expr & Parquet RowGroup Pruning)"]

        subgraph Readers["ColumnGroupReader Trait"]
            VR["VortexGroupReader<br/>(一等公民: ZoneMap 剪枝 + 压缩态 Take)"]
            PR["ParquetGroupReader<br/>(arrow-rs 58: Footer Pruning + RowSelection)"]
            LOB["TextLobResolver<br/>(Inline + 外部 LOB 按偏移异步读取)"]
        end

        IO["StorageIO (object_store 0.13)<br/>(S3 / OSS / GCS / Local + Range Coalescing)"]
    end

    subgraph Layout["crates/milvus-vortex-layout"]
        RGZ["milvus.v2_zoned_row_group<br/>(RowGroupZoneMap VTable & VortexSession Builder)"]
    end

    SQL --> TF
    SQL -- "Projection + Filter" --> FP
    ABI -- "Zero-Copy Arrow Stream" --> SQL
    TF --> RT
    TF --> SEC
    FP --> Expr
    RT --> Plan
    SEC --> IO
    Plan --> Cat
    Plan --> TwoPhase
    TwoPhase --> Tomb
    TwoPhase --> Expr
    TwoPhase --> VR
    TwoPhase --> PR
    TwoPhase --> LOB
    VR --> RGZ
    VR --> IO
    PR --> IO
    LOB --> IO
    TwoPhase -- "Arrow 58 RecordBatch" --> ABI
```

### 各 Crate 边界定义

| Crate | 职责 | 关键设计原则 |
| :--- | :--- | :--- |
| **`crates/milvus-vortex-layout`** | 注册 `milvus.v2_zoned_row_group` Layout 解码器与 `VortexSession` 构造器 | 与 `milvus-storage` 的 `vortex_layout_strategy_v2.rs` 保持二进制协议一致；独立成 crate 便于未来直接替换为 `milvus-storage` 官方共享 crate |
| **`crates/milvus-reader-core`** | OCF Manifest 解析、`CatalogResolver`、双格式 `ColumnGroupReader`、墓碑引擎、两阶段延迟物化、Arrow 58 流式输出 | **零 DuckDB 依赖**；可独立编译 CLI / Benchmark 工具，未来也可以直接挂接 Arrow Flight Server 变成独立无状态 On-Demand Worker |
| **`crates/milvus-duckdb-ext`** | DuckDB 2.0.1 C API v2 注册、`claim_batch` 并行调度、Filter Pushdown 回调、Secret 凭证桥接、Arrow Importer 导入、Interrupt 取消 | 仅做胶水与类型桥接，不混入任何存储格式解析代码 |

---

## 4. 核心数据面设计

### 4.1 两阶段延迟物化（Vortex 核心优势最大化）

Milvus 集合的典型物理特征是 **“标量过滤列极窄，向量/文本载荷列极宽”**。同一个 StorageV3 Segment 内，所有 ColumnGroup 在逻辑行号 `[0, num_rows)` 上严格对齐。

每个 Split 执行 **Two-Phase Scan**：

```mermaid
flowchart LR
    M["StorageV3 Manifest OCF<br/>(ColumnGroups + _delta + L0)"] --> P1

    subgraph P1["Phase 1: 窄列剪枝与存活行号计算"]
        Z["ZoneMap / Parquet Stats 粗筛<br/>(整块跳过不满足 WHERE 的 RowGroup)"]
        R["仅拉取: 过滤列 + (若有删除) PK & __timestamp"]
        E["Arrow/Vortex 谓词求值 ∧ Tombstone(delete_ts > insert_ts)"]
        S["产出存活行号列表 row_indices"]
        Z --> R --> E --> S
    end

    S -- "空集" --> Drop["跳过所有宽列组 (0 字节 I/O)"]
    S -- "稀疏命中 (如 < 10%)" --> Take["Phase 2A · Vortex 路径:<br/>Selection::IncludeByIndex(row_indices)<br/>压缩态随机读向量/大文本"]
    S -- "密集命中" --> Stream["Phase 2B · Vortex / Parquet 路径:<br/>顺序流式 Scan + RowSelection"]

    Take --> Assemble["零拷贝拼装 Arrow 58 RecordBatch<br/>(直接复用 Phase 1 已解码的投影标量列)"]
    Stream --> Assemble
    Assemble --> Out["Arrow C Data Interface -> DuckDB 2.0"]
```

- **动态切换阈值**：默认选择率 `< 10%` 走 Vortex 随机 `take`（跳过无关压缩块解压），高选择率走顺序流式 Scan；支持通过表函数选项调优。
- **Schema Evolution 零 I/O**：若查询投影的列在某个旧 Segment 的 manifest 中不存在，直接构造 Arrow `NullArray`（或按 schema 默认值构造 `Constant` 展开），不产生对象存储请求。
- **严格行对齐保护**：校验每个已打开列组的逻辑行数与 manifest 一致；不一致直接报错中止查询，不静默产出脏数据。

### 4.2 墓碑可见性与内存可控设计

- **严格语义**：一行 `(pk, insert_ts)` 被抑制当且仅当存在同主键墓碑 `(pk, delete_ts)` 且 **`delete_ts > insert_ts`**（相等保留）。
- **两层作用域隔离**：
  - Segment 级 `_delta/`：绑定到单 Split，读完立即释放。
  - L0 `delta_log/`：按 `vchannel` / `partition_id` 作用域归属，并在计划阶段用 deltalog 的 `timestamp_to` 剪掉早于 Segment 最小 `insert_ts` 的历史删除文件。
- **无删除快路径**：若当前 Split 无适用墓碑（或用户显式传 `apply_deletes = false`），Phase 1 完全跳过 `PK` 和 `__timestamp` 列读取。
- **紧凑内存表示**：
  - `Int64` PK：排序后的 `Vec<(i64, u64)>`（16 bytes/entry，二分查找，内存仅为 `HashMap` 的 ~1/3）。
  - `VarChar` PK：连续字节 Arena + 排序偏移索引，支持配置 `tombstone_memory_limit` 防止极端大删改集合 OOM。

### 4.3 DuckDB 2.0.1 Filter Pushdown 契约

利用 `duckdb_v2.h` 的 `duckdb_v2_table_function_set_filter_pushdown_callback` 与 `duckdb_v2_table_function_filter_pushdown_accept`，遵循 **“保守粗筛默认全开，精确接管严格白名单”** 原则：

1. **L1 粗筛（不调用 `accept`，默认全开）**：
   - 将 DuckDB 传入的过滤表达式翻译为 `FilterExpr`，驱动 Partition 剪枝、Vortex `milvus.v2_zoned_row_group` ZoneMap 剪枝、Parquet RowGroup Min/Max 剪枝以及 Phase 1 候选行过滤。
   - **不调用 `accept`**，DuckDB 保留残余谓词兜底，彻底杜绝 NULL 三值逻辑、浮点 `NaN/-0.0`、字符排序规则差异导致的静默错结果。
2. **L2 精确接管（白名单 `accept`，可选开关）**：
   - 仅对 `Int8/16/32/64`、`Bool`、`Timestamp` 等无歧义类型的单列精确比较与 `IS NOT NULL`，在 Phase 1 完成精确过滤后才调用 `accept`，以便 DuckDB 进一步裁剪掉“只在 `WHERE` 出现、不在 `SELECT` 出现”的标量列。

### 4.4 Arrow 58 零拷贝类型映射

Rust Core 全程构建 Arrow 58 `RecordBatch`，通过 `arrow_array::ffi::to_ffi` 直接交给 DuckDB 2.0 Arrow Importer：

| Milvus 3.0 类型 | Arrow 58 `DataType` | DuckDB 2.0 LogicalType | 说明 |
| :--- | :--- | :--- | :--- |
| `Bool` / `Int8..64` / `Float` / `Double` | 对应原始 Arrow 类型 | 对应原始 DuckDB 类型 | 零拷贝 |
| `VarChar` / `String` | `Utf8View`（Vortex 原生） / `Utf8` | `VARCHAR` | Vortex `VarBinView` 零拷贝直通 |
| `Text`（Milvus LOB） | `Utf8View` / `LargeUtf8` | `VARCHAR` | 解码 inline LOB；外部 LOB 按文件 ID + offset 异步点查 |
| `JSON` | `Utf8` | `VARCHAR`（配合 `::JSON` / `->>`） | 无损透传 |
| `Timestamptz` | `Timestamp(Microsecond, Some("UTC"))` | `TIMESTAMPTZ` | 保留时区语义 |
| `FloatVector(dim)` | `FixedSizeList(Float32, dim)` | `FLOAT[dim]` | 直接使用 DuckDB `array_distance` / `array_cosine_similarity` |
| `Int8Vector(dim)` | `FixedSizeList(Int8, dim)` | `TINYINT[dim]` | 保留数值语义，支持 SQL 计算 |
| `Float16Vector` / `BFloat16Vector` | `FixedSizeBinary(2 * dim)` | `BLOB` | 无损原始字节 |
| `BinaryVector(dim)` | `FixedSizeBinary((dim + 7) / 8)` | `BLOB` | 无损原始字节 |
| `SparseFloatVector` | `Struct { indices: List<UInt32>, values: List<Float32> }` | `STRUCT(indices UINTEGER[], values FLOAT[])` | 标准嵌套结构 |
| `Array<T>` / `Struct` | Arrow `List<T>` / `Struct` | `T[]` / `STRUCT(...)` | 完整支持 Milvus 3.0 Struct 字段演进 |

---

## 5. 依赖选型清单（最新锁定版）

```toml
[workspace]
resolver = "3"
members = [
    "crates/milvus-vortex-layout",
    "crates/milvus-reader-core",
    "crates/milvus-duckdb-ext",
]

[workspace.package]
edition = "2024"
rust-version = "1.94.1"

[workspace.dependencies]
# DuckDB 2.0.1 C Extension API v2
duckdb-neo = { version = "~0.20001.0", features = ["build-extension"] }
duckdb-loadable-macros = { version = "~1.20001.0", features = ["neo"] }

# Arrow & Parquet 58 (aligned with milvus-storage main)
arrow = "58.0.0"
arrow-array = { version = "58.0.0", features = ["ffi"] }
arrow-schema = "58.0.0"
parquet = { version = "58.0.0", features = ["arrow", "async", "object_store"] }

# Vortex (aligned with milvus-storage main: 953f0b5f)
vortex = { git = "https://github.com/zilliztech/vortex", rev = "059feb02ddb7463370f25a1f2416ba4def37b61a", features = ["tokio"] }
vortex-btrblocks = { git = "https://github.com/zilliztech/vortex", rev = "059feb02ddb7463370f25a1f2416ba4def37b61a" }
vortex-compressor = { git = "https://github.com/zilliztech/vortex", rev = "059feb02ddb7463370f25a1f2416ba4def37b61a" }

# Storage, Manifest & Async Runtime
object_store = { version = "0.13", features = ["aws", "gcp", "azure", "http"] }
apache-avro = "0.17"
tokio = { version = "1", features = ["rt-multi-thread", "sync"] }
futures = "0.3"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
thiserror = "2"

# Optional future feature: Arrow Flight bridge (not enabled in lightweight default build)
# arrow-flight = { version = "58.0.0", optional = true }
# tonic = { version = "0.13", optional = true }
```

---

## 6. 并发调度、背压与取消机制

- **DuckDB `claim_batch` 并行**：每个 DuckDB 工作线程动态抢占一个 Segment Split（大 Segment 可按 RowGroup 切分），避免静态分配产生长尾。
- **有界异步预取**：每个 `LocalState` 维护容量 `2~4` 的 `tokio::sync::mpsc::Receiver<Result<RecordBatch>>`，在 DuckDB 消费当前 Batch 时后台并发预取 S3 Range；通道满时自动背压，严格锁死内存峰值。
- **即时取消传播**：每次 `exec` 检查 DuckDB interrupt 标志；查询中断或 `LIMIT` 提前满足时，`drop` Receiver 并 `abort()` 后台任务，立即取消在途 S3 HTTP 请求。
- **错误完整性**：任何 Segment / ColumnGroup / DeltaLog 损坏、缺失或超时立即向上报错，严禁跳过分片返回不完整结果。

---

## 7. SQL 接口与 Catalog 演进路径

`CatalogResolver` Trait 把“如何拿到一致的 StorageV3 Manifest 列表”与“如何扫描读取数据”彻底解耦：

1. **M1 入口 — 直读 StorageV3 Segment / Snapshot OCF（零集群依赖）**
   ```sql
   LOAD 'milvus_fdav.duckdb_extension';
   CREATE SECRET (TYPE S3, PROVIDER CREDENTIAL_CHAIN);

   -- 读取 Milvus 3.0 Snapshot（自动识别 Vortex / Parquet 混排，自动应用 _delta / L0 删除）
   SELECT id, category, array_cosine_similarity(vec, [0.1, 0.2, ...]::FLOAT[768]) AS score
   FROM milvus_scan('s3://my-bucket/snapshots/snap_01', 'docs')
   WHERE category = 'infra' AND score > 0.8
   ORDER BY score DESC
   LIMIT 20;

   -- 也可以直接扫单个 StorageV3 segment manifest（开发/调试/外部湖表极好用）
   SELECT count(*)
   FROM milvus_segment_scan('s3://my-bucket/files/insert_log/100/200/300', manifest_ver := 1);

   -- 元数据零数据面 I/O 巡检（展示列组格式 vortex/parquet、未压缩大小、删除状态）
   SELECT * FROM milvus_manifest_info('s3://my-bucket/snapshots/snap_01', 'docs');
   ```

2. **M3 入口 — 在线 Milvus 3.0 On-Demand 冷查询**
   ```sql
   -- 通过 Milvus 3.0 Snapshot / MixCoord API 获取带 GC 租约的一致视图，绕过 QueryNode 直读对象存储
   SELECT category, count(*)
   FROM milvus_live_scan('grpc://milvus:19530', 'default.products', consistency := 'flushed')
   GROUP BY category;
   ```

---

## 8. 实施路线与验收门槛

| 里程碑 | 交付内容 | 硬验收门槛 |
| :--- | :--- | :--- |
| **M0：Vortex 协议 POC**（3~5 天） | 创建独立 Workspace，落地 `milvus-vortex-layout` + 最小 CLI | 读取真实 Milvus 3.0（`format: vortex`）落盘的 StorageV3 Segment，无损还原 Arrow 58 `RecordBatch`，验证 `milvus.v2_zoned_row_group` 解码与 ZoneMap 剪枝生效 |
| **M1：DuckDB 2.0.1 双格式 MVP**（2 周） | `milvus-reader-core` + `milvus-duckdb-ext`，实现 `milvus_scan` / `milvus_segment_scan` / `milvus_manifest_info` | 跑通 Vortex、Parquet、混排 Segment、`_delta` + L0 删除、Schema Evolution、Projection Pushdown、Arrow C Data Interface 导入；与 Milvus 原生 `query()` 逐行 diff 100% 一致 |
| **M2：延迟物化 + Filter Pushdown + 外部 LOB**（2 周） | 两阶段延迟物化引擎 + DuckDB 2.0 Filter Pushdown（L1 保守 + L2 白名单）+ 外部 TEXT LOB | ① 通过 NULL / 边界值 / `delete_ts == insert_ts` / 取消中断回归测试；② 1M 行 × 768d 向量、1% 选择率压测：实测 Vortex 延迟物化对比 Parquet 全扫描的 S3 字节数与延迟收益 |
| **M3：在线 On-Demand 冷查接入**（按需） | `LiveMilvusResolver`（对接 Milvus 3.0 Snapshot 租约）+ 可选 `flight` feature | 验证未 `Load` 集合直接冷查、并发 Compaction/GC 场景无 `NoSuchKey`、Interrupt 及时回收在途 I/O |
