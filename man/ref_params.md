@ja{
# GUCパラメータ

本節ではPG-Stromの提供する設定パラメータについて説明します。
}
@en{
# GUC Parameters

This chapter describes PG-Strom configuration parameters.
}

@ja:## 機能単位の有効化/無効化
@en:## Feature Controls

@ja{
`pg_strom.enabled` [型: `bool` / 初期値: `on`]
:   プランナがPG-Stromの実行パスを生成するかどうかを制御します。
}
@en{
`pg_strom.enabled` [type: `bool` / default: `on`]
:   Controls whether the planner generates PG-Strom paths.
}

@ja{
`pg_strom.enable_gpuscan` [型: `bool` / 初期値: `on`]
:   GpuScanによるスキャンを有効化/無効化する。
}
@en{
`pg_strom.enable_gpuscan` [type: `bool` / default: `on`]
:   Enables/disables GpuScan
}

@ja{
`pg_strom.enable_gpuhashjoin` [型: `bool` / 初期値: `on`]
:   GpuHashJoinによるJOINを有効化/無効化する。
}
@en{
`pg_strom.enable_gpuhashjoin` [type: `bool` / default: `on`]
:   Enables/disables JOIN by GpuHashJoin
}

@ja{
`pg_strom.enable_gpujoin` [型: `bool` / 初期値: `on`]
:   GpuJoinの実行パスの生成を有効化または無効化します。
}
@en{
`pg_strom.enable_gpujoin` [type: `bool` / default: `on`]
:   Enables or disables generation of GpuJoin paths.
}

@ja{
`pg_strom.enable_gpupreagg` [型: `bool` / 初期値: `on`]
:   GpuPreAggによる集約処理を有効化/無効化する。
}
@en{
`pg_strom.enable_gpupreagg` [type: `bool` / default: `on`]
:   Enables/disables GpuPreAgg
}

@ja{
`pg_strom.enable_gpusort` [型: `bool` / 初期値: `on`]
:   GPU-Sortによるソートを制御します。詳しくは[GPUソート](gpusort.md)を参照してください。
}
@en{
`pg_strom.enable_gpusort` [type: `bool` / default: `on`]
:   Controls sorting with GPU-Sort. See [GPU-Sort](gpusort.md) for details.
}

@ja{
`pg_strom.enable_numeric_aggfuncs` [型: `bool` / 初期値: `on`]
:   `numeric`データ型を引数に取る集約演算をGPUで処理するかどうかを制御する。
:   GPUでの集約演算において`numeric`データ型は128bit固定小数点変数にマッピングされるため、極端に大きな数、あるいは高精度な数の集計を行う場合はエラーとなってしまいます。そのようなワークロードに対しては、この設定値を `off` にしてCPUで集約演算を実行するよう強制する事ができます。
}
@en{
`pg_strom.enable_numeric_aggfuncs` [type: `bool` / default: `on`]
:   Enables/disables support of aggregate function that takes `numeric` data type.
:   Note that aggregated function at GPU mapps `numeric` data type to 128bit fixed-point variable, so it raises an error if you run the aggregate functions with extremely large or highly-precise values. You can turn off this configuration to enforce the aggregate functions being operated by CPU.
}

@ja{
`pg_strom.enable_brin` [型: `bool` / 初期値: `on`]
:   BRINインデックスを使ったテーブルスキャンを有効化/無効化する。
}
@en{
`pg_strom.enable_brin` [type: `bool` / default: `on`]
:   Enables/disables BRIN index support on tables scan
}

@ja{
`pg_strom.cpu_fallback` [型: `enum` / 初期値: `off`]
:   GPUからCPUでの再実行が要求された場合の動作を制御します。
:   `off`（`false`、`no`、`0`）はエラーを返します。`notice` はCPUで再実行し、`NOTICE` レベルで報告します。`on`（`true`、`yes`、`1`）も再実行し、`DEBUG2` レベルで報告します。
}
@en{
`pg_strom.cpu_fallback` [type: `enum` / default: `off`]
:   Controls how PG-Strom responds when GPU execution requests a CPU recheck.
:   `off` (`false`, `no`, `0`) raises an error. `notice` retries on the CPU and reports the fallback at `NOTICE` level. `on` (`true`, `yes`, `1`) also retries and reports it at `DEBUG2` level.
}

@ja{
`pg_strom.regression_test_mode` [型: `bool` / 初期値: `off`]
:   GPUモデル名など、実行環境に依存して表示が変わる可能性のある`EXPLAIN`コマンドの出力を抑制します。これはリグレッションテストにおける偽陽性を防ぐための設定で、通常は利用者が操作する必要はありません。
}
@en{
`pg_strom.regression_test_mode` [type: `bool` / default: `off`]
:   It disables some `EXPLAIN` command output that depends on software execution platform, like GPU model name. This keeps environment-specific details out of regression test output.
}



@ja{
`pg_strom.enable_select_into_direct` [型: `bool` / 初期値: `on`]
:   条件を満たす `SELECT INTO` と `CREATE TABLE AS` で、PG-Stromが結果を作成先へ直接書き込む処理を許可します。作成先は一時または `UNLOGGED` のヒープテーブルで、CPUフォールバックが無効である必要があります。
}
@en{
`pg_strom.enable_select_into_direct` [type: `bool` / default: `on`]
:   Allows PG-Strom to write results directly to the destination table for eligible `SELECT INTO` and `CREATE TABLE AS` statements. The destination must be a temporary or `UNLOGGED` heap table, and CPU fallback must be disabled.
}

@ja:## オプティマイザに関する設定
@en:## Optimizer Configuration

@ja{
`pg_strom.gpu_setup_cost` [型: `real` / 初期値: `100 * DEFAULT_SEQ_PAGE_COST`]
:   GPUデバイスの初期化に要するコストとして使用する値。
}
@en{
`pg_strom.gpu_setup_cost` [type: `real` / default: `100 * DEFAULT_SEQ_PAGE_COST`]
:   Cost value for initialization of GPU device
}

@ja{
`pg_strom.gpu_tuple_cost` [型: `real` / 初期値: `DEFAULT_CPU_TUPLE_COST`]
:   GPUへ送出する／受け取るタプル一個あたりのコストとして使用する値。
}
@en{
`pg_strom.gpu_tuple_cost` [type: `real` / default: `DEFAULT_CPU_TUPLE_COST`]
:   Cost value to send tuples to, or receive tuples from GPU for each.
}

@ja{
`pg_strom.gpu_operator_cost` [型: `real` / 初期値: `DEFAULT_CPU_OPERATOR_COST / 16`]
:   GPU上で式を評価する際の推定コストです。プランナはこの値とCPU側の演算コストとの比率を、GPUでの式評価のコスト見積もりに使います。
}
@en{
`pg_strom.gpu_operator_cost` [type: `real` / default: `DEFAULT_CPU_OPERATOR_COST / 16`]
:   Estimated cost of evaluating an expression on the GPU. The planner uses the ratio of this value to the CPU operator cost when costing GPU expression evaluation.
}

@ja{
`pg_strom.enable_partitionwise_gpujoin` [型: `bool` / 初期値: `on`]
:   パーティション化されたテーブルに対するGpuJoinを生成するかどうかを制御します。`off` にすると、パーティション化されたテーブルスキャンを伴うGpuJoinパスの生成を抑止します。
}
@en{
`pg_strom.enable_partitionwise_gpujoin` [type: `bool` / default: `on`]
:   Controls whether the planner generates GpuJoin paths for partitioned tables. Setting it to `off` suppresses GpuJoin paths with a partitioned table scan.
}

@ja{
`pg_strom.enable_partitionwise_gpupreagg` [型: `bool` / 初期値: `on`]
:   パーティション化された入力に対するGpuPreAggパスをプランナが生成するかどうかを制御します。
}
@en{
`pg_strom.enable_partitionwise_gpupreagg` [type: `bool` / default: `on`]
:   Controls whether the planner generates GpuPreAgg paths for partitioned inputs.
}

@ja{
`pg_strom.pinned_inner_buffer_threshold` [型: `int` / 初期値: `0`]
:   GpuScanまたはGpuJoinの結果を、そのまま後続のGpuJoinの内部バッファとしてGPU側に保持するための閾値です。推定バッファサイズが指定値以上のときに候補になります。単位はMBで、`0` は無効を意味します。
}
@en{
`pg_strom.pinned_inner_buffer_threshold` [type: `int` / default: `0`]
:   Minimum estimated buffer size, in MB, for retaining the result of a GpuScan or GpuJoin on the GPU as the inner buffer of a subsequent GpuJoin. A value of `0` disables this optimization.
}

@ja{
`pg_strom.pinned_inner_buffer_partition_size` [型: `int` / 初期値: 自動]
:   Pinned Inner Bufferを分割する際の目標サイズをMBで指定します。初期値の計算には、利用可能なGPUのうち最小のデバイスメモリ容量を使います。容量が20 GiB以上なら `(容量 − 6 GiB) × 0.9`、20 GiB未満なら `容量 × 0.75` をMiB単位で切り捨て、下限を1 GiBとします。
:   詳しくは[Pinned Inner Buffer](pinned_buffer.md)を参照してください。
}
@en{
`pg_strom.pinned_inner_buffer_partition_size` [type: `int` / default: auto]
:   Target partition size in MB when splitting a pinned inner buffer. The default uses the smallest device memory capacity among the available GPUs. For capacities of 20 GiB or more, it uses `(capacity − 6 GiB) × 0.9`. For smaller capacities, it uses `capacity × 0.75`. The result is rounded down to a whole MiB with a minimum of 1 GiB.
:   See [Pinned Inner Buffer](pinned_buffer.md) for details.
}


@ja:## エグゼキュータに関する設定
@en:## Executor Configuration

@ja{
`pg_strom.max_async_tasks` [型: `int` / 初期値: `16`]
:   GPU Serviceとの接続ごとに、実行中のコマンドと結果が到着済みでクエリ側が未取得のコマンドを合わせて、追加投入を制御する上限です。GPU Serviceは同じ値をGPUごとの実行ワーカースレッド数の目標に使います。範囲は `1`～`256` で、設定値はインスタンス内で共有されます。
}
@en{
`pg_strom.max_async_tasks` [type: `int` / default: `16`]
:   Limits command submission on each connection to GPU Service based on the combined number of running commands and completed commands awaiting retrieval. GPU Service also uses this value as its target number of execution worker threads per GPU. The range is `1` to `256`, and the setting is shared across the PostgreSQL instance.
}

@ja:## GPUダイレクトSQLの設定
@en:## GPUDirect SQL Configuration

@ja{
`pg_strom.gpudirect_driver` [型: `enum` / 初期値: 環境に依存]
:   GPUダイレクトSQLのドライバを起動時に選びます。候補は `cufile`、`nvme_strom`、`vfs` です。HeteroDB Extraが提供するドライバに応じて候補が登録され、初期値はこの順で利用可能な最初の値です。
}
@en{
`pg_strom.gpudirect_driver` [type: `enum` / default: environment-dependent]
:   Selects the GPU-Direct SQL driver at server startup. The possible values are `cufile`, `nvme_strom`, and `vfs`. Available choices depend on the drivers provided by HeteroDB Extra. The first available value in that order is the default.
}

@ja{
`pg_strom.gpudirect_enabled` [型: `bool` / 初期値: 環境に依存]
:   GPUダイレクトSQLを有効化または無効化します。対応GPUがある場合の初期値は `on`、それ以外では `off` です。
}
@en{
`pg_strom.gpudirect_enabled` [type: `bool` / default: environment-dependent]
:   Enables or disables GPU-Direct SQL. The default is `on` when a supported GPU is available and `off` otherwise.
}

@ja{
`pg_strom.gpu_direct_seq_page_cost` [型: `real` / 初期値: `DEFAULT_SEQ_PAGE_COST / 4`]
:   オプティマイザが実行プランのコストを計算する際に、GPU-Direct SQLを用いてテーブルをスキャンする場合のコストとして`seq_page_cost`の代わりに使用される値。
}
@en{
`pg_strom.gpu_direct_seq_page_cost` [type: `real` / default: `DEFAULT_SEQ_PAGE_COST / 4`]
:   The cost of scanning a table using GPU-Direct SQL, instead of the `seq_page_cost`, when the optimizer calculates the cost of an execution plan.
}

@ja{
`pg_strom.gpudirect_threshold` [型: `int` / 初期値: `2GB`]
:   ヒープテーブルに対してGPUダイレクトSQLを検討する最小推定サイズです。単位を省略するとkBとして解釈します。Arrow_Fdwでは別の判定経路を使います。
}
@en{
`pg_strom.gpudirect_threshold` [type: `int` / default: `2GB`]
:   Minimum estimated heap table size for considering GPU-Direct SQL. Values without a unit are interpreted as kB. Arrow_Fdw uses a separate eligibility check.
}

@ja{
`pg_strom.manual_optimal_gpus` [型: `text` / 初期値: なし]
:   NVMEデバイスやNFS区画など、ストレージ区画ごとに最も近傍と判定されるGPUを手動で設定します。
:   書式は `{<nvmeX>|/path/to/tablespace}=gpuX[:gpuX...]`で、NVMEデバイスまたはテーブルスペースのパスと、その近傍であるGPU（複数可）を記述します。カンマで区切って複数の設定を記述する事も可能です。
:   例: `pg_strom.manual_optimal_gpus = 'nvme1=gpu0,nvme2=gpu1,/mnt/nfsroot=gpu0'`
:   - `<gpuX>`はデバイス番号Xを持つGPUです。
:   - `<nvmeX>`はローカルのNVME-SSDまたはリモートのNVME-oFデバイスを意味します。
:   - `/path/to/tablespace`は、テーブルスペースに紐づいたディレクトリのフルパスです。
:   ローカルのNVME-SSDに対しては多くの場合自動設定で十分ですが、NVME-oFデバイスやNFS-over-RDMAを使用する場合、機械的に近傍のGPUを特定する事ができないため、手動で近傍のGPUを指定する必要があります。
}
@en{
`pg_strom.manual_optimal_gpus` [type: `text` / default: none]
:   It manually configures the closest GPU for the target storage volumn, like NVME device or NFS volume.
:   Its format string is: `{<nvmeX>|/path/to/tablespace}=gpuX[:gpuX...]`. It describes relationship between the closest GPU and NVME device or tablespace directory path. It accepts multiple configurations separated by comma character.
:   Example: `pg_strom.manual_optimal_gpus = 'nvme1=gpu0,nvme2=gpu1,/mnt/nfsroot=gpu0'`
:   - `<gpuX>` means a GPU with device identifier X.
:   - `<nvmeX>` means a local NVME-SSD or a remote NVME-oF device.
:   - `/path/to/tablespace` means full-path of the tablespace directory.
:   Automatic configuration is often sufficient for local NVME-SSD drives, however, you should manually configure the closest GPU for NVME-oF or NFS-over-RDMA volumes.
}

@ja{
`pg_strom.gpu_selection_policy` [型: `text` / 初期値: `optimal`]
:   ストレージを読み出す際のGPUの選択方針です。`optimal`、`numa`、`system` を指定できます。
}
@en{
`pg_strom.gpu_selection_policy` [type: `text` / default: `optimal`]
:   GPU selection policy for storage reads. The accepted values are `optimal`, `numa`, and `system`.
}

@ja:## Arrow_Fdw関連の設定
@en:## Arrow_Fdw Configuration

@ja{
`arrow_fdw.enabled` [型: `bool` / 初期値: `on`]
:   Arrow_FdwのForeign Scanに対するプランナの評価を制御します。`off` にしても、ArrowファイルやParquetファイルを読むForeign Scanは候補に残ります。
}
@en{
`arrow_fdw.enabled` [type: `bool` / default: `on`]
:   Controls how the planner costs Arrow_Fdw Foreign Scan paths. These paths remain available for reading Arrow or Parquet files when the setting is `off`.
}

@ja{
`arrow_fdw.stats_hint_enabled` [型: `bool` / 初期値: `on`]
:   min/max統計情報を使い、検索条件に一致する行がないと判定できるArrowのレコードバッチやParquetの行グループを読み飛ばすかどうかを制御します。
}
@en{
`arrow_fdw.stats_hint_enabled` [type: `bool` / default: `on`]
:   Controls whether min/max statistics are used to skip Arrow record batches or Parquet row groups that cannot match the query predicates.
}

@ja{
`arrow_fdw.metadata_cache_size` [型: `int` / 初期値: `512MB`]
:   ArrowファイルとParquetファイルのメタデータをキャッシュする共有メモリの容量です。下限は `32MB` で、変更にはPostgreSQLの再起動が必要です。
}
@en{
`arrow_fdw.metadata_cache_size` [type: `int` / default: `512MB`]
:   Size of the shared memory cache for Arrow and Parquet file metadata. The minimum is `32MB`, and changes require a PostgreSQL restart.
}

@ja{
`arrow_fdw.metadata_prefetch_nworkers` [型: `int` / 初期値: `4`]
:   【実験的実装】メタデータのプリフェッチ処理に使うワーカースレッド数です。`0`～`100` を指定でき、`0` は無効を意味します。起動時に設定します。
}
@en{
`arrow_fdw.metadata_prefetch_nworkers` [type: `int` / default: `4`]
:   [EXPERIMENTAL IMPLEMENTATION] Number of worker threads for metadata prefetching. The accepted range is `0` to `100`, where `0` disables prefetching. Set this at server startup.
}

@ja{
`arrow_fdw.parquet_parallel_read_threshold` [型: `int` / 初期値: `8`]
:   Parquet読み出しにスレッドプールを使う最小読み出し列数です。`-1` で無効、`0` で対象となる読み出しに常に使用します。
}
@en{
`arrow_fdw.parquet_parallel_read_threshold` [type: `int` / default: `8`]
:   Minimum number of columns to read before using the thread pool for Parquet reads. Set to `-1` to disable it or `0` to use it for all eligible reads.
}

@ja:## Parquet Cacheの設定
@en:## Parquet Cache Configuration

@ja{
`pg_strom.parquet_cache_path` [型: `text` / 初期値: 未設定]
:   Parquet Cacheのキャッシュファイルのパスです。未設定の場合はParquet Cacheが無効になります。起動時に設定します。
}
@en{
`pg_strom.parquet_cache_path` [type: `text` / default: unset]
:   Path to the Parquet Cache file. Parquet Cache is disabled when this setting is unset. Set this at server startup.
}

@ja{
`pg_strom.parquet_cache_size` [型: `int` / 初期値: `160GB`]
:   キャッシュファイルの設定容量です。範囲は `32GB`～`16TB` で、単位を省略するとMBとして解釈します。容量は割り当て単位の1,000倍を超える必要があります。起動時に設定します。
}
@en{
`pg_strom.parquet_cache_size` [type: `int` / default: `160GB`]
:   Configured capacity of the cache file. The range is `32GB` to `16TB`, and values without a unit are interpreted as MB. The capacity must exceed 1,000 allocation blocks. Set this at server startup.
}

@ja{
`arrow_fdw.parquet_cache_enabled` [型: `bool` / 初期値: `on`]
:   キャッシュファイルを設定済みのインスタンスで、GPUを使うParquet読み出しにParquet Cacheを使用するかどうかを制御します。セッション単位で変更できます。
}
@en{
`arrow_fdw.parquet_cache_enabled` [type: `bool` / default: `on`]
:   Controls whether GPU Parquet reads use Parquet Cache when a cache file is configured for the instance. This setting can be changed per session.
}

@ja{
`pg_strom.parquet_cache_unitsz` [型: `int` / 初期値: `2MB`]
:   キャッシュファイルの割り当て単位です。`1MB`～`256MB` の範囲で、2のべき乗のMB値を指定します。
}
@en{
`pg_strom.parquet_cache_unitsz` [type: `int` / default: `2MB`]
:   Allocation block size in the cache file. Specify a power of two in MB between `1MB` and `256MB`.
}

@ja{
`pg_strom.parquet_cache_eviction_min_seconds` [型: `real` / 初期値: `600`]
:   キャッシュエントリの追い出し候補を選ぶ際にランダムに決める経過時間の下限です。単位は秒です。起動時に設定します。
}
@en{
`pg_strom.parquet_cache_eviction_min_seconds` [type: `real` / default: `600`]
:   Lower bound, in seconds, for the randomly selected age threshold used to identify eviction candidates. Set this at server startup.
}

@ja{
`pg_strom.parquet_cache_eviction_max_seconds` [型: `real` / 初期値: `7200`]
:   追い出し候補の経過時間の閾値の上限です。単位は秒です。起動時に設定します。
}
@en{
`pg_strom.parquet_cache_eviction_max_seconds` [type: `real` / default: `7200`]
:   Upper bound, in seconds, for the age threshold used to identify eviction candidates. Set this at server startup.
}

@ja{
`pg_strom.parquet_cache_eviction_bonus` [型: `real` / 初期値: `2.0`]
:   キャッシュヒットの履歴に応じて追い出しを遅らせる実験的な係数です。v6.2の実装では、係数とボーナスカウンタの積をミリ秒相当として扱います。起動時に設定します。
}
@en{
`pg_strom.parquet_cache_eviction_bonus` [type: `real` / default: `2.0`]
:   Experimental factor that delays eviction based on cache hit history. In v6.2, the product of this factor and the bonus counter is interpreted in milliseconds. Set this at server startup.
}

@ja{
`pg_strom.parquet_cache_target_usage` [型: `real` / 初期値: `98.0`]
:   アイドル時のメンテナンスで目標とする、全ブロックに対する割り当て済みブロックの比率です。設定範囲は `80.0`～`100.0` で、値は百分率です。
}
@en{
`pg_strom.parquet_cache_target_usage` [type: `real` / default: `98.0`]
:   Target percentage of allocated blocks during idle maintenance. The accepted range is `80.0` to `100.0`.
}

@ja{
`pg_strom.parquet_cache_max_async_write` [型: `int` / 初期値: `80`]
:   待機中と処理中を合わせた非同期キャッシュ書き込みタスクの上限です。上限に達すると、新たなキャッシュ書き込み要求はキューに入りません。
}
@en{
`pg_strom.parquet_cache_max_async_write` [type: `int` / default: `80`]
:   Maximum number of pending and running asynchronous cache write tasks combined. When this limit is reached, new cache write requests are skipped.
}

@ja:## GPUキャッシュの設定
@en:## GPU Cache Configuration

@ja{
`pg_strom.enable_gpucache` [型: `bool` / 初期値: `on`]
:   検索/分析系のクエリでGPUキャッシュを使用するかどうかを制御します。
:   なお、この設定値を`off`にしてもトリガ関数は引き続き更新ログを送出し続けます。
}
@en{
`pg_strom.enable_gpucache` [type: `bool` / default: `on`]
:   Controls whether search/analytic query tries to use GPU Cache.
:   Note that GPU Cache trigger functions continue to send the update logs, even if this parameter is turned off.
}

@ja{
`pg_strom.gpucache_max_relation_entries` [型: `int` / 初期値: `1024`]
:   GPUキャッシュを設定できるテーブル数の上限です。通常、既定値から変更する必要はありません。
:   本パラメータはPostgreSQLの起動時にのみ設定できます。
}
@en{
`pg_strom.gpucache_max_relation_entries` [type: `int` / default: `1024`]
:   The maximum number of tables that GPU Cache can be configured. Usually, no need to change from the default.
:   This parameter can be set only at the PostgreSQL startup.
}

@ja{
`pg_strom.gpucache_log_buffer_size` [型: `int` / 初期値: `512MB`]
:   GPUごとの更新ログバッファ容量として登録されている起動時パラメータです。v6.2の実行処理では参照されません。
}
@en{
`pg_strom.gpucache_log_buffer_size` [type: `int` / default: `512MB`]
:   Startup parameter registered for the update log buffer size per GPU. The v6.2 execution code does not use this value.
}

@ja{
`pg_strom.gpucache_sync_interval` [型: `int` / 初期値: `3000`]
:   更新ログ同期の時間閾値（ミリ秒）として登録されている起動時パラメータです。v6.2の実行処理では参照されません。
}
@en{
`pg_strom.gpucache_sync_interval` [type: `int` / default: `3000`]
:   Startup parameter registered for the update log synchronization interval in milliseconds. The v6.2 execution code does not use this value.
}

@ja{
`pg_strom.gpucache_sync_threshold` [型: `int` / 初期値: `256`]
:   更新ログ同期の容量閾値（MB）として登録されている起動時パラメータです。v6.2の実行処理では参照されません。
}
@en{
`pg_strom.gpucache_sync_threshold` [type: `int` / default: `256`]
:   Startup parameter registered for the update log synchronization size threshold in MB. The v6.2 execution code does not use this value.
}

@ja:## GPUデバイスに関連する設定
@en:## GPU Device Configuration

@ja{
`pg_strom.gpu_mempool_segment_sz` [型: `int` / 初期値: `1GB`]
:   GPU Serviceがメモリプール用にGPUメモリを確保する際のセグメントサイズです。
:   GPUデバイスメモリの割当ては比較的ヘビーな処理であるため、メモリプールを使用してメモリを使い回す事が推奨されています。
}
@en{
`pg_strom.gpu_mempool_segment_sz` [type: `int` / default: `1GB`]
:   The segment size when GPU Service allocates GPU device memory for the memory pool.
:   GPU device memory allocation is a relatively heavy process, so it is recommended to use memory pools to reuse memory.
}

@ja{
`pg_strom.gpu_mempool_max_ratio` [型: `real` / 初期値: `0.50`]
:   GPUの総デバイスメモリ容量に対する、I/Oマッピングされたメモリプールの容量上限の比率です。`0.50` は50%を表します。
}
@en{
`pg_strom.gpu_mempool_max_ratio` [type: `real` / default: `0.50`]
:   Limits the I/O-mapped memory pool to a fraction of the GPU's total device memory. A value of `0.50` means 50%.
}

@ja{
`pg_strom.gpu_mempool_min_ratio` [型: `real` / 初期値: `0.05`]
:   メモリプールの縮小を始める容量の目安を、GPUの総デバイスメモリ容量に対する比率で指定します。I/Oマップ用とCUDA管理メモリ用のプールにそれぞれ適用されます。
}
@en{
`pg_strom.gpu_mempool_min_ratio` [type: `real` / default: `0.05`]
:   Sets the threshold for shrinking a memory pool as a fraction of the GPU's total device memory. The threshold applies separately to the I/O-mapped and CUDA managed memory pools.
}

@ja{
`pg_strom.gpu_mempool_release_delay` [型: `int` / 初期値: `5000ms`]
:   空になったセグメントをメモリプールのメンテナンスで解放対象とするまでの最短時間です。単位を省略するとミリ秒として解釈します。
}
@en{
`pg_strom.gpu_mempool_release_delay` [type: `int` / default: `5000ms`]
:   Minimum time an empty segment must remain idle before pool maintenance can release it. Values without a unit are interpreted as milliseconds.
}

@ja{
`pg_strom.cuda_toolkit_basedir` [型: `text` / 初期値: ビルド時の CUDA_PATH]
:   PG-StromがGPUコードを検査またはビルドする際に使うCUDA Toolkitのインストールディレクトリです。変更にはPostgreSQLの再起動が必要です。
}
@en{
`pg_strom.cuda_toolkit_basedir` [type: `text` / default: build-time CUDA_PATH]
:   CUDA Toolkit installation directory used to inspect or build GPU code. Changes require a PostgreSQL restart.
}

@ja{
`pg_strom.cuda_stack_limit` [型: `int` / 初期値: `32kB`]
:   GPUスレッドごとに自動調整されるCUDAスタックサイズの上限です。単位を省略するとkBとして解釈します。変更にはPostgreSQLの再起動が必要です。
}
@en{
`pg_strom.cuda_stack_limit` [type: `int` / default: `32kB`]
:   Upper limit on the adaptive CUDA stack size per GPU thread. Values without a unit are interpreted as kB. Changes require a PostgreSQL restart.
}

@ja{
`pg_strom.cuda_visible_devices` [型: `text` / 初期値: `null`]
:   PostgreSQLの起動時に特定のGPUデバイスだけを認識させたい場合は、カンマ区切りでGPUデバイス番号を記述します。
:   これは環境変数`CUDA_VISIBLE_DEVICES`を設定するのと同等です。
}
@en{
`pg_strom.cuda_visible_devices` [type: `text` / default: `null`]
:   Comma-separated list of GPU device identifiers to make visible at PostgreSQL startup.
:   It is equivalent to the environment variable `CUDA_VISIBLE_DEVICES`
}

@ja:## 開発者向けの設定
@en:## Developer's Configurations

@ja{
`pg_strom.explain_developer_mode` [型: `bool` / 初期値: `off`]
:   EXPLAIN VERBOSEで表示される様々な情報のうち、開発者向けに有用な情報を表示します。これらは一般ユーザやDB管理者にとっては煩雑な情報であるため、通常は初期値のまま利用する事をお勧めします。
}
@en{
`pg_strom.explain_developer_mode` [型: `bool` / 初期値: `off`]
:   Among the various information displayed by EXPLAIN VERBOSE, this option displays information that is useful for developers. Since this information is cumbersome for general users and DB administrators, we recommend that you usually leave it at the default value.
}

@ja{
`pg_strom.extra_ereport_level` [型: `int` / 初期値: 自動]
:    heterodb-extraモジュールが報告するエラーのレベルを0～2で指定します。
:    初期値は環境変数`HETERODB_EXTRA_EREPORT_LEVEL`の値により設定され、未設定の場合は`0`となります。
}
@en{
`pg_strom.extra_ereport_level` [type: `int` / default: auto]
:    Specifies the error level reported by the heterodb-extra module from 0 to 2.
:    The initial value is set by the value of the environment variable `HETERODB_EXTRA_EREPORT_LEVEL`, and if not set, it will be `0`.
}

@ja{
`pg_strom.debug_xpujoinpath` [型: `bool` / 初期値: `off`]
:   GpuJoinパスの生成に関する開発者向けデバッグ出力を有効にします。
}
@en{
`pg_strom.debug_xpujoinpath` [type: `bool` / default: `off`]
:   Enables developer debugging output for GpuJoin path generation.
}

