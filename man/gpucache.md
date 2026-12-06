@ja:#GPUキャッシュ
@en:#GPU Cache

@ja:##概要
@en:##Overview

@ja{
GPUにはホストシステムのRAMとは独立なデバイスメモリが搭載されており、GPUで計算するにはPCI-Eバスなどを通じて、一旦、ホストシステムやストレージデバイスからデータをGPUデバイスメモリ側へ転送する必要があります。
PG-StromがSQLクエリをGPUで処理する場合も例外ではなく、内部的には、PostgreSQLテーブルから読み出したレコードをGPUへと転送し、その上でGPUでSQLの各種処理を実行します。
しかしこれらの処理には、多かれ少なかれテーブルの読み出しやデータの転送に時間を要します（多くの場合、GPUでの処理よりも遥かに長い時間の！）。
}
@en{
GPU has a device memory that is independent of the RAM in the host system, and in order to calculate on the GPU, data must be transferred from the host system or storage device to the GPU device memory once through the PCI-E bus.
The same is true when PG-Strom processes SQL queries on the GPU. Internally, the records read from the PostgreSQL table are transferred to the GPU, and then various SQL operations are executed on the GPU.
However, these processes take time to read the tables and transfer the data. (In many cases, much longer than the processing on the GPU!)
}

@ja{
GPUキャッシュ（GPU Cache）とは、GPUデバイスメモリ上に予め領域を確保しておき、そこにPostgreSQLテーブルの複製を保持しておく機能です。

比較的データサイズの小さな（～10GB程度）データセットで、更新頻度が高いうえに、しばしばリアルタイムのデータに対して検索/分析系のSQLを実行するというパターンを意図しています。

後述するログベースの同期メカニズムにより、並列度の高いトランザクショナルなワークロードを妨げることなくGPUキャッシュを最新の状態に保つ事が可能です。
その一方で、検索/分析系のSQLを実行する際には既にGPU上にデータがロードされているため、改めてテーブルからレコードを読み出したり、PCI-Eバスを介してデータを転送したりする事なく、SQLワークロードを実行する事ができるようになります。
}
@en{
GPU Cache is a function that reserves an area on the GPU device memory in advance and keeps a copy of the PostgreSQL table there.
This can be used to execute search/analysis SQL in real time for data that is relatively small(~10GB) and is frequently updated.
The log-based synchronization mechanism described below allows GPU Cache to be kept up-to-date without interfering with highly parallel and transactional workloads.
Nevertheless, you can process search/analytical SQL workloads on data already loaded on GPU Cache without reading the records from the table again or transferring the data over the PCI-E bus.
}

![GPU Cache Usage](./img/gpucache_usage.png)

@ja{
GPUキャッシュの典型的な利用シーンとしては、自動車や携帯電話といったモバイルデバイスの位置情報（現在位置）を時々刻々収集し、[GPU版PostGIS](postgis.md)などを用いて他のデータと突き合わせるといったケースが考えられます。
多数のデバイスから送出される位置情報の更新は極めて更新ヘビーなワークロードですが、一方で、最新の位置情報に基づいて検索/分析クエリを実行する必要もあるため、これら更新データを遅滞なくGPU側へ適用する必要があります。
データサイズには制約がありますが、GPUキャッシュは高頻度の更新と、高性能な検索/分析クエリの実行を両立する一つのオプションです。
}
@en{
A typical use case of GPU Cache is to join location data, such as the current position of a mobile device like a car or a cell phone, collected in real time with other data using [GPU-PostGIS](postgis.md).
The workload of updating location information sent out by many devices is extremely heavy. However, it also needs to be applied on the GPU side without delay in order to perform search/analysis queries based on the latest location information.
Although the size is limited, GPU Cache is one option to achieve both high frequency updates and high-performance search/analysis query execution.
}

@ja:##アーキテクチャ
@en:##Architecture

@ja{
GPUキャッシュでは、並列度の高い更新系ワークロードに対応することと、検索/分析クエリが常に最新のデータを参照するという2つの要件をクリアする必要があります。

多くのシステムではCPUとGPUはPCI-Eバスを介して接続され、その通信には相応のレイテンシが発生します。
そのため、GPUキャッシュの対象テーブルが1行更新されるたびにGPUキャッシュを同期していては、トランザクション性能に大きな影響を与えてしまいます。

GPUキャッシュを作成すると、GPUデバイスメモリ上にキャッシュ用のメモリ領域を確保するだけでなく、ホスト側のメモリ上にREDOログバッファを作成します。
テーブルの更新を伴うSQLコマンド（INSERT、UPDATE、DELETE）を実行すると、AFTER ROWトリガによって更新内容がREDOログバッファにコピーされますが、この処理はGPUへの呼び出しを伴わない、CPUとRAMだけで完結する処理ですので、トランザクション性能への影響はほとんどありません。
}
@en{
GPU Caches needs to satisfy two requirements: highly parallel update-based workloads and search/analytical queries on constantly up-to-date data.
In many systems, the CPU and GPU are connected via the PCI-E bus, and there is a reasonable delay in their communication. Therefore, synchronizing GPU Cache every time a row is updated in the target table will significantly degrade the transaction performance.
Using GPU Cache allocates a "REDO Log Buffer" on the memory on the host side in addition to the area on the memory of the GPU.
When a SQL command (INSERT, UPDATE, DELETE) is executed to update a table, the updated contents are copied to the REDO Log Buffer by the AFTER ROW trigger. Since this process can be completed by CPU and RAM alone without any GPU call, it has little impact on transaction performance.
}

![GPU Cache Architecture](./img/gpucache_arch.png)

@ja{
REDOログバッファに未適用のREDOログが一定量たまるか、最後の書き込みから一定時間が経過すると、GPU Service内のGPUキャッシュ用ワーカによって未適用のREDOログはGPUへロードされ、更新差分をGPUキャッシュに適用します。
この時、REDOログはまとめてGPUに転送され、さらにGPUの数千プロセッサコアが並列にREDOログを適用するため、通常は処理遅延が問題となる事はありません。
}

@en{
When a certain amount of unapplied REDO Log Entries accumulate in the REDO Log Buffer, or a certain amount of time has passed since the last write, it is loaded by the worker for GPU Cache in the GPU Service and applied to GPU Cache.
At this time, REDO Log Entries are transferred to the GPU in batches and processed in parallel by thousands of processor cores on the GPU, so delays caused by this process are rarely a problem.
}

@ja{
検索/分析クエリでGPUキャッシュの対象テーブルを参照する際には、テーブルからデータを読み出してGPUにロードするのではなく、既にGPUデバイスメモリ上に割当て済みのGPUキャッシュをマッピングして利用します。これに先立って、クエリの実行開始時点で未適用のREDOログが存在する場合、これらは全て、検索/分析クエリの実行前にGPUキャッシュへ適用されます。
そのため、検索/分析クエリが対象のGPUキャッシュをスキャンした結果は、直接テーブルを参照した場合と同じ結果を返す事となり、問い合わせの一貫性は常に保持されています。
}

@en{
Search/analysis queries against the target table in GPU Cache do not load the table data, but use the data mapped from GPU Cache pre-allocated on the GPU device memory.
If there are any unapplied REDO Logs at the start of the search/analysis query, they will all be applied to GPU Cache. 
This means that the results of a search/analysis query scanning the target GPU Cache will return the same results as if it were referring to the table directly, and the query will always be consistent.
}

@ja:##設定
@en:##Configuration

@ja{
GPUキャッシュを有効にするには、対象となるテーブルに対して
`pgstrom.gpucache_sync_trigger()`関数を実行するAFTER INSERT OR UPDATE OR DELETEの行トリガを設定します。

レプリケーションのスレーブ側でGPUキャッシュを使用する場合、このトリガの発行モードが`ALWAYS`である事が必要です。

以下の例は、テーブル `dpoints` に対してGPUキャッシュを設定する例です。
}
@en{
To enable GPU Cache, configure a trigger that executes `pgstrom.gpucache_sync_trigger()` function
on AFTER INSERT OR UPDATE OR DELETE for each row.

If GPU Cache is used on the replication slave, the invocation mode of this trigger must be `ALWAYS`.

Below is an example to configure GPU Cache on the `dpoints` table.
}

```
=# create trigger row_sync after insert or update or delete on dpoints for row
                  execute function pgstrom.gpucache_sync_trigger();
=# alter table dpoints enable always trigger row_sync;
```

@ja:###GPUキャッシュのカスタマイズ
@en:###GPU Cache Customize

@ja{
GPUキャッシュの行トリガに引数として KEY=VALUE 形式のオプション文字列を与える事で、GPUキャッシュをカスタマイズする事ができます。
構文トリガの方ではありませんのでご注意ください。

複数のオプションを指定する場合は、カンマで区切って並べます。

例えば、以下のGPUキャッシュは、GPU0とGPU1（`gpumask=3`）にそれぞれ4GBの領域を確保して作成しています。
}
@en{
You can customize GPU Cache by specifying an optional string in the form of KEY=VALUE as an argument to GPU Cache line trigger. Please note that where you should specify is not to the syntax trigger.
To specify multiple options, separate them by commas.
The following SQL statement is an example of creating a GPU Cache with 4GB of area on each of GPU0 and GPU1 (`gpumask=3`).
}

```
=# create trigger row_sync after insert or update or delete on dpoints for row
   execute function pgstrom.gpucache_sync_trigger('gpumask=3,cache_size=4g');
```

@ja{
行トリガの引数に与える事のできるオプションは以下の通りです。

`gpumask=MASK` (default: 全てのGPU)
:   GPUキャッシュを確保する対象のGPUを、10進数のビットマスクで指定します。例えば、GPU0だけであれば`1`、GPU1だけであれば`2`、GPU0とGPU1であれば`3`を指定します。
:   複数のGPUを指定した場合、テーブルの各行はこれらのGPUに分散して保持されます。

`cache_size=SIZE` (default: 512m)
:   GPUごとに確保するGPUキャッシュの大きさを指定します。単位として、k、m、gを指定できます。最小値は64MBです。
:   PostgreSQLテーブルと同様に、GPUキャッシュでも可視性制御のためにコミット前の更新行や、更新/削除された古いバージョンの行を保持する必要があるため、ある程度の余裕を持って`cache_size`を指定する必要があります。
}

@en{
The options that can be given to the argument of the line trigger are shown below.

`gpumask=MASK` (default: all the GPUs)
:   Specify the target GPUs to allocate GPU Cache, as a bitmask in decimal. For example, `1` for GPU0 only, `2` for GPU1 only, and `3` for both of GPU0 and GPU1.
:   If multiple GPUs are specified, each row of the table is distributed to these GPUs.

`cache_size=SIZE` (default: 512m)
:   Specify the size of GPU Cache to be allocated for each GPU. You can use k, m and g as the unit. The minimum value is 64MB.
:   Just as with PostgreSQL tables, GPU Cache needs to retain updated rows prior to commit and the old version of updated/deleted rows for visibility control, so `cache_size` should be specified with some margin.
}

@ja:###GPUキャッシュのオプション
@en:###GPU Cache Options

@ja{
GPUキャッシュに関連して、以下のPostgreSQL設定パラメータが定義されています。
}
@en{
Below are GPU Cache related PostgreSQL configuration parameters.
}

@ja{
`pg_strom.enable_gpucache`　（default: on）
:   GPUキャッシュが利用可能である場合、検索/分析系のクエリでGPUキャッシュを使用するかどうかを制御します。
:   この値が off になっていると、GPUキャッシュが存在していてもこれを無視し、テーブルから都度データを読み出そうとします。
:   なお、本設定はトリガによるREDOログバッファへの追記には影響しません。
}
@en{
`pg_strom.enable_gpucache` (default: on)
:   This option controls whether search/analytical queries will use GPU Cache or not.
:   If this value is off, the data will be read from the table each time, ignoring GPU Cache even if it is available.
:   Note that this setting has no effect on REDO Log Buffer appending by triggers.
}
@ja:##運用
@en:##Operations

@ja:###GPUキャッシュの利用を確認する
@en:###Confirm GPU Cache usage

@ja{
GPUキャッシュの参照は透過的に行われます。ユーザはキャッシュの有無を意識する必要はなく、PG-Stromが自動的に判定して処理を切り替えます。

以下のクエリ実行計画は、GPUキャッシュの設定されたテーブル dpoints への参照を含むものです。「GPU-Cache」フィールドに、このテーブルのGPUキャッシュの基本的な情報が表示されており、このクエリでは dpoints テーブルを読み出すのではなく、GPUキャッシュを参照してクエリを実行する事がわかります。

なお、`cache-sz`に表示されているのはGPUごとのGPUキャッシュの大きさ、`gpumask`に表示されているのはGPUキャッシュを保持しているGPUのビットマスク（16進数）です。
}
@en{
GPU Cache is referred to transparently. The user does not need to be aware of the presence or absence of GPU Cache, and PG-Strom will automatically determine and switch the process.

The following is the query plan for a query that refers to the table "dpoints" which has GPU Cache set.
The "GPU-Cache" field shows the basic information about GPU Cache of this table. We can see that the query is executed with referring to GPU Cache and not the "dpoints" table.

Note that `cache-sz` shows the size of GPU Cache for each GPU, and `gpumask` shows the bitmask (in hexadecimal) of the GPUs that keep the GPU Cache.
}

```
=# explain select count(*) from dpoints where x < 50;
                                   QUERY PLAN
--------------------------------------------------------------------------------
 Aggregate  (cost=334.01..334.02 rows=1 width=8)
   ->  Custom Scan (GpuPreAgg) on dpoints  (cost=333.99..334.00 rows=1 width=8)
         GPU Projection: pgstrom.nrows()
         GPU Scan Quals: (x < '50'::double precision) [plan: 1000000 -> 497550]
         GPU Group Key:
         GPU-Cache: cache-sz: 1024MB, gpumask: 00000003
         Scan-Engine: GPU-Direct with 2 GPUs <0,1>
(7 rows)
```

@ja:###GPUキャッシュの状態を確認する
@en:###Check status of GPU Cache

@ja{
GPUキャッシュの現在の状態を確認するには`pgstrom.gpucache_info()`関数を使用します。
引数にテーブルを指定すると、そのテーブルのGPUキャッシュの状態をJSON形式で返します。GPUキャッシュが設定されていないテーブルの場合は NULL を返します。
引数を省略すると、全てのGPUキャッシュの状態と、その合計値をJSON形式で返します。
}
@en{
Use the `pgstrom.gpucache_info()` function to check the current state of GPU Cache.
If a table is given as argument, it returns the status of GPU Cache of the table in JSON format. It returns NULL if the table has no GPU Cache configured.
If the argument is omitted, it returns the status of all the GPU Caches and their total in JSON format.
}

```
=# select pgstrom.gpucache_info('dpoints');
{ "database_oid" : 190428, "table_oid" : 219029, "table_sig" : 2291764617,
  "table_name" : "dpoints", "gpu_mask" : "00000003", "cache_sz" : 1073741824,
  "phase" : "ready",
  "gpus" : [ { "gpu-id" : 0, "nitems" : 500432, "usage" : 36031104,
               "dead_nitems" : 0, "dead_space" : 0,
               "virtual_mem_sz" : 1073741824, "physical_mem_sz" : 147409352 },
             { "gpu-id" : 1, "nitems" : 499568, "usage" : 35968896,
               "dead_nitems" : 0, "dead_space" : 0,
               "virtual_mem_sz" : 1073741824, "physical_mem_sz" : 147340232 } ] }
```

@ja{
各フィールドの意味は以下の通りです。

- `database_oid`
    - GPUキャッシュを設定したテーブルの属するデータベースのOIDです。
- `table_oid`
    - GPUキャッシュを設定したテーブルのOIDです。必ずしも現在のデータベースとは限らない事に留意してください。
- `table_sig`
    - GPUキャッシュの一意性を示すハッシュ値です。例えば`ALTER TABLE`の前後などでこの値が変わる場合があります。
- `table_name`
    - GPUキャッシュを設定したテーブルの名前です。現在のデータベースに属するテーブルの場合のみ表示されます。
- `gpu_mask`
    - GPUキャッシュを保持しているGPUのビットマスク（16進数）です。
- `cache_sz`
    - GPUごとのGPUキャッシュの大きさ（バイト）です。
- `phase`
    - GPUキャッシュの状態で、以下のいずれかです。
        - `not_built` ... まだGPUキャッシュが構築されていない
        - `loading` ... 初期ロードの実行中
        - `ready` ... GPUキャッシュが利用可能
        - `corrupted` ... GPUキャッシュが破損しており、利用できない
- `gpus`
    - GPUごとのGPUキャッシュの状態です。`phase`が`corrupted`の場合は表示されません。
        - `gpu-id` ... GPUのデバイス番号
        - `nitems` ... GPUキャッシュ上の行数
        - `usage` ... GPUキャッシュ上の行が消費している領域の大きさ（バイト）
        - `dead_nitems` ... 更新/削除によって不要となった行の数
        - `dead_space` ... 更新/削除によって不要となった行が消費している領域の大きさ（バイト）
        - `virtual_mem_sz` ... GPUキャッシュとして予約された仮想的な領域の大きさ（バイト）
        - `physical_mem_sz` ... GPUキャッシュが実際に消費している物理的な領域の大きさ（バイト）

引数を省略した場合は、各テーブルのGPUキャッシュの状態が`caches`配列に格納され、併せてGPUキャッシュの数（`num_caches`）と、全GPUキャッシュの仮想的な領域の合計（`total_virtual_sz`）、物理的な領域の合計（`total_physical_sz`）が返されます。
さらに、REDOログの処理状況を示す以下の配列が含まれます。各配列の要素はGPUのデバイス番号の順に並んでおり、値はサーバ起動時からの累積の件数です。

- `num_logs_written`
    - PostgreSQLバックエンドがGPUキャッシュのワーカに送出したREDOログの件数です。
- `num_logs_fetched`
    - GPUキャッシュのワーカが受け取り、REDOログバッファに格納したREDOログの件数です。
- `num_logs_applied`
    - REDOログバッファからGPUキャッシュに適用されたREDOログの件数です。

GPUキャッシュを参照するクエリは、実行を開始した時点の`num_logs_written`の値までのREDOログをワーカが受け取るのを待ってから、REDOログバッファに滞留しているREDOログを適用し、GPUキャッシュを参照します。
そのため、`num_logs_fetched`や`num_logs_applied`が`num_logs_written`より小さい状態であっても、クエリの結果に影響はありません。
`num_logs_applied`は、REDOログバッファに滞留しているREDOログの分だけ`num_logs_fetched`より小さくなります。

なお、`gpus`に表示される統計情報は、GPUキャッシュのワーカが定期的に更新するものであり、必ずしも最新の値を反映しているとは限りません。
}
@en{
The meaning of each field is as follows:

- `database_oid`
    - The OID of the database to which the table with GPU Cache enabled exists.
- `table_oid`
    - The OID of the table with GPU Cache enabled. Note that the database this table exists in is not necessarily the database you are connected to.
- `table_sig`
    - A hash value indicating the uniqueness of GPU Cache. This value may change, for example, before and after executing `ALTER TABLE`.
- `table_name`
    - The name of the table with GPU Cache enabled. It is shown only if the table belongs to the current database.
- `gpu_mask`
    - The bitmask (in hexadecimal) of the GPUs that keep the GPU Cache.
- `cache_sz`
    - The size of GPU Cache for each GPU in bytes.
- `phase`
    - The phase of GPU Cache; one of the following.
        - `not_built` ... GPU Cache is not built yet
        - `loading` ... initial loading is in progress
        - `ready` ... GPU Cache is available
        - `corrupted` ... GPU Cache is corrupted and not available
- `gpus`
    - The status of GPU Cache for each GPU. It is not shown if `phase` is `corrupted`.
        - `gpu-id` ... device number of the GPU
        - `nitems` ... number of rows on the GPU Cache
        - `usage` ... size of the area consumed by the rows on the GPU Cache in bytes
        - `dead_nitems` ... number of rows that became unnecessary by update/delete
        - `dead_space` ... size of the area consumed by the rows that became unnecessary by update/delete in bytes
        - `virtual_mem_sz` ... size of the virtual area reserved for the GPU Cache in bytes
        - `physical_mem_sz` ... size of the physical area actually consumed by the GPU Cache in bytes

If the argument is omitted, the status of GPU Cache of each table is stored in the `caches` array, with the number of GPU Caches (`num_caches`), the total size of the virtual area (`total_virtual_sz`) and the total size of the physical area (`total_physical_sz`) of all the GPU Caches.
In addition, it contains the following arrays that show the progress of the REDO Logs. Each array has one element per GPU in the order of the device number, and each value is the cumulative number since the server started.

- `num_logs_written`
    - The number of REDO Logs sent by the PostgreSQL backends to the worker of GPU Cache.
- `num_logs_fetched`
    - The number of REDO Logs received by the worker of GPU Cache and stored in the REDO Log Buffer.
- `num_logs_applied`
    - The number of REDO Logs applied from the REDO Log Buffer to the GPU Cache.

A query that references GPU Cache first waits until the worker receives the REDO Logs up to the value of `num_logs_written` at the time the query started, then applies the REDO Logs pending in the REDO Log Buffer, and references the GPU Cache.
So, even if `num_logs_fetched` or `num_logs_applied` is smaller than `num_logs_written`, it does not affect the query results.
`num_logs_applied` is smaller than `num_logs_fetched` by the number of REDO Logs pending in the REDO Log Buffer.

Note that the statistics shown in `gpus` are updated periodically by the worker of GPU Cache, so they do not always reflect the latest values.
}

```
=# select pgstrom.gpucache_info();
{ "caches" : [{ "database_oid" : 16384, "table_oid" : 315358, "table_sig" : 3063501467,
                "table_name" : "dpoints", "gpu_mask" : "00000003", "cache_sz" : 536870912,
                "phase" : "ready",
                "gpus" : [ { "gpu-id" : 0, "nitems" : 565, "usage" : 40680,
                             "dead_nitems" : 0, "dead_space" : 0,
                             "virtual_mem_sz" : 536870912, "physical_mem_sz" : 53732928},
                           { "gpu-id" : 1, "nitems" : 535, "usage" : 38520,
                             "dead_nitems" : 0, "dead_space" : 0,
                             "virtual_mem_sz" : 536870912, "physical_mem_sz" : 53730528}]}],
  "num_caches" : 1, "total_virtual_sz" : 1073741824, "total_physical_sz" : 107463456,
  "num_logs_written" : [47153422, 2617198],
  "num_logs_fetched" : [47153422, 2617198],
  "num_logs_applied" : [47152850, 2617178] }
```

@ja:###コンパクション
@en:###Compaction

@ja{
UPDATEやDELETEによって不要となった古いバージョンの行は、トランザクションのコミット後もGPUキャッシュ上の領域を消費し続けます。
GPUキャッシュの空き領域が不足してREDOログを適用できなくなると、GPUキャッシュは自動的にコンパクション（不要な行を取り除き、領域を詰め直す処理）を実行します。

`pgstrom.gpucache_compaction(regclass)`関数を使用すると、指定したテーブルのGPUキャッシュに対して、明示的にコンパクションを要求する事ができます。
}
@en{
The old version of rows that became unnecessary by UPDATE or DELETE keep consuming the area on the GPU Cache even after the commit of the transaction.
When the free area of the GPU Cache becomes insufficient to apply the REDO Logs, the GPU Cache automatically runs compaction (a process to remove unnecessary rows and to pack the area).

The `pgstrom.gpucache_compaction(regclass)` function explicitly requests compaction of the GPU Cache of the specified table.
}

@ja:###GPUキャッシュの破損と復元
@en:###GPU Cache corruption and recovery

@ja{
GPUキャッシュに`cache_size`で指定した領域に収まらない行数を挿入しようとした場合など、
何らかの理由でGPUキャッシュにREDOログを適用できなかった場合、GPUキャッシュは破損（corrupted）状態に移行します。

一度GPUキャッシュが破損すると、これを手動で復旧するまでは、検索/分析系のクエリでGPUキャッシュを参照する事はなくなり、
また、テーブルの更新に際してもREDOログの記録を行わなくなります。
（運悪く、検索/分析系のクエリが実行を開始した後にGPUキャッシュが破損した場合、そのクエリはエラーを返す事があります。）

GPUバッファを破損状態から復元するのは `pgstrom.gpucache_recovery(regclass)` 関数です。
REDOログを適用できなかった原因を取り除いた上でこの関数を実行すると、再度、GPUキャッシュの初期ロードを行い、元の状態への
復旧を試みます。

例えば、`cache_size` で指定した領域に収まらない行数を挿入しようとした場合であれば、トリガの定義を変更して `cache_size` 設定を
拡大するか、テーブルから一部の行を削除した後で、`pgstrom.gpucache_recovery()`関数を実行するという事になります。
}
@en{
If and when REDO logs could not be applied on the GPU cache by some reasons, like insertion of more rows than the area specified by the `cache_size` configuration, GPU cache moves to the "corrupted" state.

Once GPU cache gets corrupted, search/analysis SQL does not reference the GPU cache, and table updates stops writing REDO log.
(If GPU cache gets corrupted after beginning of a search/analysis SQL unfortunately, this query may raise an error.)

The `pgstrom.gpucache_recovery(regclass)` function recovers the GPU cache from the corrupted state.
If you run this function after removal of the cause where REDO logs could not be applied, it runs initial-loading of the GPU cache again, then tries to recover the GPU cache.

For example, if GPU cache gets corrupted because you tried to insert more rows than the area specified by the `cache_size`, you reconfigure the trigger with expanded `cache_size` configuration or you delete a part of rows from the table, then runs `pgstrom.gpucache_recovery()` function.
}

@ja:##従来のバージョンからの変更点
@en:##Changes from the former versions

@ja{
PG-Strom v6.2のGPUキャッシュは、従来のバージョンから以下の点が変更されています。

- 1個のテーブルを複数のGPUにまたがってキャッシュできるようになりました。
- トリガのオプションは`gpumask`と`cache_size`の2つになりました。
    - `gpu_device_id`は、`gpumask`に置き換えられました。
    - `max_num_rows`は廃止され、GPUキャッシュの大きさは`cache_size`で指定するようになりました。
    - `redo_buffer_size`、`gpu_sync_interval`、`gpu_sync_threshold`は廃止されました。
- `pgstrom.gpucache_info`ビューは廃止され、JSON形式で状態を返す`pgstrom.gpucache_info()`関数に置き換えられました。
- `pgstrom.gpucache_apply_redo(regclass)`関数は、引数を取らない`pgstrom.gpucache_apply_redo()`関数に置き換えられました。
- 設定パラメータ`pg_strom.gpucache_auto_preload`は廃止されました。
- EXPLAINの出力は、`GPU Cache`フィールドから`GPU-Cache`フィールドに変更されました。
}
@en{
GPU Cache in PG-Strom v6.2 has the following changes from the former versions.

- A table can be cached across multiple GPUs.
- The options of the trigger are now `gpumask` and `cache_size`.
    - `gpu_device_id` is replaced by `gpumask`.
    - `max_num_rows` is removed, and the size of GPU Cache is specified by `cache_size`.
    - `redo_buffer_size`, `gpu_sync_interval` and `gpu_sync_threshold` are removed.
- `pgstrom.gpucache_info` view is removed, and replaced by `pgstrom.gpucache_info()` function that returns the status in JSON format.
- `pgstrom.gpucache_apply_redo(regclass)` function is replaced by `pgstrom.gpucache_apply_redo()` function that takes no arguments.
- The configuration parameter `pg_strom.gpucache_auto_preload` is removed.
- The EXPLAIN output is changed from `GPU Cache` field to `GPU-Cache` field.
}
