@ja:#PG-Strom v6.2リリース
@en:#PG-Strom v6.2 Release

<div style="text-align: right;">PG-Strom Development Team (21st-Dec-2026)</div>

@ja:##概要
@en:##Overview

@ja{
PG-Strom v6.2における主要な変更は点は以下の通りです。

- Parquet読み出しの高速化と、Parquet Cacheの対応
- 非対称なPartition-wise Join/Group-Byの再設計
- 包括的なlibarrow / libparquet への移行
- DPUサポート、PostGISサポートの削除
- 累積的なバグの修正
}

@en{
Major changes in PG-Strom v6.2 are as follows:

- Improved Parquet read performance and support for Parquet Cache
- Redesign of asymmetric Partition-wise Join/Group-By
- Comprehensive migration to libarrow / libparquet
- Removal of DPU support, and PostGIS support
- Cumulative bug fixes
}

@ja:##動作環境
@en:##Prerequisites

@ja{
- PostgreSQL v17以降
- CUDA Toolkit 13 以降
- CUDA ToolkitのサポートするLinuxディストリビューション
- Intel x86 64bit アーキテクチャ(x86_64)
- NVIDIA GPU CC 7.5 以降 (Turing以降)
}
@en{
- PostgreSQL v17 or later
- CUDA Toolkit 13 or later
- Linux distributions supported by CUDA Toolkit
- Intel x86 64bit architecture (x86_64)
- NVIDIA GPU CC 7.5 or later (Turing or newer)
}

@ja:##Parquet読み出しの高速化
@en:##Improved Parquet read performance

@ja{
クエリの実行時にParquetファイルを読み出す処理が高速化されました。

Parquetファイル末尾のメタデータを使い回す事でファイルアクセスの回数を減らし、
ファイル構造の解析に要する処理を軽量化しています。

v6.1の実装では、実行計画の作成時とParquetファイルの読み出し時に2回のメタデータ読み出しが必要であった上、Parquetファイルの読み出し時メタデータ解析は実質的には排他的に処理されていたため、この部分がParquetファイルの読み出しにおける主要なボトルネックの一つでした。

v6.2においては、実行計画の作成時に読み出したParquetファイルのメタデータをParquet読み出しモジュールと共有し、メタデータ読み出し回数を半減させているほか、複数ファイルのメタデータ解析を並列に行う事でParquetファイルの読み出し性能を改善しています。
}
@en{
PG-Strom v6.2 reads Parquet files faster during query execution.

Reusing metadata from the Parquet file footer reduces the number of file accesses and the work needed to parse the file structure.

In v6.1, PG-Strom read the metadata twice, once during query planning and again when reading the Parquet file during execution. At execution time, metadata parsing was effectively serialized, making it one of the main bottlenecks in reading Parquet files.

In v6.2, the Parquet reader reuses the metadata loaded during query planning, cutting the number of metadata reads in half. It can also parse metadata from multiple files in parallel, further improving Parquet read performance.
}

@ja{
## Parquet Cach

PG-Strom v6.2では、Parquetファイルの読み出しを高速化するため、新たにParquet Cache機能が追加されました。

Parquet Cacheは、Parquetファイル内の圧縮データを読み出し・解凍した後のデータを、高速ストレージ上にキャッシュするための専用キャッシュ機構です。Parquetファイルは一般に列単位で圧縮されているため、GPUで処理を行う前には、対象となるカラムデータを読み出し、圧縮を解除し、GPUで処理可能な形式へ展開する必要があります。Parquet Cacheは、この解凍後のデータをあらかじめ高速ストレージ上に保持しておくことで、以後の同一データへのアクセスにおいて、Parquetの読み出しおよび解凍処理のコストを削減します。

Parquet Cacheに格納されるデータは、Apache Arrowと同等のメモリ表現を持つ列指向データです。そのため、GPU-Direct SQL機構と組み合わせることで、NVME-SSDからGPUメモリへデータを直接転送し、CPUを介した余分なコピーや変換処理を抑制することができます。

この機能は、Parquetファイル本体をNFSやHDDなどの比較的低速なストレージに配置し、Parquet CacheをNVME-SSD（高速ストレージ）上に配置する構成で特に効果を発揮します。低速ストレージ上のParquetファイルを初回アクセス時に読み出し、必要なデータを解凍したうえで高速ストレージにキャッシュしておくことで、2回目以降のアクセスでは高速ストレージ上のキャッシュ済みデータを利用できます。

一般的なファイルシステムキャッシュや、ブロックデバイスレベルのNVMEキャッシュ機構とは異なり、Parquet CacheはParquetファイルの圧縮済みバイト列をそのままキャッシュするのではなく、圧縮データを解凍した後の、GPU処理に適した列指向データをキャッシュします。これにより、単にストレージI/Oを高速化するだけでなく、Parquet形式に固有の解凍処理やデータ展開処理を回避できる点が大きな特徴です。

また、Parquet Cacheへの書き込みは非同期かつO_DIRECTを使用して行われ、サーバのPage Cacheを経由しません。そのため、大規模なParquetデータを読み出してキャッシュを構築する場合でも、OSのPage Cacheを不要に消費したり、他のワークロードのキャッシュ効率を低下させたりすることを避けられます。これは、GPU-Direct SQLによってNVME-SSDからGPUメモリへ直接データを転送する構成では、CPU側のPage Cacheを介在させる利点はほとんどないためです。
Parquet Cacheは、このようなGPU直結型のデータ処理に適したキャッシュ機構として設計されています。
}

@en{
## Parquet Cache support

PG-Strom v6.2 introduces Parquet Cache to speed up reads from Parquet datasets.

Parquet Cache stores decompressed data on fast storage. Parquet column data is typically compressed, so before a GPU can process it, PG-Strom must read the required columns, decompress them, and decode them into a format the GPU can use. Parquet Cache retains the resulting data on fast storage, reducing the cost of reading and decompressing the same Parquet data on subsequent accesses.

Parquet Cache stores columnar data in the same memory layout used by Apache Arrow. With GPU-Direct SQL, PG-Strom can transfer the cached data directly from an NVMe SSD to GPU memory, minimizing CPU-mediated copies and format conversions.

This is particularly effective when the source Parquet files reside on relatively slow storage, such as NFS or HDDs, and Parquet Cache resides on an NVMe SSD. On the first access, PG-Strom reads the required data from the source files, decompresses it, and caches it on fast storage. Subsequent accesses can read the cached data from the NVMe SSD.

Conventional filesystem caches and block-level NVMe caches operate on the original file bytes. Parquet Cache stores decoded columnar data ready for GPU processing. A cache hit therefore speeds up storage I/O and avoids repeating Parquet-specific decompression and decoding.

PG-Strom writes to Parquet Cache asynchronously using `O_DIRECT`, bypassing the server's OS page cache for cache writes. This prevents cache writes for large Parquet datasets from consuming page cache capacity needed by other workloads. The OS page cache offers little benefit for reads that GPU-Direct SQL transfers directly from an NVMe SSD to GPU memory. Parquet Cache is designed for this direct storage-to-GPU data path.
}

![Parquet Cache benchmark](./img/release_6_2a.png)

@ja{
このグラフは、Star Schema Benchmark(SSBM)のlineorder表をheap形式/arrow形式/parquet形式で作成し、これをPG-Stromで実行した際の処理スループットと、実行中のI/O量をプロットしたものです。

最速はNVME-SSD上に無圧縮のarrow形式のデータを配置したものですが、比較的低速のストレージであるNFS区画にparquet形式のデータを配置した場合であっても、2回目以降のクエリ実行で大幅にパフォーマンスが改善し、arrow形式に近い性能値が出ている事が分かります。

I/O量を見てみると、負荷の傾向が似ているQ1_*, Q2_*, Q3_*, Q4_*の各クエリを実行するたびに、最初は低速のNFSから読み出しが発生しているものの、同時に読み出したデータよりも大きな書き込みがNVME-SSDに対して発生しています。これは解凍した圧縮データをNVME-SSDに書き戻している事を意味します。

そして、同じシリーズのクエリを2回目以降に実行する際は、大半のデータがNVME-SSDから、つまりParquet Cacheから読み出されていることがわかります。
}
@en{
The graph shows query throughput and I/O volume for PG-Strom runs on the Star Schema Benchmark (SSBM) `lineorder` table, stored in three formats: PostgreSQL heap, Arrow, and Parquet.

Uncompressed Arrow files on an NVMe SSD deliver the highest throughput. With Parquet files on a slower NFS volume, throughput improves substantially from the second query in each series onward, approaching that of Arrow on NVMe.

The I/O measurements show how Parquet Cache fills. Queries within each series (`Q1_*`, `Q2_*`, `Q3_*`, and `Q4_*`) have similar data access patterns. The first query in each series reads compressed data from NFS while writing a larger volume of data to the NVMe SSD. Those writes populate Parquet Cache with the decompressed data.

From the second query onward within each series, PG-Strom reads most of the data from Parquet Cache on the NVMe SSD.
}

@ja{
##非対称なPartition-wise Join/Group-Byの再設計

パーティション化されたテーブルと、非パーティションテーブルのGPU-JOINや、パーティション子要素に対するGPU-PreAggのプッシュダウンはPG-Strom v2.2で追加された機能です。
しかし、この実装アプローチには問題がありました。
一つは、パーティション子要素のそれぞれにGPU-JoinやGPU-PreAggをプッシュダウンし、最後にそれをAppendするという、実行計画の大きな改変を伴うアプローチではクエリオプティマイザの設計が非常に複雑化してしまい、ソフトウェア品質上の課題を抱えてしまう事になっていたこと。
もう一つは、GPU-Joinをパーティション子要素にプッシュダウンした場合、それと結合すべき非パーティションテーブルはGPU-Joinのそれぞれに対して読み出され、またJOINに使うハッシュ表はパーティションの数だけGPUメモリ上にロードされリソースを圧迫する事になりました。
以下の古いバージョンにおける実行計画を見てください。
}
@en{
##Redesign of asymmetric Partition-wise Join/Group-By

PG-Strom v2.2 introduced GPU-Join between partitioned and non-partitioned tables, along with the ability to push GPU-PreAgg down to individual partitions.

The original implementation pushed GPU-Join and GPU-PreAgg down to each partition and combined the results with an Append node. This substantial rewrite of the execution plan made the query optimizer more complex and harder to maintain.

Pushing GPU-Join down to each partition also meant that each join scanned the non-partitioned table separately. A separate copy of the join hash table was loaded into GPU memory for each partition, increasing GPU memory usage.

The following execution plan shows how an earlier version handled such a query.
}

```
# EXPLAIN SELECT cat,count(*),avg(ax)
            FROM pt NATURAL JOIN t1
           WHERE ymd > '2017-01-01'::date
           GROUP BY cat;
                                   QUERY PLAN
--------------------------------------------------------------------------------
 HashAggregate  (cost=196410.07..196412.57 rows=200 width=48)
   Group Key: pt_2017.cat
   ->  Gather  (cost=66085.69..196389.07 rows=1200 width=72)
         Workers Planned: 2
         ->  Parallel Append  (cost=65085.69..195269.07 rows=600 width=72)
               ->  Parallel Custom Scan (GpuPreAgg)  (cost=65085.69..65089.69 rows=200 width=72)
                     Reduction: Local
                     Combined GpuJoin: enabled
                     ->  Parallel Custom Scan (GpuJoin) on pt_2017  (cost=32296.64..74474.20 rows=1050772 width=40)
                           Outer Scan: pt_2017  (cost=28540.80..66891.11 rows=1050772 width=36)
                           Outer Scan Filter: (ymd > '2017-01-01'::date)
                           Depth 1: GpuHashJoin  (nrows 1050772...2521854)
                                    HashKeys: pt_2017.aid
                                    JoinQuals: (pt_2017.aid = t1.aid)
                                    KDS-Hash (size: 10.78MB)
                           ->  Seq Scan on t1  (cost=0.00..1935.00 rows=100000 width=12)
               ->  Parallel Custom Scan (GpuPreAgg)  (cost=65078.35..65082.35 rows=200 width=72)
                     Reduction: Local
                     Combined GpuJoin: enabled
                     ->  Parallel Custom Scan (GpuJoin) on pt_2018  (cost=32296.65..74465.75 rows=1050649 width=40)
                           Outer Scan: pt_2018  (cost=28540.81..66883.43 rows=1050649 width=36)
                           Outer Scan Filter: (ymd > '2017-01-01'::date)
                           Depth 1: GpuHashJoin  (nrows 1050649...2521557)
                                    HashKeys: pt_2018.aid
                                    JoinQuals: (pt_2018.aid = t1.aid)
                                    KDS-Hash (size: 10.78MB)
                           ->  Seq Scan on t1  (cost=0.00..1935.00 rows=100000 width=12)
               ->  Parallel Custom Scan (GpuPreAgg)  (cost=65093.03..65097.03 rows=200 width=72)
                     Reduction: Local
                     Combined GpuJoin: enabled
                     ->  Parallel Custom Scan (GpuJoin) on pt_2019  (cost=32296.65..74482.64 rows=1050896 width=40)
                           Outer Scan: pt_2019  (cost=28540.80..66898.79 rows=1050896 width=36)
                           Outer Scan Filter: (ymd > '2017-01-01'::date)
                           Depth 1: GpuHashJoin  (nrows 1050896...2522151)
                                    HashKeys: pt_2019.aid
                                    JoinQuals: (pt_2019.aid = t1.aid)
                                    KDS-Hash (size: 10.78MB)
                           ->  Seq Scan on t1  (cost=0.00..1935.00 rows=100000 width=12)
(38 rows)
```

@ja{
パーティションテーブルと非パーティションテーブルのJOINは、非パーティションテーブルをそれぞれパーティション子テーブルとのJOINに書き換えられ、さらにパーティション毎に部分集計を行った結果、それを最後に集約するような実行計画が生成されています。

一方、同等のJOINおよびGROUP BYを含むクエリをv6.2において実行した場合、生成される実行計画は以下の通りです。
}
@en{
The plan rewrites the join as a series of joins between each partition and the non-partitioned table. Each partition produces partial aggregates, and a final aggregation combines those results.

In v6.2, a query with the same JOIN and GROUP BY pattern produces the following execution plan.
}
```
=# EXPLAIN SELECT c_nation, count(*), avg(lo_revenue)
             FROM lineorder,customer
            WHERE c_custkey = lo_custkey
              AND lo_orderdate > 19950601
            GROUP BY c_nation;
                                           QUERY PLAN
-------------------------------------------------------------------------------------------------
 Gather  (cost=36585.58..36588.76 rows=25 width=56)
   Workers Planned: 2
   ->  Parallel Custom Scan (GpuPreAgg) on lineorder  (cost=35585.58..35585.76 rows=25 width=56)
         GPU Projection: pgstrom.nrows(), pgstrom.pavg((lo_revenue)::bigint), c_nation
         scan0: lineorder_p1995 [plan: 913927 -> 533399]
         scan1: lineorder_p1996 [plan: 915491 -> 915403]
         scan2: lineorder_p1997 [plan: 910019 -> 909930]
         scan3: lineorder_p1998 [plan: 535027 -> 534977]
         GPU Scan Quals: (lo_orderdate > 19950601) [plan: 3274464 -> 2893709]
         GPU Join Quals [1]: (c_custkey = lo_custkey) [plan: 2893709 -> 1205712]
         GPU Outer Hash [1]: lo_custkey
         GPU Inner Hash [1]: c_custkey
         GPU Group Key: c_nation
         Scan-Engine: GPU-Direct with 2 GPUs <0,1>
         ->  Parallel Seq Scan on customer  (cost=0.00..687.47 rows=17647 width=20)
(15 rows)
```
@ja{
パーティションテーブルを分解するのではなく、パーティションテーブルのスキャンそのものに複数のパーティション子テーブルのスキャンが含まれるようになっています。

この改善によって実行計画の作成処理が大幅にシンプルになり、バグの発生が大きく減少したほか、JOINで結合するInner側のテーブル（ここではCustomer表）の読み出しおよびGPUへのハッシュ表のロードが1回で済むようになり、処理時間の改善に寄与しています。
}
@en{
A single scan node for the partitioned table now scans multiple individual partitions.

This design substantially simplifies query planning and reduces planner bugs. The query also scans the inner table (`customer` in this example) and loads the join hash table onto the GPUs just once for all partitions, reducing execution time.
}

@ja:##その他の修正
@en:##Other changes

@ja{
**包括的なlibarrow / libparquet への移行**

以下のコマンド、モジュールが新たにlibarrow/libparquetを使用するよう書き換えられました。これにより従来の独自実装によるArrowの実装は全て置き換えられました。

- fluent-plugin-arrow-file
- vcf2arrow
}
@en{
**Comprehensive migration to libarrow / libparquet**

The following commands and modules have been rewritten to use libarrow/libparquet. As a result, all previous custom Arrow implementations have been replaced.

- fluent-plugin-arrow-file
- vcf2arrow
}

@ja{
**GPU-Cacheの再設計**

主に可変長データの扱いのために実装が複雑化し、不具合が頻発していたGPU-Cacheを再設計しました。
内部データ構造としてPostgreSQLの行形式を、行IDとしてPostgreSQLのctidをそのまま利用し、更新ログバッファをテーブル単位からGPU単位に変更するなどの設計変更を行い、マルチGPUに対応するとともに、安定性を向上させました。
}
@en{
**GPU-Cache redesign**

GPU-Cache has been redesigned to address recurring bugs caused by implementation complexity, particularly in the handling of variable-length data.

GPU-Cache now stores data in PostgreSQL's native row format, uses PostgreSQL's `ctid` directly as the row identifier, and maintains update log buffers per GPU. These changes enable multi-GPU operation and improve stability.
}

@ja{
**利用頻度の低い機能の削除**

DPUサポート、PostGISサポート、およびパーティション数がGPU数を越える場合のPinned Inner Buffer機構は削除されました。
これらの機能は、実際にはほとんど利用されていないにも関わらず、実装に必要以上の複雑さをもたらし、ソフトウェア品質上の課題となっていました。
（加えてDPUサポートに関しては、対応するSmart-SSD製品を販売していた会社がなくなってしまいました）
}
@en{
**Removal of rarely used features**

DPU support, PostGIS support, and the Pinned Inner Buffer mechanism used when the number of partitions exceeds the number of GPUs have been removed.

These features were rarely used in practice, yet they added disproportionate implementation complexity and had become a burden on maintaining software quality.

(In the case of DPU support, the vendor of the corresponding Smart-SSD products has discontinued its business.)
}

@ja{
**pg2arrowの新オプション**

pg2arrowに`--param`オプションを追加しました。これはSQLコマンド中の`@(NAME)`を置き換えるもので、シェルスクリプトで機械的にテーブルをダンプする際に便利です。
}
@en{
**pg2arrow new option**

The `--param` option has been added to pg2arrow. This option replaces `@(NAME)` placeholders in SQL commands, which is useful when mechanically dumping tables from shell scripts.
}
@ja{
**IN句、CASE ... WHEN句の性能改善**

`expr IN (con1, con2, ...)`や`CASE expr WHEN con1 THEN val1 WHEN con2 THEN val2 ... END`のように、式表現と定数値を比較する演算子の処理が、内部的にはハッシュ表を使うように再設計されました。
}
@en{
**Improved performance for IN and CASE ... WHEN expressions**

PG-Strom now uses hash tables internally to evaluate expressions that compare a value against a set of constants, such as `expr IN (con1, con2, ...)` and `CASE expr WHEN con1 THEN val1 WHEN con2 THEN val2 ... END`.
}
@ja{
**Arrow_Fdwが存在しない列をマッピングする方法を変更**

従来はarrow_fdwがマッピングしたarrowやparquetファイルに対応する列が存在しないとエラーになっていました。
v6.2以降には表オプション`on_missing_fields`と列オプション`on_missing_field`が追加され、列が存在しない時の挙動を指定できるようになりました。デフォルトは`null`となり、不存在列をマッピングした外部テーブルの列はNULL値で埋められます。
}
@en{
**Changes to how arrow_fdw handles missing fields**

In earlier releases, `arrow_fdw` raised an error if a mapped Arrow or Parquet file lacked a field corresponding to a foreign table column.

Starting with v6.2, the `on_missing_fields` table option and the `on_missing_field` column option control how `arrow_fdw` handles missing fields. The default is `null`, which fills the corresponding foreign table column with `NULL` values.
}

@ja:##累積的なバグの修正
@en:##Cumulative bug fixes

- [#1120] improved device hash function for int/float as width independent
- [#1121] SELECT INTO direct didn't return error even if disk was full
- [#1102] bugfix: last row in window rank() function filtering
- [#1077] gpu-cache: ensure all update logs written before GPU-Task was issued have been applied.
- [#1059] bugfix: memcpy() in __Fetch() incorrectly optimized by nvcc, then it leads CUDA_ERROR_MISALIGNED_ADDRESS
- [#1079] bugfix: SELECT INTO Direct wrote pages without checksum
- [#1094] gpucache: updates in sub-transaction not aborted are not committed.
- [#1080] gpucache: wrong buffer handling when long tuples are trasfered via pipe
- [#1085] gpucache: pgstrom.gpucache_apply_redo() is now synchronous
- [#1087] gpucache: missed DROP DATABASE event handler for GPU-Cache cleanup
- [#1081] gpucache: inject NULL instead of dropped columns.
- [#1076] bugfix: cache_size of gpucache_sync_trigger() wrapped around on the unit shift
- [#1083] bugfix: missing value of varlena column made KDS header length unaligned
- [#1092] fix min(X), max(X) SQL-function declarations for int16/int32/int64
- [#1077] bugfix: execCpuFallbackBaseTuple didn't extract system attribute correctly.
- [#1084] wrong operator at network <<, <<=, >>, and >>=
- [#1086] gpucache: mark as corrupted when GPU memory allocation failed
- [#1076] gpucache: add check for 'cache_size' parameter
- [#1074] bugfix: gpucache_info() returned invalid JSON for virtual_mem_sz/physical_mem_sz
- [#1088] bugfix: gpucache_compaction() didn't kick the maintenance worker
- [#1073] bugfix: __gpuCacheMaintenanceStatsUpdate() referenced invalid buffer
- [#1072] bugfix: wrong GPU-index calculation if gpumask=2 of GPU-Cache
- [#1070] bugfix: gpucache_apply_redo() didn't apply pending redo logs (#1070)
- [#1069] bugfix: FETCH cursor didn't restart the second execution.
- [#1065] pgstrom.gpucache_info() returned wrong JSON string
- [#1064] bugfix: GPU-Cache overflow didn't mark the cache as corrupted
- [#1063] bugfix: GpuCache used wrond hash divider
- [#1060] gpucache: allows to distribute GPU-Cache multiple GPUs correctly.
- [#1052] fix: add support of PostgreSQL v19 Eager Aggregation case
- [#1053] Fix PostgreSQL 19 timezone layout
- [#1032] pg_strom.parquet_cache_size is now restricted to less than 16TB
- [#1026] add special case for apply_scanjoin_target_to_paths
- [#1022] bugfix: expressions including CaseTestExpr was unintentionally replaced by pseudo-constant
- [#1021] bugfix: BRIN based scan generated wrong result set in parallel mode
- [#1019] fix compilation issue for PG16
- [#1013] bugfix: Segfault on pgstromBrinIndexExecReset() with NestedLoop
- [#1012] adjust EXPLAIN output for partitioned relation
- [#1011] bugfix: custom_metadata embedded in parquet/arrow schema definition
- [#1009] allows to build without pkgconf (auto switch to pkg-config)
- [#1007] bugfix: using BRIN index with to_timestamp(const value) makes infinite loop
- [#1006] bugfix: ShutdownDSM() may be called before execution end
- [#996] GPU architecture list is updated to the current available models
- [#993] Fix a minor error about to the formatting of relid
- [#991] connection workers should be terminated before DSM release
- [#990] fluentd: ts_column and tag_column properties are not assigned correctly.
- [#984] arrow_fdw: multiple virtual columns with 'virtual_metadata_split' shows only last metadata
- [#xxx] bugfix: gpusort used pgstrom_stair_sum_uint64 incorrectly
- [#xxx] gpusort: negative limit_tuples caused senseless plan
- [#xxx] GpuSort + Limit without GpuJoin reference NULL pointer
- [#xxx] parquetReadArrowTable() didn't consider ARROW_ALIGN to calculate buffer length
- [#xxx] arrow2csv: print IP address if field contains 'pg_type' = 'inet' metadata
- [#xxx] bugfix: arrow_fdw stats_hint with VAR in (...) operator didn't work correctly
- [#xxx] wrong definition of host_mlocation
- [#xxx] bugfix: pickup_outer_referenced() didn't expect expressions in the qub-queries
- [#xxx] bugfix: readArrowFileInfo didn't close the file
- [#xxx] bugfix: allvisfrac of arrow_fdw table may have NaN
- [#xxx] bugfix: EXPLAIN on parquet may reference NULL DSM
- [#xxx] bugfix: parquet cache skip block-write
- [#xxx] bugfix: parquet cache wrongly flushed the block buffer
