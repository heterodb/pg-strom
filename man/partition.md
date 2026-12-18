@ja:#パーティション
@en:#Partitioning

@ja{
本章では、PostgreSQLの宣言的パーティショニングとPG-Stromを組み合わせて、SCAN、JOIN、GROUP BYをGPUで実行する方法を説明します。
}
@en{
This chapter describes how to combine PostgreSQL declarative partitioning with PG-Strom to run scans, joins, and grouping operations using GPUs.
}

@ja:##概要
@en:##Overview

@ja{
PostgreSQLのパーティショニングは、論理的に一つのテーブルを複数の物理テーブルに分割する機能です。検索条件とパーティション境界から対象外と判断できる子テーブルは、パーティションプルーニングによってスキャン対象から除外されます。ヒープのリーフパーティションを異なるストレージに配置してI/Oを分散することもできます。範囲、リスト、ハッシュによる分割方法については、[PostgreSQL文書のテーブルのパーティショニング](https://www.postgresql.jp/document/current/html/ddl-partitioning.html)を参照してください。

次の図は、日付列 `ymd` をキーに年単位で分割した例です。図の構成で `WHERE ymd > DATE '2016-07-01'` を指定すると、2014年と2015年のパーティションを除外できます。2016年のパーティションには条件を満たす可能性のある行が含まれるので、スキャン時に行を絞り込みます。
}
@en{
PostgreSQL partitioning splits one logical table into multiple physical tables. Partition pruning skips child tables whose partition bounds rule out a match for the query predicate. You can also place heap leaf partitions on different storage devices to distribute I/O. See [Table Partitioning in the PostgreSQL documentation](https://www.postgresql.org/docs/current/ddl-partitioning.html) for details on range, list, and hash partitioning.

The diagram shows a table partitioned by year on the date column `ymd`. In this example, `WHERE ymd > DATE '2016-07-01'` allows PostgreSQL to prune the 2014 and 2015 partitions. The 2016 partition may contain matching rows, so the scan applies the predicate to rows from that partition.
}

![Partitioning Overview](./img/partition-overview.png)

@ja:##パーティション表のGPUスキャンとJOIN
@en:##GPU scans and joins on partitioned tables

@ja{
PG-Stromは、パーティション化された親テーブルのスキャンを


、実行計画作成時のプルーニング後に残った子パーティションを、親テーブル上の一つのGPUスキャンパスにまとめます。多段に分割したテーブルでは下位のリーフまでたどります。プランナは、これを利用した `GpuScan`、`GpuJoin`、`GpuPreAgg` を候補に加え、実行コストを比較して計画を選びます。

パーティション表がJOINの外側入力（outer、ハッシュ結合ではプローブ側）、非パーティション表が内側入力（inner、ハッシュ結合ではビルド側）になる場合、一つのGPUノードが外側のパーティションを横断してJOINを実行できます。この構成を**非対称のパーティションワイズJOIN**と呼びます。結合キーとパーティションキーは別々に指定できます。たとえば日付で分割した売上明細を、顧客IDで顧客マスタと結合できます。

選択されたGPUノードは、内側のサブプランから受け取ったデータをJOIN用のバッファに用意し、すべての外側パーティションで再利用します。ハッシュ結合では、JOIN用ハッシュ表の構築・GPUへのロードをパーティションごとに繰り返す必要がなくなります。対象のスキャン、JOIN、集計をまとめられる場合は、`GpuPreAgg` が一つのノードで実行します。スキャン結果をホスト側の `Append` に渡さずにGPU上でJOINと集計へ進めるため、中間結果の転送も抑えられます。最終集約などの上位ノードは、クエリと並列実行の構成に応じて付くことがあります。

PostgreSQL標準の `enable_partitionwise_join` は、分割方法が対応する二つのパーティション表について、対応するパーティション同士を結合するための設定です。PG-Stromの非対称JOINは独自の設定で制御します。
}
@en{
PG-Strom combines the leaf partitions remaining after plan-time pruning into one GPU scan path on the partitioned parent. For multilevel partitioning, it traverses the partition tree down to the leaves. The planner compares the costs of the available plans, including eligible `GpuScan`, `GpuJoin`, and `GpuPreAgg` paths built on that scan.

When a partitioned table is the outer input (the probe side of a hash join) and a non-partitioned table is the inner input (the build side), a single GPU node can join across all selected partitions. This is an **asymmetric partitionwise join**. The join key can differ from the partition key. For example, sales records partitioned by date can join a customer table on customer ID.

The GPU node prepares a join buffer from the inner subplan and reuses it across the outer partitions. For a hash join, this avoids rebuilding and loading the hash table onto the GPUs for each partition. When the scan, join, and aggregation can run together, a single `GpuPreAgg` node executes them. This keeps intermediate results on the GPU through the join and aggregation, avoiding a round trip through a host-side `Append`. Depending on the query and its parallel execution plan, PostgreSQL may still add upper nodes such as a final aggregation.

PostgreSQL's `enable_partitionwise_join` setting controls joins between matching partitions of two compatibly partitioned tables. PG-Strom controls asymmetric joins through its own settings.
}

@ja:##実行計画の例
@en:##Example execution plan

@ja{
次の例では、Star Schema Benchmark（SSBM）の `lineorder` を注文日 `lo_orderdate` で年単位に分割し、非パーティション表の `customer` と顧客キーで結合します。注文日は `YYYYMMDD` 形式の整数です。JOINの結果を顧客の国別に集計します。以下はv6.2のリリースノートに掲載された実行計画です。
}
@en{
This Star Schema Benchmark (SSBM) example partitions `lineorder` by order year and joins it to the non-partitioned `customer` table on the customer key. The partition key is `lo_orderdate`, an integer in `YYYYMMDD` format. The query groups the joined rows by customer nation. The plan below is from the v6.2 release notes.
}

```
EXPLAIN
SELECT c_nation, count(*), avg(lo_revenue)
  FROM lineorder, customer
 WHERE c_custkey = lo_custkey
   AND lo_orderdate > 19950601
 GROUP BY c_nation;
```

```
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
- `scan0`〜`scan3` は、親テーブル上の一つの `GpuPreAgg` がスキャンするリーフパーティションです。1994年以前はプルーニングで除外され、1995年分は `GPU Scan Quals` の日付条件でさらに行を絞り込みます。
- `GPU Join Quals [1]` と `GPU Outer Hash [1]`、`GPU Inner Hash [1]` はGPU上で実行するハッシュ結合を示します。内側入力の `customer` のサブプランは一つで、4つのパーティションがJOIN用のハッシュ表を共有します。
- `GPU Group Key` はGPU側の集計キーです。JOINした明細はこのノード内で集計されます。
- `[plan: ...]` は推定値です。実測値が必要なときは `EXPLAIN (ANALYZE)` を使います。
}
@en{
- `scan0` through `scan3` list the leaf partitions scanned by the single `GpuPreAgg` node on the parent. Partition pruning eliminates 1994 and earlier partitions. `GPU Scan Quals` applies the date predicate to filter rows from the 1995 partition.
- `GPU Join Quals [1]`, `GPU Outer Hash [1]`, and `GPU Inner Hash [1]` describe the GPU hash join. There is one inner subplan for `customer`, and all four partitions use the same join hash table.
- `GPU Group Key` shows the grouping key used on the GPU. The node aggregates the joined rows before returning its results.
- The `[plan: ...]` values are planner estimates. Use `EXPLAIN (ANALYZE)` to see actual execution statistics.
}

@ja:##設定と運用
@en:##Configuration and operation

@ja{
以下の設定はセッション単位で変更できます。いずれも既定値は `on` で、対応するGPUパスを実行計画の候補に加えることを許可します。実際に採用するかどうかはデータ型、演算式、統計情報、推定コストなどに依存します。
}
@en{
You can change the following settings for the current session. Both default to `on`, allowing the corresponding GPU paths to be considered. The planner's choice depends on factors such as data types, expressions, statistics, and estimated costs.
}

@ja{
| パラメータ | 既定値 | 制御する処理 |
| --- | --- | --- |
| `pg_strom.enable_partitionwise_gpujoin` | `on` | パーティション表を外側から走査するGPUパスに、JOINを組み込むことを許可します。 |
| `pg_strom.enable_partitionwise_gpupreagg` | `on` | パーティション表のGPUスキャン、またはそれを外側入力とするGPU JOINに、GPU集計を組み込むことを許可します。 |

前節のクエリで集計の組み込みを切り分けるには、`pg_strom.enable_partitionwise_gpupreagg` だけを `off` にして `EXPLAIN` を比較します。JOINの組み込みを切り分けるには、集計の設定を戻した上で `pg_strom.enable_partitionwise_gpujoin` を `off` にします。どちらを無効にしても、パーティション表の `GpuScan` は候補に残ります。JOINや集計をPostgreSQL側で処理する計画など、その時点で利用可能な候補からプランナが選びます。
}
@en{
| Parameter | Default | What it controls |
| --- | --- | --- |
| `pg_strom.enable_partitionwise_gpujoin` | `on` | Allows a GPU path that scans a partitioned table as its outer input to incorporate a join. |
| `pg_strom.enable_partitionwise_gpupreagg` | `on` | Allows GPU aggregation to run as part of a scan of a partitioned table or a GPU join with that scan as its outer input. |

To isolate aggregation in the preceding example, set only `pg_strom.enable_partitionwise_gpupreagg` to `off` and compare the `EXPLAIN` output. To isolate join processing, restore the aggregation setting before setting `pg_strom.enable_partitionwise_gpujoin` to `off`. Disabling either setting still allows `GpuScan` on the partitioned table. The planner chooses from the remaining paths, which may include joins or aggregation performed by PostgreSQL.
}

@ja:###ストレージ配置とGPU-Direct SQL
@en:###Storage placement and GPU-Direct SQL

@ja{
ヒープのリーフパーティションはテーブルスペースを使って異なるストレージに配置できます。Arrow_Fdwのリーフパーティションは、外部テーブルにマップしたArrowまたはParquetファイルの配置で読み出し元が決まります。I/Oを分散する場合は、実際に同じクエリで走査されるリーフパーティションの配置を基準にします。

複数GPUの構成では、PG-Stromは各リーフの読み出しに適したGPUの候補を集め、GPUノードの実行に使います。GPU-Direct SQLの利用状況は、`EXPLAIN (ANALYZE)` の `Scan-Engine` と、直接読み出したブロック数を示す `direct` の値で確認できます。対応ストレージと設定の詳細は、[GPU-Direct SQL](./ssd2gpu.md)を参照してください。
}
@en{
Use tablespaces to place heap leaf partitions on different storage devices. For Arrow_Fdw leaf partitions, the location of the mapped Arrow or Parquet files determines where reads go. To distribute I/O, consider the placement of the leaf partitions that a query scans together.

On a multi-GPU system, PG-Strom combines the GPUs identified as suitable for reading each leaf into a set of candidates for the GPU node. In `EXPLAIN (ANALYZE)`, check `Scan-Engine` and its `direct` counter, which reports the number of blocks read through the direct path. See [GPU-Direct SQL](./ssd2gpu.md) for supported storage and configuration details.
}

@ja:##適用条件
@en:##Limitations

@ja{
- プルーニング後に残るすべてのリーフが、PostgreSQLのヒープまたはArrow_Fdw外部テーブルである必要があります。ヒープ、Arrow、Parquetのリーフを同じ親の下に混在させることができます。
- 各親子関係で、親列に対応する子列の物理列番号が一致する必要があります。既存テーブルを `ATTACH PARTITION` で取り込む場合は、列の定義順にも注意してください。対象リーフの形式や列配置が条件を満たさない場合、親テーブル上の一体型GPUスキャンは候補になりません。
- 一体型のGPUノードが走査するリーフの一覧は、プランニング時に決まります。実行時に初めて分かるパラメータ値を使う場合は、`EXPLAIN (ANALYZE) EXECUTE` などで実際のスキャン対象を確認してください。
- GPU上で評価できないスキャン条件が残ると、そのスキャンをJOINや集計と一体化できません。また、結合条件や集計関数の対応状況によって、GPUで処理できる範囲が変わります。
}
@en{
- Every leaf remaining after pruning must be a PostgreSQL heap or an Arrow_Fdw foreign table. A single parent can contain a mix of heap, Arrow, and Parquet leaves.
- At each parent-child relationship, corresponding columns must have the same physical attribute numbers. Check the column order when attaching an existing table with `ATTACH PARTITION`. An unsupported leaf type or an incompatible column layout prevents the planner from considering a single GPU scan on the parent.
- The leaf list for a single GPU node is determined at plan time. If parameter values become available only at execution time, use a command such as `EXPLAIN (ANALYZE) EXECUTE` to check which partitions the plan actually scans.
- A scan with a predicate that must be evaluated on the host cannot be fused with the join or aggregation. The supported join predicates and aggregate functions also determine which operations can run on the GPU.
}






@ja:#パーティション
@en:#Partitioning

@ja{
本章ではPostgreSQLのパーティショニング機能とPG-Stromを併用する方法について説明します。
なお、本章の内容は**PostgreSQL v11以降**でPG-Stromを使用する場合にのみ有効です。

PostgreSQLのパーティション機能について、詳しくは[PostgreSQL文書：テーブルのパーティショニング](https://www.postgresql.jp/document/current/html/ddl-partitioning.html)を参照してください。
}
@en{
This chapter introduces the way to use PG-Strom and the partitioning feature of PostgreSQL.
Note that this chapter is only valid when PG-Strom works on **PostgreSQL v11 or later**.

Also see [PostgreSQL Document: Table Partitioning](https://www.postgresql.org/docs/current/static/ddl-partitioning.html) for more details of the partitioning feature of PostgreSQL.
}

@ja:##概要
@en:##Overview

@ja{
PostgreSQL v10においてパーティショニング機能がサポートされました。
これは、論理的には一個の大きなテーブルであるものを物理的により小さなテーブルに分割して格納する仕組みで、検索条件より明らかにスキャンの必要がないパーティション子テーブルをスキップしたり、ストレージを物理的に分散させる事でより広いI/O帯域を確保するなどの利点があります。

PostgreSQL v10では範囲パーティショニング、リストパーティショニングの2種類がサポートされ、さらにPostgreSQL v11ではハッシュパーティショニングに加え、パーティション同士のJOINがサポートされています。
}
@en{
PostgreSQL v10 newly support table partitioning.
This mechanism splits one logically large table into physically small pieces. It is valuable because it can skip partitioned child tables which is obviously unnecessary to scan from the search qualification, and it can offer broader I/O bandwidth by physically distributed storage and so on.

PostgreSQL v10 supports two kinds of them: range-partitioning and list-partitioning. Then, PostgreSQL v11 newly supports hash-partitioning and partition-wise JOINs.
}

@ja{
以下の図は、日付型（DATE型）のキー値を用いた範囲パーティショニングを示しています。
キー値`2018-05-30`を持つレコードは、パーティション子テーブル`tbl_2018`に振り分けられ、同様に、キー値`2014-03-21`を持つレコードは、パーティション子テーブル`tbl_2014`に振り分けられる・・・といった具合です。

パーティション化されたテーブルをスキャンする時、例えば`WHERE ymd > '2016-07-01'::date`という条件句が付加されていると、`tbl_2014`および`tbl_2015`に該当するレコードが存在しない事は自明ですので、PostgreSQLのオプティマイザは`tbl_2016`、`tbl_2017`、`tbl_2018`だけをスキャンし、その結果を結合する**Append**ノードを挟む事で、あたかも単一のテーブルからレコードを読み出したかのように振舞う実行計画を作成します。
}
@en{
The diagram below shows a range-partitioning configuration with `date`-type key values.
A record which has `2018-05-30` as key is distributed to the partition child table `tbl_2018`, in the same way, a record which has `2014-03-21` is distributed to the partition child table `tbl_2014`, and so on.

In case when scan qualifier `WHERE ymd > '2016-07-01'::date` is added on scan of the partitioned table for example, it is obvious that `tbl_2014` and `tbl_2015` contains no records to match, therefore, PostgreSQL' optimizer constructs query execution plan which runs on only `tbl_2016`, `tbl_2017` and `tbl_2018` then merges their results by **Append** node. It shall perform as if records are read from one logical table.
}

![Partitioning Overview](./img/partition-overview.png)

@ja{
PostgreSQLのパーティショニングとPG-Stromを併用する場合、まず、スキャンが必要であるとオプティマイザが判断したパーティション子テーブルのスキャンに対し、個々に実行コストを推定した上で**GpuScan**が選択される事があります。この場合、**GpuScan**の実行結果を**Append**ノードで束ねる事になります。
}

@en{
When PG-Strom is used with table partitioning of PostgreSQL together, its optimizer may choose **GpuScan** to scan the individual partition child tables to be scanned, in the result of cost estimation. In this case, **Append** node merges the results of **GpuScan**.
}

@ja{
ただ、パーティションテーブルのスキャンに続き、JOINやGROUP BYなどPG-Stromで高速化が可能な処理を実行する場合には、最適化の観点から検討が必要です。

例えば、パーティション化されていないテーブルをスキャンして別のテーブルとJOINし、GROUP BYによる集計結果を出力する場合、条件が揃えば、各ステップ間のデータ交換はGPUデバイスメモリ上で行う事ができます。これはGPUとCPUの間のデータ移動を最小化するという観点から、最もPG-Stromが得意とするワークロードです。

一方、パーティション化されたテーブルに対して同様の処理を行う場合、テーブルのスキャンとJOINやGROUP BYの間に**Append**処理が挟まってしまうのが課題です。この実行計画の下では、GpuScanが処理したデータを一度ホストシステムへ転送し、**Append**処理を行った上で、その後のGpuJoinやGpuPreAgg処理を行うために再びデータをGPUへ転送する事になります。これは決して効率の良い処理ではありません。
}

@en{
On the other hands, if query runs JOIN or GROUP BY, which can be accelerated by PG-Strom, next to the scan on partitioned table, it needs consideration from the standpoint of performance optimization.

For example, in case when query scans non-partitioned table then runs JOIN with other tables and GROUP BY, under some conditions, it can handle step-step data exchange on GPU device memory. It is an optimal workload for PG-Strom due to minimized data exchange between GPU and CPU.

In case when query runs corresponding workload on the partitioned table, it is problematic that **Append** node is injected into between the child tables scan and JOIN/GROUP BY. Under the query execution plan, the result of GpuScan must be written back to the host system, then **Append** merges them and send back the data to GPU to run the following GpuJoin and GpuPreAgg. It is never efficient query execution.
}

@ja{
このようなCPU-GPU間のデータのピンポンを避けるため、PG-Stromは可能な限りJOINやGROUP BYを**Append**よりも先に実行できるようプッシュダウンを試みます。

プッシュダウンが成功れば、データ交換を効率化できるだけでなく、特にGROUP BY処理によって行数を大幅に削減する事が可能となるため、**Append**処理を実行するホストシステムの負荷を顕著に減らす事になります。
}

@{
To avoid the data ping-pong between CPU and GPU, PG-Strom tries to push down execution of JOIN and GROUP BY prior to **Append** as possible as they can.

Once push-down gets successful, it is not only efficient data exchange, but it can also reduce load of the host system which runs **Append** because GROUP BY usually reduces the number of rows dramatically.
}

![Partitioning Optimization](./img/partition-optimize.png)

@ja{
以下の例は、日付型（date型）のフィールド`ymd`をキーとして年単位でパーティション子テーブルを設定している`pt`に対して、JOINとGROUP BYを含むクエリを投入した時の実行計画です。

検索条件により2016年以前のデータを含むパーティション子テーブルのスキャンは自明に排除され、さらに`pt_2017`、`pt_2018`、`pt_2019`各テーブルのJOINとGROUP BY処理が一体となって**Append**の前に実行されている事が分かります。
}

@en{
The example below shows a query execution plan to the query which includes JOIN and GROUP BY towards the partitioned table `pt` by the key field `ymd` of `date` type; per year distribution.

Due to the scan qualification, it omits scan on the partition child tables for 2016 or prior, in addition, a combined JOIN and GROUP BY on the `pt_2017`, `pt_2018` and `pt_2019` shall be executed prior to the **Append**.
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

@ja:##設定と運用
@en:##Configuration and Operation

@ja{
以下のGUCパラメータにより、PG-StromはJOINやGROUP BYのパーティション子テーブルへのプッシュダウンを制御します。

|パラメータ名                   |型    |初期値|説明       |
|:------------------------------|:----:|:----:|:----------|
|`pg_strom.enable_partitionwise_gpujoin`|`bool`|`on`|GpuJoinを各パーティションの要素へプッシュダウンするかどうかを制御する。PostgreSQL v10以降でのみ対応。|
|`pg_strom.enable_partitionwise_gpupreagg`|`bool`|`on`|GpuPreAggを各パーティションの要素へプッシュダウンするかどうかを制御する。PostgreSQL v10以降でのみ対応。|
}

@en{
By the GUC parameters below, PG-Strom enables/disables the push-down of JOIN/GROUP BY under the partition child tables.

|Parameter                      |Type  |Default|Description|
|:------------------------------|:----:|:----:|:----------|
|`pg_strom.enable_partitionwise_gpujoin`|`bool`|`on`|Enables/disables whether GpuJoin is pushed down to the partition children. Available only PostgreSQL v10 or later.|
|`pg_strom.enable_partitionwise_gpupreagg`|`bool`|`on`|Enables/disables whether GpuPreAgg is pushed down to the partition children. Available only PostgreSQL v10 or later.|
}

@ja{
これらパラメータの初期値は`on`ですが、これを`off`にした場合、プッシュダウン処理は行われません。

EXPLAINコマンドで前節のクエリの実行計画を表示したところ、実行計画は以下のように変化しています。
パーティション子テーブルのスキャンには**GpuScan**が使用されていますが、その処理結果は一度ホストシステムに返され、**Append**によって結合された後、再び**GpuJoin**を処理するためにGPUへと転送されます。
}
@en{
Default of the parameters are `on`. Once set to `off`, push-down is disabled.

The query execution plan is changed as follows, by EXPLAIN command for the query above section.
It uses **GpuScan** to scan the partition child tables, however, their results are once written back to the host system, then merged by **Append** and moved to GPU again to process **GpuJoin**.
}
```
postgres=# set pg_strom.enable_partitionwise_gpujoin = off;
SET
postgres=# set pg_strom.enable_partitionwise_gpupreagg = off;
SET
postgres=# EXPLAIN SELECT cat,count(*),avg(ax) FROM pt NATURAL JOIN t1 WHERE ymd > '2017-01-01'::date group by cat;
                                                           QUERY PLAN
--------------------------------------------------------------------------------------------------------------------------------
 Finalize GroupAggregate  (cost=341392.92..341399.42 rows=200 width=48)
   Group Key: pt.cat
   ->  Sort  (cost=341392.92..341393.92 rows=400 width=72)
         Sort Key: pt.cat
         ->  Gather  (cost=341333.63..341375.63 rows=400 width=72)
               Workers Planned: 2
               ->  Partial HashAggregate  (cost=340333.63..340335.63 rows=200 width=72)
                     Group Key: pt.cat
                     ->  Parallel Custom Scan (GpuJoin)  (cost=283591.92..283591.92 rows=7565562 width=40)
                           Depth 1: GpuHashJoin  (nrows 3152318...7565562)
                                    HashKeys: pt.aid
                                    JoinQuals: (pt.aid = t1.aid)
                                    KDS-Hash (size: 10.78MB)
                           ->  Append  (cost=28540.80..200673.34 rows=3152318 width=36)
                                 ->  Parallel Custom Scan (GpuScan) on pt_2017  (cost=28540.80..66891.11 rows=1050772 width=36)
                                       GPU Filter: (ymd > '2017-01-01'::date)
                                 ->  Parallel Custom Scan (GpuScan) on pt_2018  (cost=28540.81..66883.43 rows=1050649 width=36)
                                       GPU Filter: (ymd > '2017-01-01'::date)
                                 ->  Parallel Custom Scan (GpuScan) on pt_2019  (cost=28540.80..66898.79 rows=1050896 width=36)
                                       GPU Filter: (ymd > '2017-01-01'::date)
                           ->  Seq Scan on t1  (cost=0.00..1935.00 rows=100000 width=12)
(21 rows)
```

@ja:###SSDとGPUの配置に関する考慮
@en:###Consideration for SSD/GPU location

@ja{
PostgreSQLのパーティショニングとSSD-to-GPUダイレクトSQL実行を併用する場合、各パーティション子テーブルがデータブロックを保存するNVMe-SSDストレージの物理的な配置には特に注意が必要です。

<!--
あとで書く。SSDの近傍GPUに自動的に近づく機能を実装してから。
-->
}


@ja:##制限事項
@en:##Limitations

@ja{
**実験的機能**

GpuJoinとGpuPreAggのパーティション子テーブルへのプッシュダウンは、現時点では実験的な機能であり、予期せぬ不具合やクラッシュを引き起こす可能性があります。
その場合は`pg_strom.enable_partitionwise_gpujoin`や`pg_strom.enable_partitionwise_gpupreagg`を用いて当該機能を無効化すると共に、[PG-Strom Issues](https://github.com/heterodb/pg-strom/issues)へ障害レポートをお願いします。
}

@en{
**Experimental Feature**

It is an experimental feature to push down GpuJoin and GpuPreAgg to the partitioned child tables, so it may lead unexpected behavior or system crash. In such case, disable the feature using `pg_strom.enable_partitionwise_gpujoin` or `pg_strom.enable_partitionwise_gpupreagg`. And report your case to [PG-Strom Issues](https://github.com/heterodb/pg-strom/issues).
}
