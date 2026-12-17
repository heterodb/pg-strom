# Parquet Cache

@ja{
本章ではParquet形式ファイルの読出しを高速化するための独自機能であるParquetキャッシュについて説明します。
}
@en{
This chapter describes Parquet Cache, a PG-Strom feature that accelerates reads from Parquet files.
}

@ja:##概要
@en:##Overview

@ja{
Arrow_Fdw外部テーブルにParquetファイルをマッピングし、これを読み出す場合、パフォーマンスを左右するのは、主に①ストレージからの読み出し速度と②圧縮データを解凍する速度です。

①と②のどちらが支配的であるかシステム構成によって左右されますが、リモートのParquetファイルをネットワーク経由で読み出す場合（クラウド環境では比較的一般的な）などストレージ速度が不十分である場合には①が、ストレージが十分に高速である場合には②が支配項となりがちです。

Parquet Cacheは、ローカルのNVME-SSDをParquetファイルのキャッシュとして利用し、圧縮データを解凍した状態でNVME-SSDに保存します。解凍した状態のParquetデータはArrow形式と同一で何か特別な前処理は必要ありませんので、GPU-Direct StorageによってNVME-SSDからGPUへダイレクト転送が可能です。

こうした工夫により、①ストレージ速度に伴うボトルネックと②圧縮データの解凍(CPU)に伴うボトルネックの両方を解決します。
}
@en{
When an Arrow_Fdw foreign table is backed by Parquet files, read performance depends primarily on the time spent reading data from storage and the time spent decompressing it.

Which factor dominates depends on the system configuration. Storage I/O tends to be the bottleneck when read throughput is limited, as when reading remote Parquet files over a network, a common setup in cloud environments. When storage is fast enough, decompression tends to dominate.

Parquet Cache stores decompressed Parquet data on a local NVMe SSD. The cached data uses the Apache Arrow memory layout and requires no additional preprocessing, so GPU-Direct Storage can transfer it directly from the NVMe SSD to GPU memory.

This approach addresses both bottlenecks by serving repeat reads from fast local storage and eliminating repeated CPU decompression.
}

@ja:##アーキテクチャ
@en:##Architecture

@ja{
PG-Stromは、クエリが読み出したParquetファイルの **Row Group内の列（Field）単位** でキャッシュします。元ファイルはデバイス番号、inode番号、最終更新時刻（`mtime`）、inode変更時刻（`ctime`）、ファイルサイズで識別します。これらの属性が変わると、変更前のキャッシュエントリはヒットしません。

たとえば、あるRow Groupの列Bと列Cがキャッシュ済みの状態で、次のクエリが列A〜Cを参照すると、列Bと列Cはキャッシュから取得し、列Aだけを元のParquetファイルから読み出して展開します。この仕組みにより、SQL文や検索条件が異なるクエリ間でも、同じRow Groupの同じ列を参照すればキャッシュを再利用できます。
実装上の制約により、LISTやSTRUCTなどのネストした列は、元のParquetファイルから読み出します。
}
@en{
PG-Strom caches the data read by a query **one column (field) at a time within each Parquet row group**. It identifies the source file by its device number, inode number, modification time (`mtime`), inode change time (`ctime`), and file size. If any of these attributes changes, lookups no longer match the earlier cache entries.

For example, suppose columns B and C of a row group are already cached. If the next query references columns A through C, PG-Strom retrieves B and C from the cache and reads and decodes only column A from the source Parquet file. Queries can therefore reuse cached data whenever they reference the same columns in the same row group, even if their SQL statements or filter conditions differ.
The current implementation reads nested columns such as LIST and STRUCT from the source Parquet file.
}

@ja{
### 読み出しと書き込み

| 必要な列のキャッシュ状態 | GPUスキャン時の処理 |
| --- | --- |
| 全列がミス | CPU側で元のParquetファイルから必要な列を読み出して伸長・デコードし、GPU処理用の列バッファを作ります。キャッシュ可能な列は非同期書き込みに回します。 |
| 一部の列がヒット | ヒットした列はキャッシュからGPUへ読み込みます。残りの列は元のParquetファイルから読み出して展開し、GPU上で両方の列データを組み合わせます。 |
| 全列がヒット | 必要な列データをキャッシュからGPUへ読み込みます。元ファイルの列データの読み出しと伸長・デコードを省略します。 |

キャッシュファイルには、Apache Arrowのメモリレイアウトに沿った無圧縮の列バッファを固定長ブロックに分けて格納します。GPU-Direct SQLを利用できる構成では、NVMe SSDからGPUメモリへ列バッファを直接転送できます。VFS経由でキャッシュを読み出す場合も、元ファイルの列データの読み出しと伸長・デコードは省略できます。元ファイルのオープンや属性・メタデータの参照は、キャッシュヒット時にも発生し得ます。

キャッシュへの書き込みはワーカースレッドが `O_DIRECT` を使って非同期に行います。キャッシュ書き込みはOSのページキャッシュを経由しません。書き込み要求が上限に達した場合や空きブロックを確保できない場合は、その列のキャッシュ登録を見送ります。
}
@en{
### Reads and writes

| Cache status of required columns | GPU scan behavior |
| --- | --- |
| No columns hit | The CPU reads, decompresses, and decodes the required columns from the source Parquet file and builds column buffers for GPU processing. PG-Strom queues eligible columns for asynchronous cache writes. |
| Some columns hit | PG-Strom loads cached columns into GPU memory. It reads and decodes the remaining columns from the source Parquet file and combines the two sets of columns on the GPU. |
| All columns hit | PG-Strom loads all required columns from the cache into GPU memory, skipping the reads, decompression, and decoding of those columns from the source file. |

The cache file stores uncompressed column buffers in the Apache Arrow memory layout, split into fixed-size blocks. On systems that support GPU-Direct SQL, PG-Strom can transfer these buffers directly from the NVMe SSD to GPU memory. Reads through the virtual file system (VFS) also avoid reading, decompressing, and decoding the cached columns from the source file. PG-Strom may still open the source file or inspect its attributes or metadata on a cache hit.

Worker threads write to the cache asynchronously using `O_DIRECT`, bypassing the operating system's page cache. If the number of outstanding write requests reaches its limit or no free blocks are available, PG-Strom skips caching that column.
}

@ja{
### キャッシュの管理

キャッシュの索引とブロックの割り当て情報は、PostgreSQLインスタンスの共有メモリに保持します。空きが少なくなると、最終参照時刻とヒット回数を考慮したLRUで、使用中のエントリや最近参照されたエントリを保護しながらブロックを回収します。PostgreSQLを再起動すると管理情報が初期化され、キャッシュは空の状態から再構築されます。
}
@en{
### Cache management

PG-Strom keeps the cache index and block allocation metadata in the PostgreSQL instance's shared memory. When free blocks run low, it reclaims blocks using a least recently used (LRU) policy that accounts for both the time of the last access and the number of cache hits. This policy protects entries that are in use or were accessed recently. Restarting PostgreSQL resets the metadata, and the cache is rebuilt from an empty state.
}

@ja:##設定
@en:##Configuration

@ja{
### キャッシュファイルを設定する

PG-StromをロードするPostgreSQLサーバで、ローカルNVMe SSD上にキャッシュ用ディレクトリを用意します。PostgreSQLの実行ユーザーにディレクトリへの書き込み権限を付与し、`O_DIRECT` に対応するファイルシステムを使用してください。ディレクトリは先に作成し、キャッシュファイルにはインスタンス専用のパスを指定します。

`postgresql.conf` に以下を追加して、PostgreSQLを再起動します。
}
@en{
### Configure the cache file

On the PostgreSQL server that loads PG-Strom, create a cache directory on a local NVMe SSD. Use a file system that supports `O_DIRECT` and grant the operating system user that runs PostgreSQL write access to the directory. Create the directory before starting PostgreSQL and use a cache file path dedicated to that instance.

Add the following settings to `postgresql.conf` and restart PostgreSQL.
}

```
pg_strom.parquet_cache_path = '/mnt/nvme/pgstrom/pgstrom_parquet.cache'
pg_strom.parquet_cache_size = '160GB'
```

@ja{
`pg_strom.parquet_cache_path` を設定すると、起動時に指定パスのファイルが開かれ、設定したサイズに調整されます。起動ログに `Parquet cache file [...]` が出力されます。パスが未設定の場合、Parquet Cacheは無効です。キャッシュサイズは、繰り返し参照するRow Groupと列の**展開後**のサイズを基準に見積もります。キャッシュにはブロック単位の割り当てに伴う余白が生じるため、空き容量にも余裕を持たせてください。

| パラメータ | 既定値 | 用途 |
| --- | --- | --- |
| `pg_strom.parquet_cache_path` | 未設定 | キャッシュファイルのパス。1インスタンスにつき1ファイル。 |
| `pg_strom.parquet_cache_size` | `160GB` | キャッシュファイルのサイズ。設定範囲は `32GB`〜`16TB`。 |
| `pg_strom.parquet_cache_unitsz` | `2MB` | 固定長ブロックのサイズ。`1MB`〜`256MB`の範囲で2のべき乗を指定。キャッシュサイズはブロックサイズの1,000倍を超える必要があります。 |
| `pg_strom.parquet_cache_target_usage` | `98` | 空きブロックを先行して回収する際の、ブロック使用率の目標値（%）。 |
| `pg_strom.parquet_cache_max_async_write` | `80` | キュー待ちと実行中を合わせた非同期書き込み要求数の上限。 |

回収アルゴリズムの実験的なパラメータとして、`pg_strom.parquet_cache_eviction_min_seconds`（既定値600秒）、`pg_strom.parquet_cache_eviction_max_seconds`（7,200秒）、`pg_strom.parquet_cache_eviction_bonus`（2.0）が用意されています。前二者は回収候補とする最終参照時刻のしきい値の範囲を、後者はヒット回数に応じた回収判定の補正量を調整します。これらを含め、`pg_strom.parquet_cache_*` の変更はPostgreSQLの再起動時に反映されます。
}
@en{
When `pg_strom.parquet_cache_path` is set, PG-Strom opens the cache file at the specified path at startup and resizes it to the configured size. The startup log includes a `Parquet cache file [...]` message. Parquet Cache is disabled when the path is unset. Size the cache based on the **decoded size** of the columns and row groups you access repeatedly. Allow for unused space within allocated blocks and leave enough free space on the volume.

| Parameter | Default | Description |
| --- | --- | --- |
| `pg_strom.parquet_cache_path` | Unset | Path to the cache file. Each PostgreSQL instance uses one cache file. |
| `pg_strom.parquet_cache_size` | `160GB` | Size of the cache file. The supported range is `32GB` to `16TB`. |
| `pg_strom.parquet_cache_unitsz` | `2MB` | Size of a fixed-size allocation block. Specify a power of two between `1MB` and `256MB`. The cache size must exceed 1,000 times the block size. |
| `pg_strom.parquet_cache_target_usage` | `98` | Target percentage of blocks in use when proactively reclaiming blocks. |
| `pg_strom.parquet_cache_max_async_write` | `80` | Maximum number of asynchronous write requests, including requests queued or in progress. |

The eviction algorithm has three experimental parameters. `pg_strom.parquet_cache_eviction_min_seconds` (default 600 seconds) and `pg_strom.parquet_cache_eviction_max_seconds` (default 7,200 seconds) set the range for the time-since-last-access threshold used to identify eviction candidates. `pg_strom.parquet_cache_eviction_bonus` (default 2.0) controls how strongly the hit count affects eviction decisions. Changes to all `pg_strom.parquet_cache_*` settings take effect when PostgreSQL restarts.
}

@ja{
### 外部テーブルで利用する

Arrow_FdwにマップしたParquet外部テーブルに、既定でParquet Cacheが適用されます。例として、NFS上のSSBMデータを `public.lineorder_pq` にマップします。

```sql
IMPORT FOREIGN SCHEMA lineorder_pq
  FROM SERVER arrow_fdw INTO public
  OPTIONS (file '/mnt/nfs/ssbm/lineorder.parquet');
```

外部テーブルオプション `parquet_cache` を省略すると、セッション設定 `arrow_fdw.parquet_cache_enabled`（既定値 `on`）に従います。テーブルに `parquet_cache 'on'` または `parquet_cache 'off'` を指定すると、セッション設定よりテーブル設定が優先されます。次の例では、このテーブルでのキャッシュ利用を無効にします。

```sql
ALTER FOREIGN TABLE public.lineorder_pq
  OPTIONS (ADD parquet_cache 'off');
```
}
@en{
### Use Parquet Cache with foreign tables

Parquet Cache is enabled by default for Arrow_Fdw foreign tables backed by Parquet files. The following example maps SSBM data stored on NFS to `public.lineorder_pq`.

```sql
IMPORT FOREIGN SCHEMA lineorder_pq
  FROM SERVER arrow_fdw INTO public
  OPTIONS (file '/mnt/nfs/ssbm/lineorder.parquet');
```

If you omit the `parquet_cache` foreign table option, the table follows the session setting `arrow_fdw.parquet_cache_enabled`, which defaults to `on`. An explicit table option of `parquet_cache 'on'` or `parquet_cache 'off'` takes precedence over the session setting. The following example disables caching for this table.

```sql
ALTER FOREIGN TABLE public.lineorder_pq
  OPTIONS (ADD parquet_cache 'off');
```
}

@ja:##効果
@en:##Advantages

@ja{
Star Schema Benchmark（SSBM）のファクト表 `lineorder` をPostgreSQLのヒープ、Arrow、Parquetの各形式で用意し、PG-Stromで処理したときのスループットとI/O量を比較したものが以下のグラフとなります。ParquetファイルはNFS上に、Parquet Cacheと無圧縮ArrowファイルはGPUサーバ側のNVMe SSD上に配置して、Parquetファイルに対するクエリは２回繰り返しました。
}
@en{
The graph below compares query throughput and I/O volume when PG-Strom processes the Star Schema Benchmark (SSBM) fact table `lineorder` in PostgreSQL heap, Arrow, and Parquet formats. The Parquet files were stored on NFS, while the Parquet Cache and the uncompressed Arrow files were stored on NVMe SSDs on the GPU server. The Parquet queries were run twice.
}

![Parquet Cache Benchmark Results](./img/parquet_cache_bench.png)

@ja{
各系列（`Q1_*`〜`Q4_*`）の最初のクエリは、NFS区画からParquetファイルを読み出すと同時に、NVME-SSD上への書き込みI/Oが発生しています。当然、圧縮されたデータを解凍する必要があるために、SQLの実行パフォーマンスはNVME-SSDに配置したArrowに比べ大きく劣っています。

しかし、同じ系列の後続クエリや、２回目の実行においては、先行クエリと参照列が重なり、大半の列データをローカルNVME-SSD上のキャッシュから読み出しています。キャッシュが温まると、NFS上のParquetファイルを対象とするクエリであってもローカルNVME-SSD上のArrowに近いスループットを得られました。
}
@en{
The first query in each series (`Q1_*` through `Q4_*`) reads the Parquet data from NFS and writes the decoded column data to the local NVMe SSD. Decompressing the Parquet data adds CPU work, so first-query throughput is substantially lower than with Arrow files on the NVMe SSD.

Later queries in the same series and queries in the second run reuse columns accessed by earlier queries, so PG-Strom reads most of the column data from the local NVMe cache. Once the cache is warm, queries against Parquet files on NFS achieve throughput close to that of queries against Arrow files on the local NVMe SSD.
}

@ja:### 効果が出やすいワークロード
@en:### The workloads well fit

@ja{
Parquetファイルをリモートストレージや低速ディスクに置き、同じ期間・同じ列に対して検索や集計を繰り返すワークロードでは、ストレージI/OとCPUによる解凍の両方を削減できます。たとえば、長期保存したIoTログに対し、同じセンサー列を使って時間帯や集計条件を変えながら分析するケースです。

初回だけの走査や、クエリごとに参照する列・Row Groupが大きく入れ替わる処理では、キャッシュ構築のI/Oに対して再利用の機会が少なくなります。また、ファイルやRow Groupの読み飛ばしで元から読み出し量が少ない場合や、JOIN・集計そのものが処理時間の大半を占める場合は、キャッシュヒットによるクエリ全体の短縮幅も小さくなります。
}
@en{
Parquet Cache is most effective when Parquet files reside on remote storage or slower disks and queries repeatedly scan or aggregate the same columns over the same time range. In these workloads, the cache reduces both I/O to the source storage and CPU work for decompression. One example is analyzing archived IoT logs by varying the time windows or aggregation criteria while querying the same sensor columns.

One-off scans and workloads that access substantially different columns or row groups on each query offer little opportunity to reuse cached data after paying the I/O cost of populating the cache. The overall reduction in query time is also smaller when file or row group pruning already keeps reads small, or when joins and aggregations account for most of the execution time.
}
