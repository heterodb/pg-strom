@ja:#SQLオブジェクト
@en:#SQL Objects
@ja{
本章ではPG-Stromが独自に提供するSQLオブジェクトについて説明します。
}
@en{
This chapter introduces SQL objects additionally provided by PG-Strom.
}

@ja:##システム情報
@en:##System Information

`pgstrom.device_info` @ja{システムビュー} @en{System View}
@ja{
: PG-Strom用にインストールされたGPUデバイスのプロパティを表示します。
: このビューのスキーマ定義は以下の通りです。
}
@en{
: It shows properties of GPU devices installed for PG-Strom.
: Below is schema definition of the view.
}

|name      |type   |description                                       |
|:---------|:------|:-------------------------------------------------|
|gpu_id    |`int`  |@ja{GPUデバイス番号} @en{GPU device number}       |
|att_name  |`text` |@ja{デバイス属性名} @en{Attribute name}           |
|att_value |`text` |@ja{デバイス属性値} @en{Attribute value}          |
|att_desc  |`text` |@ja{デバイス属性の説明} @en{Attribute description}|

@ja{
GPUデバイスのプロパティは非常に数が多く、またCUDAドライバのバージョンによっても対応しているプロパティの数はまちまちです。
そのため、`pgstrom.device_info`システムビューでは、GPUデバイス番号(`gpu_id`)と、デバイス属性名(`att_name`)によって対象となるプロパティを特定します。

以下は`pgstrom.device_info`システムビューの出力例です。
}
@en{
There are various kind of GPU device properties, but depending on the CUDA driver version where system is running.
So, `pgstrom.device_info` system view identifies the target property by GPU device identifier (`gpu_id`) and attribute name (`att_name`).

Below is an example of `pgstrom.device_info` system view.
}


```
postgres=# select * from pgstrom.gpu_device_info limit 10;
 gpu_id |       att_name        |                att_value                 |              att_desc
--------+-----------------------+------------------------------------------+-------------------------------------
      0 | DEV_NAME              | NVIDIA A100-PCIE-40GB                    | GPU Device Name
      0 | DEV_ID                | 0                                        | GPU Device ID
      0 | DEV_UUID              | GPU-13943bfd-5b30-38f5-0473-78979c134606 | GPU Device UUID
      0 | DEV_TOTAL_MEMSZ       | 39.39GB                                  | GPU Total RAM Size
      0 | DEV_BAR1_MEMSZ        | 64.00GB                                  | GPU PCI Bar1 Size
      0 | NUMA_NODE_ID          | -1                                       | GPU NUMA Node Id
      0 | MAX_THREADS_PER_BLOCK | 1024                                     | Maximum number of threads per block
      0 | MAX_BLOCK_DIM_X       | 1024                                     | Maximum block dimension X
      0 | MAX_BLOCK_DIM_Y       | 1024                                     | Maximum block dimension Y
      0 | MAX_BLOCK_DIM_Z       | 64                                       | Maximum block dimension Z
(10 rows)
```

@ja:##Arrow_Fdw
@en:##Arrow_Fdw

`fdw_handler pgstrom.arrow_fdw_handler()`
@ja:: Arrow_FdwのFDWハンドラ関数です。通常、ユーザがこの関数を使用する必要はありません。
@en:: FDW handler function of Arrow_Fdw. Usually, users don't need to invoke this function.

`void pgstrom.arrow_fdw_validator(text[], oid)`
@ja:: Arrow_FdwのFDWオプション検証用関数です。通常、ユーザがこの関数を使用する必要はありません。
@en:: FDW options validation function of Arrow_Fdw. Usually, users don't need to invoke this function.

`event_trigger pgstrom.arrow_fdw_precheck_schema()`
@ja:: Arrowファイルのスキーマ定義をチェックするためのイベントトリガ関数です。通常、ユーザがこの関数を使用する必要はありません。
@en:: Event trigger function to validate schema definition of Arrow files. Usually, users don't need to invoke this function.

`text pgstrom.arrow_fdw_check_pattern(text, text)`
@ja:: 第一引数で与えたファイル名が、第二引数で与えたパターンにマッチするかどうかを検査します。Arrow_Fdwの`pattern`オプションを用いる場合に、ワイルドカードがどのように働くのかを検査するのに便利です。
@en:: Checks whether the file name given in the first argument matches the pattern given in the second argument. This is useful for checking how wildcards work when using the `pattern` option of Arrow_Fdw.

```
=# select pgstrom.arrow_fdw_check_pattern('data_202408_tokyo.data', 'data_@{ymd}_${region}.data');
          arrow_fdw_check_pattern
-------------------------------------------
 true {@[ymd]=[202408], $[region]=[tokyo]}
(1 row)
```
@ja{
上記の例では、ファイル名`data_202408_tokyo.data`に対して、パターン`'data_@{ymd}_${region}.data'`のうち、ワイルドカード`@{ymd}`に相当する部分が`202408`にマッチし、`${region}`に相当する部分が`tokyo`にマッチしています。
}
@en{
In the above example, for the file name `data_202408_tokyo.data`, the part of the pattern `'data_@{ymd}_${region}.data'` that corresponds to the wildcard `@{ymd}` matches `202408`, and the part that corresponds to `${region}` matches `tokyo`.
}

`record pgstrom.arrow_fdw_metadata_info(regclass)`
@ja:: Arrowファイルに埋め込まれているメタデータ（CustomMetadata）を表示します。
@en:: Displays the metadata (CustomMetadata) embedded in the supplied Arrow file.

```
postgres=# select relid, filename, field, key, substring(value, 0, 64) from pgstrom.arrow_fdw_metadata_info('f_lineorder');
    relid    |              filename               |    field     |     key     |                            substring
-------------+-------------------------------------+--------------+-------------+-----------------------------------------------------------------
 f_lineorder | /opt/arrow/f_lineorder_sorted.arrow |              | sql_command | select * from v_lineorder order by lo_orderdate
 f_lineorder | /opt/arrow/f_lineorder_sorted.arrow | lo_orderdate | min_values  | 19920101,19920102,19920103,19920104,19920105,19920107,19920108,
 f_lineorder | /opt/arrow/f_lineorder_sorted.arrow | lo_orderdate | max_values  | 19920102,19920103,19920104,19920105,19920107,19920108,19920109,
(3 rows)
```
@ja{
上記の例では、Arrow_Fdw管理下の外部テーブルである`f_lineorder`に埋め込まれているメタデータ（CustomMetadata）を、それぞれKEY=VALUE形式で出力しています。
スキーマに埋め込まれたメタデータは`field`列がNULLとなっています。そうでなければ列名が表示され、この場合、`sql_command`メタデータがスキーマに埋め込まれ、また、`min_values`および`max_values`が`lo_orderdate`列に埋め込まれている事がわかります。
}
@en{
In the above example, the metadata (CustomMetadata) embedded in the `f_lineorder` foreign table managed by Arrow_Fdw is output in KEY=VALUE form.

Metadata embedded in the schema has the `field` column set to NULL. Otherwise, the column name is displayed. In this case, you can see that the `sql_command` metadata is embedded in the schema, and the `min_values` and `max_values` are embedded in the `lo_orderdate` column.
}

`json pgstrom.arrow_fdw_metadata_stats()`
@ja:: Arrow_Fdwのメタデータキャッシュの統計情報を表示します
@en:: Displays the statistics of the Arrow_Fdw metadata-cache

@ja{
Arrow_Fdwは何らかの形で一度参照したArrowファイルのメタデータ（スキーマ定義やデータ配置など）を共有メモリ上に記憶しており、次回以降にArrow_Fdw外部テーブルを参照する際の応答性を改善する事ができます。

この関数は、共有メモリ上のメタデータキャッシュに関する統計情報を表示する事ができます。
メタデータキャッシュが不足すると、Arrow_Fdw外部テーブルの参照応答性が低下する事がありますので、その場合は`arrow_fdw.metadata_cache_size`を拡大してメタデータキャッシュを拡大する事が必要になります。
}
@en{
Arrow_Fdw somehow remembers the metadata (schema definition, data placement, etc.) of an Arrow file that has been referenced once in shared memory, and can improve responsiveness when referencing an Arrow_Fdw foreign table from the next time onwards.

This function can display statistical information about the metadata cache in shared memory.

If the metadata cache is insufficient, the reference responsiveness of Arrow_Fdw foreign tables may decrease. In that case, it is necessary to enlarge the metadata cache by increasing `arrow_fdw.metadata_cache_size`.
}

```
=# select pgstrom.arrow_fdw_metadata_stats();

       arrow_fdw_metadata_stats

-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
 { "total_cache_sz" : 2147483648, "total_cache_allocated" : 251658240, "total_cache_usage" : 48251712, "num_file_entries" : 1920, "cache_usage_efficiency" : 0.191735, "cache_num_blocks" : 16384, "cache_active_blocks": 1920, "cache_free_blocks" : 14464, "cache_used_ratio" : 0.117188, "last_allocate_timestamp" : "2026-12-14 11:47:16.803", "metadata_prefetch_nworkers" : 4, "metadata_prefetch_count" : 1920, "metadata_prefetch_length"
 : 26095296 }
(1 row)
```
@ja{
上記の例のように統計情報はJSON形式で表示され、各フィールドの意味は以下の通りです。
}
@en{
As in the example above, the statistics are displayed in JSON format, with the meaning of each field as follows:
}
- total_cache_sz
    - @ja{メタデータキャッシュの総容量（バイト単位）}@en{The total size of the metadata cache (in bytes)}
- total_cache_allocated
    - @ja{割り当て済みのメタデータキャッシュサイズ（バイト単位）}@en{Allocated metadata cache size (in bytes)}
- total_cache_usage
    - @ja{使用済みのメタデータキャッシュサイズ（バイト単位）}@en{Used metadata cache size (in bytes)}
- num_file_entries
    - @ja{キャッシュが保持されているArrowファイルの個数}@en{Number of Arrow files that are cached}
- cache_usage_efficiency
    - @ja{割り当て済みメタデータキャッシュに占める使用済みメタデータキャッシュの比率}@en{The ratio of used metadata cache to the allocated metadata cache}
- cache_num_blocks
    - @ja{メタデータキャッシュのブロック数（128kB単位）}@en{Number of blocks in the metadata cache (in 128kB units)}
- cache_active_blocks
    - @ja{割り当て済みのメタデータキャッシュブロック数}@en{Number of allocated metadata cache blocks}
- cache_free_blocks
    - @ja{空いているメタデータキャッシュブロック数}@en{Number of free metadata cache blocks}
- cache_used_ratio
    - @ja{割り当て済みのメタデータキャッシュブロックの比率}@en{Percentage of metadata cache blocks allocated}
- last_allocate_timestamp
    - @ja{最後にメタデータキャッシュを割り当てた時のタイムスタンプ}@en{The timestamp of the last metadata cache allocation}
- last_reclaim_timestamp
    - @ja{最後にメタデータキャッシュが回収された時のタイムスタンプ}@en{The timestamp when the metadata cache was last cleared}
- metadata_prefetch_nworkers
    - @ja{Parquetファイルのメタデータをプリフェッチするためのワーカー数}@en{Number of workers to prefetch metadata of the parquet files}
- metadata_prefetch_count
    - @ja{プリフェッチしたメタデータの回数}@en{Total count of the metadata prefetched}
- metadata_prefetch_length
    - @ja{プリフェッチしたメタデータの総バイト数}@en{Total length of the metadata prefetched}


`json pgstrom.parquet_cache_info()`
@ja:: Parquetキャッシュの情報を表示します
@en:: Displays the properties of Parquet Cache

@ja{
PG-Stromは、低速ストレージに保存されたParquetファイルを読み出した際に、圧縮データを解凍した状態でローカルのNVME-SSDに保存し、次回以降の読み出し速度を高速化する事ができます。詳しくは[Parquet Cache](parquet_cache.md)の章を参照してください。

この関数は、Parquet Cacheに関連する情報をJSON形式で出力します。それぞれのフィールドの意味は以下の通りです。
}
@en{
When PG-Strom reads a Parquet file from slow storage, it can cache the decompressed data on a local NVMe SSD to speed up subsequent reads. See the [Parquet Cache](parquet_cache.md) chapter for details.

This function returns Parquet Cache information in JSON format. The fields are described below.
}

- cache_path
    - @ja{Parquet Cacheのファイルパス。未設定の場合は`null`となり、このフィールドのみを返します。} @en{Path to the Parquet Cache file. If no path is configured, this is the only field returned and its value is `null`.}
- cache_size
    - @ja{キャッシュファイルの設定容量。単位付きの文字列で表示します。} @en{Configured capacity of the cache file, formatted as a string with a size unit.}
- block_size
    - @ja{キャッシュの割り当て単位となる1ブロックのサイズ。単位付きの文字列で表示します。} @en{Size of one cache allocation block, formatted as a string with a size unit.}
- hash_nslots
    - @ja{キャッシュエントリの検索に使うハッシュテーブルのスロット数。} @en{Number of slots in the hash table used to look up cache entries.}
- active_blocks
    - @ja{現在割り当てられているキャッシュブロック数。} @en{Number of currently allocated cache blocks.}
- free_blocks
    - @ja{現在割り当て可能な空きキャッシュブロック数。} @en{Number of free cache blocks currently available for allocation.}
- active_ratio
    - @ja{全キャッシュブロックに占める割り当て済みブロックの割合（`active_blocks / (active_blocks + free_blocks)`）。百分率で表示します。} @en{Percentage of all cache blocks that are allocated (`active_blocks / (active_blocks + free_blocks)`).}
- num_cached_chunks
    - @ja{現在キャッシュされている列チャンク数。1チャンクは、Parquetファイル内の1行グループに属する1列のデータに対応します。} @en{Number of currently cached column chunks. Each chunk corresponds to one column in one row group of a Parquet file.}
- current_actual_usage
    - @ja{現在キャッシュされているデータの使用量。各データバッファのページ境界への切り上げ分を含み、割り当て済みブロック内の未使用領域を除きます。単位付きの文字列で表示します。} @en{Space used by the currently cached data, including padding to page boundaries for each data buffer and excluding unused space within allocated blocks. Formatted as a string with a size unit.}
- cache_usage_ratio
    - @ja{割り当て済みブロックの総容量に占めるデータ使用量の割合（`current_actual_usage / (active_blocks * block_size)`）。百分率で表示し、割り当て済みブロックがない場合は`null`を返します。} @en{Percentage of the allocated block capacity used by cached data (`current_actual_usage / (active_blocks * block_size)`). Returns `null` when no blocks are allocated.}
- total_alloc_nblocks
    - @ja{キャッシュへの書き込みが完了したチャンクに割り当てたブロックの累計数。} @en{Cumulative number of blocks allocated to chunks successfully written to the cache.}
- delta_alloc_nblocks
    - @ja{前回の統計取得以降に増加した`total_alloc_nblocks`の値。} @en{Increase in `total_alloc_nblocks` since the previous statistics call.}
- total_evict_nblocks
    - @ja{キャッシュエントリの追い出しによって回収されたブロックの累計数。} @en{Cumulative number of blocks reclaimed by evicting cache entries.}
- delta_evict_nblocks
    - @ja{前回の統計取得以降に増加した`total_evict_nblocks`の値。} @en{Increase in `total_evict_nblocks` since the previous statistics call.}
- total_lookup_caches
    - @ja{列チャンクのキャッシュを検索した累計回数。ヒットとミスの両方を含みます。} @en{Cumulative number of column-chunk cache lookups, including both hits and misses.}
- delta_lookup_caches
    - @ja{前回の統計取得以降に増加した`total_lookup_caches`の値。} @en{Increase in `total_lookup_caches` since the previous statistics call.}
- total_hit_caches
    - @ja{キャッシュ検索で、読み出し可能な列チャンクが見つかった累計回数。} @en{Cumulative number of cache lookups that found a column chunk ready to read.}
- delta_hit_caches
    - @ja{前回の統計取得以降に増加した`total_hit_caches`の値。} @en{Increase in `total_hit_caches` since the previous statistics call.}



<!--
非推奨関数

`void pgstrom.arrow_fdw_import_file(text, text, text = null)`
@ja{
: Apache Arrow形式ファイルをインポートし、新たに外部テーブル(foreign table)を定義します。第一引数は外部テーブルの名前、第二引数はApache Arrow形式ファイルのパス、省略可能な第三引数はスキーマ名です。
: この関数は`IMPORT FOREIGN SCHEMA`構文に似ていますが、PostgreSQLにおけるテーブルの列数制限（`MaxTupleAttributeNumber` = 1664）を越える列が定義されたApache Arrow形式ファイルをインポートできます。つまり、これに該当しない大半のユースケースでは`IMPORT FOREIGN SCHEMA`構文を利用すべきです。
: 以下の例は、`pgstrom.arrow_fdw_import_file`を用いて2000個のInt16列を持つApache Arrowファイルをインポートしたものです。`\d mytest`の実行結果より、新たに作成された外部テーブル`mytest`が2000個のフィールドを持っている事が分かります。
: PostgreSQL内部表現の都合上、全ての列を一度に読み出す事はできませんが、最後の例のように一部の列だけを参照するワークロードであれば実行可能です。
}
@en{
: This function tries to import Apache Arrow file, and defines a new foreign table. Its first argument is name of the new foreign table, the second argument is path of the Apache Arrow file, and the optional third argument is the schema name.
: This function is similar to `IMPORT FOREIGN SCHEMA` statement, but allows to import Apache Arrow files that have wider fields than the limitation of number of columns in PostgreSQL (`MaxTupleAttributeNumber` = 1664). So, we recommend to use `IMPORT FOREIGN SCHEMA` statement for most cases.
: The example below shows the steps to import an Apache Arrow file with 2000 of Int16 fields by the `pgstrom.arrow_fdw_import_file`. The result of `\d mytest` shows this foreign table has 2000 fields.
: Due to the internal data format of PostgreSQL, it is not possible to read all the columns at once, but possible to read a part of columns like the last example.
}

```
=# select pgstrom.arrow_fdw_import_file('mytest', '/tmp/wide2000.arrow');
 arrow_fdw_import_file
-----------------------

(1 row)

=# \d
            List of relations
 Schema |  Name  |     Type      | Owner
--------+--------+---------------+--------
 public | mytest | foreign table | kaigai
(1 row)


=# \d mytest
                    Foreign table "public.mytest"
  Column   |   Type   | Collation | Nullable | Default | FDW options
-----------+----------+-----------+----------+---------+-------------
 object_id | integer  |           |          |         |
 c000      | smallint |           |          |         |
 c001      | smallint |           |          |         |
 c002      | smallint |           |          |         |
 c003      | smallint |           |          |         |
   :             :          :          :          :            :
 c1997     | smallint |           |          |         |
 c1998     | smallint |           |          |         |
 c1999     | smallint |           |          |         |
Server: arrow_fdw
FDW options: (file '/tmp/wide2000.arrow')

=# select * from mytest ;
ERROR:  target lists can have at most 1664 entries

=# select c0010,c1234,c1999 from mytest limit 3;
 c0010 | c1234 | c1999
-------+-------+-------
   232 |   232 |   232
   537 |   537 |   537
   219 |   219 |   219
(3 rows)
```
-->

@ja:##GPUキャッシュ
@en:##GPU Cache

`trigger pgstrom.gpucache_sync_trigger()`
: @ja{テーブル更新の際にGPUキャッシュを同期するためのトリガ関数です。引数として`gpumask`、`cache_size`のオプション文字列を指定できます。詳しくは[GPUキャッシュ](gpucache.md)の章を参照してください。}
: @en{A trigger function to synchronize GPU Cache on table updates. You can specify the option string of `gpumask` and `cache_size` as its argument. See [GPU Cache](gpucache.md) chapter for more details.}

`json pgstrom.gpucache_info(regclass)`
: @ja{引数で指定されたテーブルのGPUキャッシュの現在の状態をJSON形式で返します。GPUキャッシュが設定されていないテーブルの場合は NULL を返します。各フィールドの意味は[GPUキャッシュ](gpucache.md)の章を参照してください。}
: @en{It returns the current status of GPU Cache of the given table in JSON format. It returns NULL if the table has no GPU Cache configured. See [GPU Cache](gpucache.md) chapter for the meaning of each field.}

`json pgstrom.gpucache_info()`
: @ja{全てのGPUキャッシュの現在の状態と、その合計値、GPUごとの更新ログの処理件数（`num_logs_written`、`num_logs_fetched`、`num_logs_applied`）をJSON形式で返します。各フィールドの意味は[GPUキャッシュ](gpucache.md)の章を参照してください。}
: @en{It returns the current status of all the GPU Caches, their total, and the number of update logs processed on each GPU (`num_logs_written`, `num_logs_fetched` and `num_logs_applied`) in JSON format. See [GPU Cache](gpucache.md) chapter for the meaning of each field.}

`void pgstrom.gpucache_apply_redo()`
: @ja{全てのGPUキャッシュに対して、未適用の更新ログを適用するよう要求します。}
: @en{It requests to apply the pending update logs on all the GPU Caches.}

`void pgstrom.gpucache_compaction(regclass)`
: @ja{引数で指定されたテーブルにGPUキャッシュが設定されている場合、GPUキャッシュのコンパクションを要求します。}
: @en{If the given table has GPU Cache configured, it requests compaction of the GPU Cache.}

`void pgstrom.gpucache_recovery(regclass)`
: @ja{破損（corrupted）状態となったGPUキャッシュを`not_built`状態に戻し、次回の参照/更新時に再構築されるようにします。}
: @en{It resets the corrupted GPU Cache to the `not_built` state, so that it is rebuilt on the next reference or update.}

@ja:##テストデータ生成
@en:##Test Data Generator

`void pgstrom.random_setseed(int)`
@ja:: 乱数の系列を初期化します。
@en:: It initializes the random seed.

`bigint pgstrom.random_int(float=0.0, bigint=0, bigint=INT_MAX)`
@ja:: `bigint`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `bigint` type within the range.

`float pgstrom.random_float(float=0.0, float=0.0, float=1.0)`
@ja:: `float`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `float` type within the range.

`date pgstrom.random_date(float=0.0, date='2015-01-01', date='2025-12-31')`
@ja:: `date`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `date` type within the range.

`time pgstrom.random_time(float=0.0, time='00:00:00', time='23:59:59.999999')`
@ja:: `time`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `time` type within the range.

`timetz pgstrom.random_timetz(float=0.0, time='00:00:00', time='23:59:59.999999')`
@ja:: `timetz`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `timetz` type within the range.

`timestamp pgstrom.random_timestamp(float=0.0, timestamp='2015-01-01', timestamp='2025-01-01')`
@ja:: `timestamp`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `timestamp` type within the range.

`macaddr pgstrom.random_macaddr(float=0.0, macaddr='ab:cd:00:00:00:00', macaddr='ab:cd:ff:ff:ff:ff')`
@ja:: `macaddr`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `macaddr` type within the range.

`inet pgstrom.random_inet(float=0.0, inet='192.168.0.1/16')`
@ja:: `inet`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `inet` type within the range.

`text pgstrom.random_text(float=0.0, text='test_**')`
@ja:: `text`型のランダムデータを生成します。第二引数の'*'文字をランダムに置き換えます。
@en:: It generates random data in `text` type. The '*' characters in 2nd argument shall be replaced randomly.

`text pgstrom.random_text_len(float=0.0, int=10)`
@ja:: `text`型のランダムデータを指定文字列長の範囲内で生成します。
@en:: It generates random data in `text` type within the specified length.

`int4range pgstrom.random_int4range(float=0.0, bigint=0, bigint=INT_MAX)`
@ja:: `int4range`型のランダムデータを指定の範囲内で生成します。}
@en:: It generates random data in `int4range` type within the range.}

`int8range pgstrom.random_int8range(float=0.0, bigint=0, bigint=LONG_MAX)`
@ja:: `int8range`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `int8range` type within the range.

`tsrange pgstrom.random_tsrange(float=0.0, timestamp='2015-01-01', timestamp='2025-01-01')`
@ja:: `tsrange`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `tsrange` type within the range.

`tstzrange pgstrom.random_tstzrange(float=0.0, timestamptz='2015-01-01', timestamptz='2025-01-01')`
@ja:: `tstzrange`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `tstzrange` type within the range.

`daterange pgstrom.random_daterange(float=0.0, date='2015-01-01', date='2025-12-31')`
@ja:: `daterange`型のランダムデータを指定の範囲内で生成します。
@en:: It generates random data in `daterange` type within the range.

@ja:##その他の関数
@en:##Other Functions

`text pgstrom.githash()`
@ja:: 現在ロードされているPG-Stromモジュールの元となったソースコードリビジョンのハッシュ値を表示します。この値は、障害時にソフトウェアのリビジョンを特定するのに有用です。
@en:: It displays the hash value of the source code revision from the currently loaded PG-Strom module is based. This value is useful in determining the software revision in the event of a failure.

```
postgres=# select pgstrom.githash();
                 githash
------------------------------------------
 103984be24cafd1e7ce6330a050960d97675c196
```

`text pgstrom.license_query()`
@ja:: ロードされていれば、現在ロードされている商用サブスクリプションを表示します。
@en:: It displays the active commercial subscription, if loaded.

```
=# select pgstrom.license_query();
                                                                               license_query
----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
 { "version" : 2, "serial_nr" : "HDB-TRIAL", "issued_at" : "2020-11-24", "expired_at" : "2025-12-31", "gpus" : [ { "uuid" : "GPU-8ba149db-53d8-c5f3-0f55-97ce8cfadb28" } ]}
(1 row)
```

