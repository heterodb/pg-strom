---
--- test cases for GPU Cache
---
\t on
SET pg_strom.regression_test_mode = on;
SET client_min_messages = error;
DROP SCHEMA IF EXISTS gpu_cache_temp_test CASCADE;
CREATE SCHEMA gpu_cache_temp_test;
RESET client_min_messages;
SET search_path = gpu_cache_temp_test,public;
---
--- Creating a table on GPU cache
---
CREATE TABLE cache_test_table (
  id   int,
  a    int1,
  b    int2,
  c    int4,
  d    int8,
  e    float2,
  f    float4,
  g    float8,
  h    text,
  i    varchar(32),
  j    char(32)
);
---
--- GPU Cache configuration
---

-- unknown option
CREATE TRIGGER row_sync_test_ng01 AFTER INSERT OR UPDATE OR DELETE
    ON cache_test_table FOR ROW
    EXECUTE FUNCTION pgstrom.gpucache_sync_trigger('gpu_device_id=0');
-- validation error (cache_size must be 64MB or larger)
CREATE TRIGGER row_sync_test_ng02 AFTER INSERT OR UPDATE OR DELETE
    ON cache_test_table FOR ROW
    EXECUTE FUNCTION pgstrom.gpucache_sync_trigger('cache_size=4m');
-- validation error (gpumask must have at least one GPU)
CREATE TRIGGER row_sync_test_ng03 AFTER INSERT OR UPDATE OR DELETE
    ON cache_test_table FOR ROW
    EXECUTE FUNCTION pgstrom.gpucache_sync_trigger('gpumask=0');
-- success
CREATE TRIGGER row_sync_test AFTER INSERT OR UPDATE OR DELETE
    ON cache_test_table FOR ROW
    EXECUTE FUNCTION pgstrom.gpucache_sync_trigger('gpumask=1,cache_size=128m');
ALTER TABLE cache_test_table ENABLE ALWAYS TRIGGER row_sync_test;

-- duplicate row-sync trigger error
CREATE TRIGGER row_sync_test_ng04 AFTER INSERT OR UPDATE OR DELETE
    ON cache_test_table FOR ROW
    EXECUTE FUNCTION pgstrom.gpucache_sync_trigger();

-- GPU cache is not built yet
SELECT pgstrom.gpucache_info('cache_test_table')::jsonb->>'phase';
-- Make GPU cache
INSERT INTO cache_test_table(id) values (1);
-- Check gpucache_info
SELECT r->>'phase', r->>'gpu_mask', r->>'cache_sz'
  FROM (SELECT pgstrom.gpucache_info('cache_test_table')::jsonb AS r) s;

TRUNCATE TABLE cache_test_table;
-- Force to use GPU Cache
SET enable_seqscan=off;
---
--- INSERT
---
EXPLAIN (costs off, verbose)
INSERT INTO cache_test_table(id) values (1);

SELECT pgstrom.random_setseed(20190608);

INSERT INTO cache_test_table (
  SELECT x
  ,pgstrom.random_int(1,-128,127)     -- a int1
  ,pgstrom.random_int(1,-32768,32767)  -- b int2
  ,pgstrom.random_int(1,-2147483648,2147483647)  -- c int4
  ,pgstrom.random_int(1,-9223372036854775808,9223372036854775807)   -- d int8
  ,pgstrom.random_float(0.5, -32000, 32000)   -- e float2
  ,pgstrom.random_float(0.5, -32000, 32000)   -- f float4
  ,pgstrom.random_float(0.5, -32000, 32000)   -- g float8
  ,LEFT(MD5((x%479)::TEXT),(x%32+1)::INTEGER)     -- h text
  ,LEFT(MD5((x%479+1)::TEXT),(x%32+1)::INTEGER)     -- i text
  ,LEFT(MD5((x%479+2)::TEXT),(x%32+1)::INTEGER)     -- j text
  FROM generate_series(1,4000) x
);
VACUUM ANALYZE;
-- Copy inserted records to normal table(without GPU Cache)
SELECT * INTO normal_table FROM cache_test_table;
---
--- UPDATE
---
EXPLAIN (costs off, verbose)
UPDATE cache_test_table SET a = (a+1) % 127 WHERE a%97=0;

UPDATE cache_test_table SET a = (a+1) % 127 WHERE a%97=0;
UPDATE normal_table     SET a = (a+1) % 127 WHERE a%97=0;
UPDATE cache_test_table SET b = (b+1) % 32767 WHERE a%89=0;
UPDATE normal_table     SET b = (b+1) % 32767 WHERE a%89=0;
UPDATE cache_test_table SET c = (c+1) % 2147483647 WHERE a%83=0;
UPDATE normal_table     SET c = (c+1) % 2147483647 WHERE a%83=0;
UPDATE cache_test_table SET d = (d+1) % 9223372036854775807 WHERE a%79=0;
UPDATE normal_table     SET d = (d+1) % 9223372036854775807 WHERE a%79=0;
UPDATE cache_test_table SET e = (e+0.5)::numeric % 999999 WHERE a%73=0;
UPDATE normal_table     SET e = (e+0.5)::numeric % 999999 WHERE a%73=0;
UPDATE cache_test_table SET f = (f+0.5)::numeric % 999999 WHERE a%71=0;
UPDATE normal_table     SET f = (f+0.5)::numeric % 999999 WHERE a%71=0;
UPDATE cache_test_table SET g = (g+0.5)::numeric % 999999 WHERE a%67=0;
UPDATE normal_table     SET g = (g+0.5)::numeric % 999999 WHERE a%67=0;
UPDATE cache_test_table SET h = 'delete' WHERE a%103=0;
UPDATE normal_table     SET h = 'delete' WHERE a%103=0;
UPDATE cache_test_table SET i = 'delete' WHERE a%107=0;
UPDATE normal_table     SET i = 'delete' WHERE a%107=0;
UPDATE cache_test_table SET j = 'delete' WHERE a%109=0;
UPDATE normal_table     SET j = 'delete' WHERE a%109=0;
---
--- DELETE
---
EXPLAIN (costs off, verbose)
DELETE FROM cache_test_table WHERE a%101=0 OR a IS NULL;

DELETE FROM cache_test_table WHERE a%101=0 OR a IS NULL;
DELETE FROM normal_table WHERE a%101=0 OR a IS NULL;
DELETE FROM cache_test_table WHERE b%101=0 OR b IS NULL;
DELETE FROM normal_table WHERE b%101=0 OR b IS NULL;
DELETE FROM cache_test_table WHERE c%101=0 OR c IS NULL;
DELETE FROM normal_table WHERE c%101=0 OR c IS NULL;
DELETE FROM cache_test_table WHERE d%101=0 OR d IS NULL;
DELETE FROM normal_table WHERE d%101=0 OR d IS NULL;
DELETE FROM cache_test_table WHERE e::int8%101=0 OR e IS NULL;
DELETE FROM normal_table WHERE e::int8%101=0 OR e IS NULL;
DELETE FROM cache_test_table WHERE f::int8%101=0 OR f IS NULL;
DELETE FROM normal_table WHERE f::int8%101=0 OR f IS NULL;
DELETE FROM cache_test_table WHERE g::int8%101=0 OR g IS NULL;
DELETE FROM normal_table WHERE g::int8%101=0 OR g IS NULL;
DELETE FROM cache_test_table WHERE h='delete' OR h IS NULL;
DELETE FROM normal_table WHERE h='delete' OR h IS NULL;
DELETE FROM cache_test_table WHERE i='delete' OR i IS NULL;
DELETE FROM normal_table WHERE i='delete' OR i IS NULL;
DELETE FROM cache_test_table WHERE j='delete' OR j IS NULL;
DELETE FROM normal_table WHERE j='delete' OR j IS NULL;
---
--- SELECT (results via GPU Cache must be identical to the normal table)
---
EXPLAIN (costs off, verbose)
SELECT * FROM cache_test_table WHERE a % 3 = 0;
SELECT * INTO test01g FROM cache_test_table WHERE a % 3 = 0;
SET pg_strom.enabled = off;
SELECT * INTO test01p FROM normal_table WHERE a % 3 = 0;
RESET pg_strom.enabled;
(SELECT * FROM test01g EXCEPT ALL SELECT * FROM test01p);
(SELECT * FROM test01p EXCEPT ALL SELECT * FROM test01g);

EXPLAIN (costs off, verbose)
SELECT COUNT(a) a_cnt, SUM(b) b_sum, MAX(c) c_max, MIN(d) d_min, COUNT(h) h_cnt FROM cache_test_table WHERE id%3=0;
SELECT COUNT(a) a_cnt, SUM(b) b_sum, MAX(c) c_max, MIN(d) d_min, COUNT(h) h_cnt
  INTO test02g FROM cache_test_table WHERE id%3=0;
SET pg_strom.enabled = off;
SELECT COUNT(a) a_cnt, SUM(b) b_sum, MAX(c) c_max, MIN(d) d_min, COUNT(h) h_cnt
  INTO test02p FROM normal_table WHERE id%3=0;
RESET pg_strom.enabled;
(SELECT * FROM test02g EXCEPT ALL SELECT * FROM test02p);
(SELECT * FROM test02p EXCEPT ALL SELECT * FROM test02g);
---
--- Transaction visibility
---
BEGIN;
INSERT INTO cache_test_table(id, a) VALUES (90001, 1), (90002, 2);
-- own uncommitted rows are visible
SELECT count(*) FROM cache_test_table WHERE id > 90000;
ROLLBACK;
-- aborted rows are invisible
SELECT count(*) FROM cache_test_table WHERE id > 90000;
BEGIN;
DELETE FROM cache_test_table WHERE id % 2 = 0;
ROLLBACK;
-- rows deleted by aborted transaction are still visible
SELECT count(*) = (SELECT count(*) FROM normal_table) AS ok FROM cache_test_table;
---
--- pg_strom.enable_gpucache
---
SET pg_strom.enable_gpucache = off;
EXPLAIN (costs off, verbose)
SELECT id FROM cache_test_table WHERE a % 3 = 0;
RESET pg_strom.enable_gpucache;
---
--- ALTER TABLE
---
ALTER TABLE cache_test_table ADD COLUMN k int2;
ALTER TABLE normal_table ADD COLUMN k int2;
UPDATE cache_test_table SET k=b/2;
UPDATE normal_table SET k=b/2;
EXPLAIN (costs off, verbose)
SELECT id, k FROM cache_test_table WHERE k % 5 = 0;
SELECT id, k INTO test03g FROM cache_test_table WHERE k % 5 = 0;
SET pg_strom.enabled = off;
SELECT id, k INTO test03p FROM normal_table WHERE k % 5 = 0;
RESET pg_strom.enabled;
(SELECT * FROM test03g EXCEPT ALL SELECT * FROM test03p);
(SELECT * FROM test03p EXCEPT ALL SELECT * FROM test03g);
---
--- Maintenance functions
---
SELECT pgstrom.gpucache_compaction('cache_test_table');
SELECT pgstrom.gpucache_apply_redo();
-- not corrupted, so recovery is not necessary
SELECT pgstrom.gpucache_recovery('cache_test_table');
SELECT count(*) = (SELECT count(*) FROM normal_table) AS ok FROM cache_test_table;
---
--- Change of the trigger options
---
CREATE OR REPLACE TRIGGER row_sync_test AFTER INSERT OR UPDATE OR DELETE
    ON cache_test_table FOR ROW
    EXECUTE FUNCTION pgstrom.gpucache_sync_trigger('gpumask=1,cache_size=256m');
EXPLAIN (costs off, verbose)
SELECT id FROM cache_test_table WHERE a % 3 = 0;
SELECT count(*) = (SELECT count(*) FROM normal_table) AS ok FROM cache_test_table;
SELECT r->>'phase', r->>'cache_sz'
  FROM (SELECT pgstrom.gpucache_info('cache_test_table')::jsonb AS r) s;
---
--- TRUNCATE
---
TRUNCATE TABLE cache_test_table;
TRUNCATE TABLE normal_table;
SELECT COUNT(*) = 0 AS ok FROM cache_test_table;
SELECT COUNT(*) = 0 AS ok FROM normal_table;
---
--- GPU Cache across all the GPUs (default gpumask)
---
CREATE TABLE cache_multi_gpu (id int, x float8, memo text);
CREATE TRIGGER row_sync_multi AFTER INSERT OR UPDATE OR DELETE
    ON cache_multi_gpu FOR ROW
    EXECUTE FUNCTION pgstrom.gpucache_sync_trigger();
INSERT INTO cache_multi_gpu
  SELECT x, pgstrom.random_float(0, -1000, 1000), md5(x::text)
    FROM generate_series(1,100000) x;
UPDATE cache_multi_gpu SET x = x + 1 WHERE id % 7 = 0;
DELETE FROM cache_multi_gpu WHERE id % 11 = 0;
SELECT id, x, memo INTO test04g FROM cache_multi_gpu WHERE x < 0;
SET pg_strom.enabled = off;
SELECT id, x, memo INTO test04p FROM cache_multi_gpu WHERE x < 0;
RESET pg_strom.enabled;
(SELECT * FROM test04g EXCEPT ALL SELECT * FROM test04p);
(SELECT * FROM test04p EXCEPT ALL SELECT * FROM test04g);
---
--- corruption_check
---
CREATE TABLE cache_corruption_test (
  id   int,
  memo text
);

CREATE TRIGGER row_sync_corruption AFTER INSERT OR UPDATE OR DELETE
    ON cache_corruption_test FOR ROW
    EXECUTE FUNCTION pgstrom.gpucache_sync_trigger('gpumask=1,cache_size=64m');
ALTER TABLE cache_corruption_test ENABLE ALWAYS TRIGGER row_sync_corruption;

-- INSERT a few rows (fits in the GPU Cache)
INSERT INTO cache_corruption_test
  SELECT x, repeat(md5(x::text), 4) FROM generate_series(1,1000) x;
-- phase should be 'ready'
SELECT pgstrom.gpucache_info('cache_corruption_test')::jsonb->>'phase';

-- check GPUCache is usable.
EXPLAIN (costs off, verbose)
SELECT count(*) FROM cache_corruption_test WHERE id % 3 = 0;

-- INSERT too many rows to make the GPU Cache corrupted
INSERT INTO cache_corruption_test
  SELECT x, repeat(md5(x::text), 4) FROM generate_series(1001,500000) x;
-- Apply the pending logs
SELECT pgstrom.gpucache_apply_redo();
SELECT count(*) FROM cache_corruption_test WHERE id % 3 = 0;

-- phase should be 'corrupted'
SELECT pgstrom.gpucache_info('cache_corruption_test')::jsonb->>'phase';

-- check GPUCache is not usable, but the results are still correct.
EXPLAIN (costs off, verbose)
SELECT count(*) FROM cache_corruption_test WHERE id % 3 = 0;
SELECT count(*) FROM cache_corruption_test WHERE id % 3 = 0;

-- Remove the cause of corruption, then recover GPUCache
DELETE FROM cache_corruption_test WHERE id > 1000;
SELECT pgstrom.gpucache_recovery('cache_corruption_test');

-- phase should be 'not_built'
SELECT pgstrom.gpucache_info('cache_corruption_test')::jsonb->>'phase';

EXPLAIN (costs off, verbose)
SELECT count(*) FROM cache_corruption_test WHERE id % 3 = 0;
SELECT count(*) FROM cache_corruption_test WHERE id % 3 = 0;

-- phase should be 'ready'
SELECT pgstrom.gpucache_info('cache_corruption_test')::jsonb->>'phase';

-- cleanup temporary resource
SET client_min_messages = error;
DROP SCHEMA gpu_cache_temp_test CASCADE;
RESET client_min_messages;

-- Checking GPUCache is removed correctly.
SELECT count(*) = 0 AS ok
  FROM jsonb_array_elements(pgstrom.gpucache_info()::jsonb->'caches') c
 WHERE (c->>'database_oid')::oid = (SELECT oid FROM pg_database WHERE datname = current_database())
   AND c->>'table_name' in ('cache_test_table','cache_multi_gpu','cache_corruption_test');
