-- Phase 4: check that the indexes are actually used.
-- Run in the MySQL shell:  USE fraud_db;  then paste each query.

-- 1. The "flagged only" list used by GET /predictions?flagged_only=true
EXPLAIN SELECT * FROM predictions WHERE is_fraud = 1 ORDER BY id DESC LIMIT 50;

-- 2. Predictions in a time range (monitoring)
EXPLAIN SELECT COUNT(*) FROM predictions WHERE created_at >= '2026-01-01';

-- 3. Counts per model version (used by GET /stats)
EXPLAIN SELECT model_version, COUNT(*) FROM predictions GROUP BY model_version;

-- What to look for in the output:
--   key   -> the index MySQL chose (NULL means no index was used)
--   type  -> "ref" or "range" is good, "ALL" means a full table scan
--   rows  -> estimated number of rows MySQL must read (smaller is better)
-- On a tiny table MySQL may still choose a full scan. Insert a few thousand rows
-- (python -m src.send_samples in a loop) before drawing conclusions.
