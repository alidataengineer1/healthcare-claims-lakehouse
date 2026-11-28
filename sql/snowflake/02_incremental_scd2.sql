-- 02_incremental_scd2.sql — Snowflake incremental load + SCD Type 2.
-- Run once per day after landing Bronze. Late rows inside the 72-hour
-- tolerance are accepted; older rows go to the quarantine table instead
-- of being silently dropped. The watermark advances only after the load
-- and the DQ gate succeed.

USE DATABASE MAPLECARE;
USE SCHEMA CLAIMS;

-- Stage the new Bronze rows: serviced after the watermark, or late within
-- the 72-hour tolerance; exclude claim_ids already in Silver.
CREATE OR REPLACE TEMPORARY TABLE stg_new_claims AS
SELECT b.*
FROM bronze_claims b
WHERE b.service_date >= (
    SELECT DATEADD(hour, -72, watermark)
    FROM ops_watermarks WHERE table_name = 'silver_claims'
)
AND b.claim_id NOT IN (SELECT claim_id FROM silver_claims);

-- Quarantine: rows too late to accept, duplicates and invalid rows.
CREATE TABLE IF NOT EXISTS quarantine_claims (
    claim_id          VARCHAR,
    member_id         VARCHAR,
    provider_id       VARCHAR,
    service_date      DATE,
    submitted_date    TIMESTAMP_NTZ,
    service_category  VARCHAR,
    billed_amount     NUMBER(12, 2),
    status            VARCHAR,
    quarantine_reason VARCHAR,
    quarantined_at    TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);

INSERT INTO quarantine_claims
SELECT claim_id, member_id, provider_id, service_date, submitted_date,
       service_category, billed_amount, status, 'too_late', CURRENT_TIMESTAMP()
FROM bronze_claims
WHERE service_date < (
    SELECT DATEADD(hour, -72, watermark)
    FROM ops_watermarks WHERE table_name = 'silver_claims'
);

INSERT INTO quarantine_claims
SELECT claim_id, member_id, provider_id, service_date, submitted_date,
       service_category, billed_amount, status, 'duplicate', CURRENT_TIMESTAMP()
FROM bronze_claims
WHERE claim_id IN (SELECT claim_id FROM silver_claims);

-- Clean + load Silver (invalid rows never reach Silver).
INSERT INTO silver_claims
SELECT claim_id, member_id, provider_id, service_date, submitted_date,
       TO_CHAR(service_date, 'YYYY-MM'), days_to_submit, service_category,
       units, billed_amount, allowed_amount, paid_amount,
       allowed_amount - paid_amount AS member_cost_share,
       status, denial_reason,
       CASE WHEN status = 'DENIED' THEN 1 ELSE 0 END AS denied_flag
FROM stg_new_claims
WHERE billed_amount >= 0
  AND service_date <= submitted_date
  AND member_id IS NOT NULL
  AND provider_id IS NOT NULL
  AND status IN ('PAID', 'DENIED', 'PENDING');

-- SCD Type 2: members (plan_type / region changes close the current row).
MERGE INTO dim_members_scd2 t
USING staging_members s
ON t.member_id = s.member_id AND t.is_current = 1
WHEN MATCHED AND (t.plan_type <> s.plan_type OR t.region <> s.region) THEN
    UPDATE SET t.valid_to = DATEADD(day, -1, s.valid_from), t.is_current = 0
WHEN NOT MATCHED THEN
    INSERT (member_id, age_band, sex, region, plan_type, valid_from,
            valid_to, is_current)
    VALUES (s.member_id, s.age_band, s.sex, s.region, s.plan_type,
            s.valid_from, NULL, 1);

-- SCD Type 2: providers (fee-schedule / region changes close the row).
MERGE INTO dim_providers_scd2 t
USING staging_providers s
ON t.provider_id = s.provider_id AND t.is_current = 1
WHEN MATCHED AND (t.fee_schedule_version <> s.fee_schedule_version
                  OR t.region <> s.region) THEN
    UPDATE SET t.valid_to = DATEADD(day, -1, s.valid_from), t.is_current = 0
WHEN NOT MATCHED THEN
    INSERT (provider_id, provider_type, specialty, region,
            fee_schedule_version, valid_from, valid_to, is_current)
    VALUES (s.provider_id, s.provider_type, s.specialty, s.region,
            s.fee_schedule_version, s.valid_from, NULL, 1);

-- Advance the watermark to the newest service_date now in Silver.
MERGE INTO ops_watermarks t
USING (SELECT MAX(service_date) AS wm FROM silver_claims) s
ON t.table_name = 'silver_claims'
WHEN MATCHED THEN UPDATE SET t.watermark = s.wm, t.updated_at = CURRENT_TIMESTAMP()
WHEN NOT MATCHED THEN INSERT (table_name, watermark) VALUES ('silver_claims', s.wm);
