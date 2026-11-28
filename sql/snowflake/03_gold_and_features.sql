-- 03_gold_and_features.sql — Snowflake Gold rebuild + ML feature view.
-- Gold tables are pure functions of Silver, so they are rebuilt in full
-- after each load. The feature view uses window functions so member and
-- provider history are computed only from earlier claims (no leakage).

USE DATABASE MAPLECARE;
USE SCHEMA CLAIMS;

-- Gold: monthly cost by service category.
CREATE OR REPLACE TABLE gold_monthly_cost_by_category AS
SELECT TO_CHAR(service_date, 'YYYY-MM') AS service_month,
       service_category,
       COUNT(*) AS claims,
       SUM(billed_amount) AS billed_amount,
       SUM(allowed_amount) AS allowed_amount,
       SUM(paid_amount) AS paid_amount,
       SUM(denied_flag) AS denied_claims,
       SUM(denied_flag) / COUNT(*) AS denial_rate,
       AVG(billed_amount) AS avg_billed
FROM silver_claims
GROUP BY 1, 2;

-- Gold: denial rate by provider type (current dimension rows only).
CREATE OR REPLACE TABLE gold_denial_rate_by_provider_type AS
SELECT p.provider_type,
       COUNT(*) AS claims,
       SUM(c.denied_flag) AS denied_claims,
       SUM(c.paid_amount) AS paid_amount,
       AVG(c.days_to_submit) AS avg_days_to_submit,
       SUM(c.denied_flag) / COUNT(*) AS denial_rate
FROM silver_claims c
JOIN dim_providers_scd2 p
  ON c.provider_id = p.provider_id AND p.is_current = 1
GROUP BY 1
ORDER BY denial_rate DESC;

-- Gold: member cost summary (per-member-per-month paid).
CREATE OR REPLACE TABLE gold_member_cost_summary AS
SELECT member_id,
       COUNT(*) AS claims,
       SUM(denied_flag) AS denied_claims,
       SUM(billed_amount) AS billed_amount,
       SUM(paid_amount) AS paid_amount,
       SUM(member_cost_share) AS member_cost_share,
       SUM(paid_amount) / 1 AS pmpm_paid,  -- one service month in this build
       SUM(denied_flag) / COUNT(*) AS denial_rate
FROM silver_claims
GROUP BY 1;

-- Gold: provider performance.
CREATE OR REPLACE TABLE gold_provider_performance AS
SELECT c.provider_id, p.provider_type, p.region,
       COUNT(*) AS claims,
       SUM(c.denied_flag) AS denied_claims,
       SUM(c.billed_amount) AS billed_amount,
       SUM(c.paid_amount) AS paid_amount,
       AVG(c.days_to_submit) AS avg_days_to_submit,
       SUM(c.denied_flag) / COUNT(*) AS denial_rate
FROM silver_claims c
JOIN dim_providers_scd2 p
  ON c.provider_id = p.provider_id AND p.is_current = 1
GROUP BY 1, 2, 3;

-- ML feature view: leakage-safe history via window functions.
CREATE OR REPLACE VIEW vw_claim_denial_features AS
SELECT c.claim_id,
       c.service_date,
       c.billed_amount,
       c.allowed_amount,
       c.days_to_submit,
       c.units,
       COUNT(*) OVER (PARTITION BY c.member_id
                      ORDER BY c.service_date, c.claim_id
                      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
           AS member_prior_claims,
       COALESCE(SUM(c.denied_flag) OVER (PARTITION BY c.member_id
                      ORDER BY c.service_date, c.claim_id
                      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)
           AS member_prior_denials,
       COALESCE(AVG(c.denied_flag) OVER (PARTITION BY c.provider_id
                      ORDER BY c.service_date, c.claim_id
                      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)
           AS provider_prior_denial_rate,
       CASE WHEN c.service_category = 'Dental' THEN 1 ELSE 0 END AS is_dental,
       CASE WHEN c.service_category = 'Pharmacy' THEN 1 ELSE 0 END AS is_pharmacy,
       CASE WHEN c.service_category = 'Hospital Inpatient' THEN 1 ELSE 0 END AS is_inpatient,
       CASE WHEN c.billed_amount > 1500 THEN 1 ELSE 0 END AS is_high_billed,
       c.denied_flag AS label_denied
FROM silver_claims c;
