-- PostgreSQL 16 Schema for First-Payment Default & Synthetic Identity Detection
-- Domain: Consumer Financing (Home Credit Default Risk + Velocity Telemetry)

CREATE TABLE IF NOT EXISTS raw_applications (
    sk_id_curr                 BIGINT PRIMARY KEY,
    target                     SMALLINT NOT NULL CHECK (target IN (0, 1)),
    application_ts             TIMESTAMPTZ NOT NULL,
    device_hash                TEXT NOT NULL,
    phone_hash                 TEXT NOT NULL,
    address_hash               TEXT NOT NULL,
    amt_income_total           DOUBLE PRECISION,
    amt_credit                 DOUBLE PRECISION,
    amt_annuity                DOUBLE PRECISION,
    amt_goods_price            DOUBLE PRECISION,
    days_birth                 INTEGER,
    days_employed              INTEGER,
    days_registration          DOUBLE PRECISION,
    days_id_publish            INTEGER,
    days_last_phone_change     DOUBLE PRECISION,
    cnt_fam_members            DOUBLE PRECISION,
    region_rating_client       SMALLINT,
    ext_source_1               DOUBLE PRECISION,
    ext_source_2               DOUBLE PRECISION,
    ext_source_3               DOUBLE PRECISION,
    amt_req_credit_bureau_hour DOUBLE PRECISION,
    amt_req_credit_bureau_day  DOUBLE PRECISION,
    amt_req_credit_bureau_week DOUBLE PRECISION,
    amt_req_credit_bureau_mon  DOUBLE PRECISION,
    amt_req_credit_bureau_qrt  DOUBLE PRECISION,
    amt_req_credit_bureau_year DOUBLE PRECISION,
    flag_document_3            SMALLINT,
    flag_work_phone            SMALLINT,
    flag_phone                 SMALLINT,
    flag_email                 SMALLINT,
    code_gender                TEXT,
    name_income_type           TEXT,
    name_education_type        TEXT,
    organization_type          TEXT
);

-- Composite B-tree indexes aligned with backward-looking window function partitions
CREATE INDEX IF NOT EXISTS idx_raw_apps_device_ts
    ON raw_applications (device_hash, application_ts, sk_id_curr);

CREATE INDEX IF NOT EXISTS idx_raw_apps_phone_ts
    ON raw_applications (phone_hash, application_ts, sk_id_curr);

CREATE INDEX IF NOT EXISTS idx_raw_apps_addr_ts
    ON raw_applications (address_hash, application_ts, sk_id_curr);

CREATE INDEX IF NOT EXISTS idx_raw_apps_ts
    ON raw_applications (application_ts);
