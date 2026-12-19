from __future__ import annotations

import hashlib
import io
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import psycopg

from src.config import SQL_DIR, get_settings
from src.download_data import download_or_load_subset

logger = logging.getLogger(__name__)


def _stable_hash(prefix: str, value: int) -> str:
    return hashlib.sha256(f"{prefix}:{value}".encode("utf-8")).hexdigest()[:16]


def attach_velocity_identifiers(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Deterministically attach application_ts, device_hash, phone_hash, and address_hash.

    Simulates multi-application synthetic identity rings on top of Home Credit profiles
    so PostgreSQL Window Functions can compute realistic velocity features.
    Both defaulters and non-defaulters participate in shared clusters (with a realistic
    risk elevation rather than 100% deterministic leakage).
    """
    rng = np.random.default_rng(seed)
    out = df.copy().reset_index(drop=True)
    n = len(out)

    # Spread applications over 180 days with natural diurnal variation
    base_ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    offsets_sec = np.sort(rng.uniform(0, 180 * 86_400, size=n))

    target_arr = out["target"].to_numpy(dtype=np.int64)
    device_ids = np.arange(n, dtype=np.int64)
    phone_ids = np.arange(n, dtype=np.int64)
    addr_ids = np.arange(n, dtype=np.int64)

    # Assign bursty synthetic-identity clusters:
    # - Defaulters have ~14% chance of belonging to a shared-device velocity cluster
    # - Legitimate borrowers have ~3.2% chance (e.g., family devices, shared Wi-Fi, agent kiosks)
    # This avoids trivial leakage while preserving strong signal for window features.
    pos_indices = np.where(target_arr == 1)[0]
    neg_indices = np.where(target_arr == 0)[0]

    n_ring_clusters = max(10, n // 450)
    cluster_anchor_ts = rng.uniform(2 * 86_400, 178 * 86_400, size=n_ring_clusters)

    for c_idx in range(n_ring_clusters):
        dev_cluster_id = 900_000 + c_idx
        ph_cluster_id = 800_000 + c_idx
        ad_cluster_id = 700_000 + c_idx
        anchor = cluster_anchor_ts[c_idx]

        # Mix both target=1 (higher) and target=0 (realistic false positives / shared households)
        pos_sample_size = min(len(pos_indices), int(rng.integers(2, 6)))
        neg_sample_size = min(len(neg_indices), int(rng.integers(1, 5)))
        if pos_sample_size == 0 or neg_sample_size == 0:
            continue

        chosen_pos = rng.choice(pos_indices, size=pos_sample_size, replace=False)
        chosen_neg = rng.choice(neg_indices, size=neg_sample_size, replace=False)
        members = np.concatenate([chosen_pos, chosen_neg])
        rng.shuffle(members)

        for rank, row_idx in enumerate(members):
            device_ids[row_idx] = dev_cluster_id
            # ~70% also reuse phone, ~65% reuse address
            if rng.random() < 0.70:
                phone_ids[row_idx] = ph_cluster_id
            if rng.random() < 0.65:
                addr_ids[row_idx] = ad_cluster_id
            # Cluster arrivals within a 0.5h–96h window around the anchor
            offsets_sec[row_idx] = np.clip(anchor + rank * rng.uniform(1_800, 18_000), 0, 180 * 86_400)

    # Extra benign shared households (address reuse without device burst)
    n_households = max(5, n // 200)
    for h_idx in range(n_households):
        members = rng.choice(n, size=min(n, int(rng.integers(2, 4))), replace=False)
        addr_ids[members] = 500_000 + h_idx

    timestamps = [base_ts + timedelta(seconds=float(s)) for s in offsets_sec]
    out["application_ts"] = pd.Series(timestamps, dtype="datetime64[ns, UTC]")
    out["device_hash"] = [_stable_hash("dev", int(d)) for d in device_ids]
    out["phone_hash"] = [_stable_hash("ph", int(p)) for p in phone_ids]
    out["address_hash"] = [_stable_hash("addr", int(a)) for a in addr_ids]
    return out


RAW_DB_COLUMNS: list[str] = [
    "sk_id_curr",
    "target",
    "application_ts",
    "device_hash",
    "phone_hash",
    "address_hash",
    "amt_income_total",
    "amt_credit",
    "amt_annuity",
    "amt_goods_price",
    "days_birth",
    "days_employed",
    "days_registration",
    "days_id_publish",
    "days_last_phone_change",
    "cnt_fam_members",
    "region_rating_client",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "amt_req_credit_bureau_hour",
    "amt_req_credit_bureau_day",
    "amt_req_credit_bureau_week",
    "amt_req_credit_bureau_mon",
    "amt_req_credit_bureau_qrt",
    "amt_req_credit_bureau_year",
    "flag_document_3",
    "flag_work_phone",
    "flag_phone",
    "flag_email",
    "code_gender",
    "name_income_type",
    "name_education_type",
    "organization_type",
]

INT_DB_COLUMNS = {
    "sk_id_curr",
    "target",
    "days_birth",
    "days_employed",
    "days_id_publish",
    "region_rating_client",
    "flag_document_3",
    "flag_work_phone",
    "flag_phone",
    "flag_email",
}


def _prepare_copy_buffer(df: pd.DataFrame) -> io.StringIO:
    ordered = df[RAW_DB_COLUMNS].copy()
    for col in INT_DB_COLUMNS:
        if col in ordered.columns:
            ordered[col] = pd.to_numeric(ordered[col], errors="coerce").round().astype("Int64")
    ordered["application_ts"] = ordered["application_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    buf = io.StringIO()
    ordered.to_csv(buf, index=False, header=False, na_rep="")
    buf.seek(0)
    return buf


def ingest_and_extract() -> dict[str, object]:
    settings = get_settings()
    parquet_path, source = download_or_load_subset()
    df = pd.read_parquet(parquet_path)
    df_aug = attach_velocity_identifiers(df, seed=42)

    schema_sql = (SQL_DIR / "schema.sql").read_text(encoding="utf-8")
    feature_sql = (SQL_DIR / "feature_extraction.sql").read_text(encoding="utf-8")

    with psycopg.connect(settings.postgres_dsn, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)
            cur.execute("TRUNCATE TABLE raw_applications;")

            buf = _prepare_copy_buffer(df_aug)
            cols_sql = ", ".join(RAW_DB_COLUMNS)
            copy_cmd = f"COPY raw_applications ({cols_sql}) FROM STDIN WITH (FORMAT CSV, NULL '')"
            with cur.copy(copy_cmd) as copy:
                while chunk := buf.read(65_536):
                    copy.write(chunk)

            cur.execute("ANALYZE raw_applications;")
            cur.execute("SELECT COUNT(*) FROM raw_applications;")
            raw_count = cur.fetchone()[0]
            logger.info("Loaded %d rows into raw_applications (source=%s)", raw_count, source)

            cur.execute(feature_sql)
            cur.execute("SELECT COUNT(*), AVG(target::DOUBLE PRECISION) FROM ml_features;")
            feat_count, default_rate = cur.fetchone()

            cur.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE device_apps_7d >= 3) AS high_vel_count,
                    COALESCE(AVG(target::DOUBLE PRECISION) FILTER (WHERE device_apps_7d >= 3), 0.0) AS high_vel_rate,
                    COALESCE(AVG(target::DOUBLE PRECISION) FILTER (WHERE device_apps_7d < 3), 0.0) AS normal_rate
                FROM ml_features;
                """
            )
            high_vel_count, high_vel_rate, normal_rate = cur.fetchone()

            # Quick health check: no Inf/NaN in ratio columns
            cur.execute(
                """
                SELECT COUNT(*)
                FROM ml_features
                WHERE loan_to_income_ratio IN ('NaN'::float8, 'Infinity'::float8, '-Infinity'::float8)
                   OR annuity_to_income_ratio IN ('NaN'::float8, 'Infinity'::float8, '-Infinity'::float8)
                   OR device_apps_24h IN ('NaN'::float8, 'Infinity'::float8, '-Infinity'::float8);
                """
            )
            bad_numeric = cur.fetchone()[0]

            conn.commit()

    stats = {
        "source": source,
        "raw_rows": int(raw_count),
        "feature_rows": int(feat_count),
        "default_rate": float(default_rate),
        "high_velocity_rows": int(high_vel_count),
        "high_velocity_default_rate": float(high_vel_rate),
        "normal_default_rate": float(normal_rate),
        "invalid_numeric_rows": int(bad_numeric),
    }
    logger.info("SQL Feature extraction complete: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    summary = ingest_and_extract()
    print(f"INGEST_OK: {summary}")
