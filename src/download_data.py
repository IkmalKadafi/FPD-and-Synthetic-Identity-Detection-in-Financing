from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR

logger = logging.getLogger(__name__)

TARGET_SUBSET_SIZE = 30_000
RANDOM_STATE = 42

RAW_COLUMNS: list[str] = [
    "SK_ID_CURR",
    "TARGET",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE",
    "CNT_FAM_MEMBERS",
    "REGION_RATING_CLIENT",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "AMT_REQ_CREDIT_BUREAU_HOUR",
    "AMT_REQ_CREDIT_BUREAU_DAY",
    "AMT_REQ_CREDIT_BUREAU_WEEK",
    "AMT_REQ_CREDIT_BUREAU_MON",
    "AMT_REQ_CREDIT_BUREAU_QRT",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
    "FLAG_DOCUMENT_3",
    "FLAG_WORK_PHONE",
    "FLAG_PHONE",
    "FLAG_EMAIL",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "ORGANIZATION_TYPE",
]


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    expected_lower = [c.lower() for c in RAW_COLUMNS]

    if "sk_id_curr" not in df.columns:
        df["sk_id_curr"] = np.arange(100_000, 100_000 + len(df), dtype=np.int64)

    for col in expected_lower:
        if col not in df.columns:
            df[col] = np.nan

    df = df[expected_lower].copy()
    df["target"] = pd.to_numeric(df["target"], errors="coerce").fillna(0).astype(np.int64)
    df["target"] = df["target"].clip(0, 1)
    df["sk_id_curr"] = pd.to_numeric(df["sk_id_curr"], errors="coerce").astype(np.int64)

    for col in ("code_gender", "name_income_type", "name_education_type", "organization_type"):
        df[col] = df[col].astype("string").fillna("Unknown").astype(str)

    return df


def _stratified_subset(df: pd.DataFrame, n_rows: int = TARGET_SUBSET_SIZE) -> pd.DataFrame:
    if len(df) <= n_rows:
        return df.reset_index(drop=True)
    subset, _ = train_test_split(
        df,
        train_size=n_rows,
        stratify=df["target"],
        random_state=RANDOM_STATE,
    )
    return subset.reset_index(drop=True)


def _try_load_local_csv() -> tuple[pd.DataFrame, str] | None:
    csv_path = DATA_RAW_DIR / "application_train.csv"
    if csv_path.exists():
        logger.info("Loading local CSV: %s", csv_path)
        df = pd.read_csv(csv_path, usecols=lambda c: c in set(RAW_COLUMNS))
        return _normalize_dataframe(df), f"local_csv:{csv_path.name}"
    return None


def _try_load_openml() -> tuple[pd.DataFrame, str] | None:
    try:
        from sklearn.datasets import fetch_openml

        logger.info("Attempting to download Home Credit Default Risk (hcdr_main v1) from OpenML...")
        dataset = fetch_openml(name="hcdr_main", version=1, as_frame=True, parser="auto")
        df = dataset.frame.copy()
        if "TARGET" not in df.columns and "target" not in [c.lower() for c in df.columns]:
            df["TARGET"] = dataset.target
        return _normalize_dataframe(df), "openml:hcdr_main:v1"
    except Exception as exc:  # noqa: BLE001
        logger.warning("OpenML download failed: %s", exc)
        return None


def _try_load_openml_alt() -> tuple[pd.DataFrame, str] | None:
    # Fallback OpenML data_id search for home-credit-default-risk mirrors
    for name in ("home-credit-default-risk", "home_credit_default_risk"):
        try:
            from sklearn.datasets import fetch_openml

            logger.info("Attempting OpenML mirror: %s", name)
            dataset = fetch_openml(name=name, as_frame=True, parser="auto")
            df = dataset.frame.copy()
            if "TARGET" not in df.columns and "target" not in [c.lower() for c in df.columns]:
                df["TARGET"] = dataset.target
            return _normalize_dataframe(df), f"openml:{name}"
        except Exception as exc:  # noqa: BLE001
            logger.warning("OpenML mirror '%s' failed: %s", name, exc)
    return None


def _try_load_hf_mirror() -> tuple[pd.DataFrame, str] | None:
    urls = [
        "https://huggingface.co/datasets/jamirc/home_credit_default_risk/resolve/main/application_train.parquet",
        "https://huggingface.co/datasets/Yifeng-Liu/home-credit-default-risk/resolve/main/application_train.csv",
    ]
    for url in urls:
        try:
            logger.info("Attempting HuggingFace mirror: %s", url)
            if url.endswith(".parquet"):
                df = pd.read_parquet(url)
            else:
                df = pd.read_csv(url, usecols=lambda c: c in set(RAW_COLUMNS))
            return _normalize_dataframe(df), f"huggingface:{url.split('/datasets/')[1].split('/resolve')[0]}"
        except Exception as exc:  # noqa: BLE001
            logger.warning("HuggingFace mirror failed (%s): %s", url, exc)
    return None


def download_or_load_subset(n_rows: int = TARGET_SUBSET_SIZE, force: bool = False) -> tuple[Path, str]:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_PROCESSED_DIR / "home_credit_subset.parquet"
    source_file = DATA_PROCESSED_DIR / "dataset_source.txt"

    if out_path.exists() and not force:
        source = source_file.read_text(encoding="utf-8").strip() if source_file.exists() else "cached_parquet"
        logger.info("Using cached subset %s (source=%s)", out_path, source)
        return out_path, source

    loaders = [
        _try_load_local_csv,
        _try_load_openml,
        _try_load_openml_alt,
        _try_load_hf_mirror,
    ]
    for loader in loaders:
        result = loader()
        if result is not None:
            df_full, source = result
            if len(df_full) >= 1_000:
                subset = _stratified_subset(df_full, n_rows=n_rows)
                subset.to_parquet(out_path, index=False)
                source_file.write_text(source, encoding="utf-8")
                pos_rate = subset["target"].mean() * 100.0
                logger.info(
                    "Saved subset: path=%s source=%s rows=%d default_rate=%.2f%%",
                    out_path,
                    source,
                    len(subset),
                    pos_rate,
                )
                return out_path, source

    raise RuntimeError(
        "Unable to download Home Credit Default Risk from OpenML or HuggingFace, "
        "and data/raw/application_train.csv was not found."
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    path, src = download_or_load_subset()
    print(f"READY: {path} (source={src})")
