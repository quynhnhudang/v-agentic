"""
etl.py
------
Data ETL Pipeline for FieldOps-Agentic Engine.

Extracts unstructured network telemetry logs from a mock CSV, cleans /
normalizes the data with pandas, and loads it into Neo4j as a graph of
Equipment nodes (CellTower / Router / Switch) connected by FEEDS_INTO
relationships representing physical/logical network dependency.

Run directly:
    python -m src.etl --csv data/mock_telemetry.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.graph_db.neo4j_client import Neo4jClient, neo4j_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "timestamp",
    "equipment_id",
    "equipment_type",
    "parent_id",
    "site_name",
    "metric_name",
    "metric_value",
    "unit",
    "raw_log_message",
]

VALID_EQUIPMENT_TYPES = {"CellTower", "Router", "Switch"}


class TelemetryETLError(Exception):
    """Raised when the telemetry CSV fails schema/quality validation."""


def extract(csv_path: str | Path) -> pd.DataFrame:
    """Read the raw telemetry CSV into a DataFrame."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry CSV not found at: {path}")
    logger.info("Extracting telemetry data from %s", path)
    df = pd.read_csv(path)
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise TelemetryETLError(f"CSV missing required columns: {missing_cols}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the raw telemetry frame:
      * Trim whitespace from string columns (common in log-derived CSVs).
      * Coerce timestamp to ISO datetime and drop unparsable rows.
      * Coerce metric_value to numeric, dropping rows that fail.
      * Fill missing parent_id with empty string (root-level equipment).
      * Validate equipment_type against a known allow-list.
      * De-duplicate on (equipment_id, metric_name, timestamp).
    """
    logger.info("Cleaning %d raw rows", len(df))
    df = df.copy()

    string_cols = ["equipment_id", "equipment_type", "site_name", "metric_name", "unit", "raw_log_message"]
    for col in string_cols:
        df[col] = df[col].astype(str).str.strip()

    df["parent_id"] = df["parent_id"].fillna("").astype(str).str.strip()

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    before = len(df)
    df = df.dropna(subset=["timestamp"])
    if len(df) < before:
        logger.warning("Dropped %d rows with unparsable timestamps", before - len(df))

    df["metric_value"] = pd.to_numeric(df["metric_value"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["metric_value"])
    if len(df) < before:
        logger.warning("Dropped %d rows with non-numeric metric_value", before - len(df))

    invalid_types = ~df["equipment_type"].isin(VALID_EQUIPMENT_TYPES)
    if invalid_types.any():
        logger.warning(
            "Dropping %d rows with unrecognized equipment_type: %s",
            invalid_types.sum(),
            df.loc[invalid_types, "equipment_type"].unique().tolist(),
        )
        df = df[~invalid_types]

    df = df.drop_duplicates(subset=["equipment_id", "metric_name", "timestamp"])

    # Convert timestamp to ISO 8601 string for Neo4j property storage.
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    logger.info("Clean dataset has %d rows", len(df))
    return df.reset_index(drop=True)


def load_to_neo4j(df: pd.DataFrame, client: Neo4jClient) -> int:
    """
    Load each cleaned telemetry row into Neo4j as an Equipment node upsert.
    Keeps only the *latest* metric snapshot per equipment_id as node
    properties (graph is a live-state topology, not a full time series).
    Returns the number of rows successfully loaded.
    """
    client.ensure_constraints()

    # Keep only the most recent row per equipment_id so node properties
    # reflect the latest known telemetry snapshot.
    latest = (
        df.sort_values("timestamp")
        .groupby("equipment_id", as_index=False)
        .tail(1)
    )

    loaded = 0
    for _, row in latest.iterrows():
        try:
            client.upsert_equipment_node_basic(row.to_dict())
            loaded += 1
        except Exception:  # noqa: BLE001 - log and continue on a per-row basis
            logger.exception("Failed to load equipment_id=%s", row.get("equipment_id"))
    logger.info("Loaded %d/%d equipment nodes into Neo4j", loaded, len(latest))
    return loaded


def run_pipeline(csv_path: str | Path, client: Neo4jClient | None = None) -> int:
    """End-to-end ETL entrypoint: extract -> clean -> load."""
    client = client or neo4j_client
    raw_df = extract(csv_path)
    clean_df = clean(raw_df)
    return load_to_neo4j(clean_df, client)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FieldOps telemetry ETL pipeline")
    parser.add_argument(
        "--csv",
        default="data/mock_telemetry.csv",
        help="Path to the mock telemetry CSV file",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        count = run_pipeline(args.csv)
        logger.info("ETL pipeline complete. %d nodes loaded.", count)
    except (FileNotFoundError, TelemetryETLError) as exc:
        logger.error("ETL pipeline aborted: %s", exc)
        sys.exit(1)
    finally:
        neo4j_client.close()
