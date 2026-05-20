import argparse
import json
import logging
import sys
import time
from pathlib import Path
 
import numpy as np
import pandas as pd
import yaml
 
 
def setup_logging(log_path: str) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ],
    )
 
 
def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
 
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh)
 
    if not isinstance(raw, dict):
        raise ValueError("Config file must be a valid YAML mapping.")
 
    required = {"seed", "window", "version"}
    missing = required - raw.keys()
    if missing:
        raise KeyError(f"Config is missing required fields: {missing}")
 
    if not isinstance(raw["seed"], int):
        raise TypeError(f"'seed' must be an integer, got {type(raw['seed']).__name__}")
    if not isinstance(raw["window"], int) or raw["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {raw['window']}")
 
    return raw
 
 
def load_data(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
 
    try:
        pricing_df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc
 
    if pricing_df.empty:
        raise ValueError("Input CSV is empty — no rows to process.")
 
    if "close" not in pricing_df.columns:
        raise KeyError(
            f"Required column 'close' not found. Columns present: {list(pricing_df.columns)}"
        )
 
    if pricing_df["close"].isnull().all():
        raise ValueError("Column 'close' contains no valid numeric values.")
 
    return pricing_df
 
 
def compute_signals(pricing_df: pd.DataFrame, window: int) -> pd.DataFrame:
    pricing_df = pricing_df.copy()
    pricing_df["rolling_mean"] = pricing_df["close"].rolling(window=window).mean()
 
    valid = pricing_df["rolling_mean"].notna()
    pricing_df.loc[valid, "signal"] = (
        pricing_df.loc[valid, "close"] > pricing_df.loc[valid, "rolling_mean"]
    ).astype(int)
 
    return pricing_df
 
 
def write_metrics(output_path: str, payload: dict) -> None:
    with open(output_path, "w") as fh:
        json.dump(payload, fh, indent=2)
 
 
def main() -> None:
    parser = argparse.ArgumentParser(description="MLOps signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV")
    parser.add_argument("--config",   required=True, help="Path to YAML config")
    parser.add_argument("--output",   required=True, help="Path for metrics JSON output")
    parser.add_argument("--log-file", required=True, help="Path for log file output")
    args = parser.parse_args()
 
    setup_logging(args.log_file)
    log = logging.getLogger(__name__)
 
    job_start = time.perf_counter()
    log.info("Job starting — MLOps signal pipeline")
 
    version = "unknown"
 
    try:
        log.info("Loading config from: %s", args.config)
        pipe_cfg = load_config(args.config)
        version = pipe_cfg["version"]
        np.random.seed(pipe_cfg["seed"])
        log.info(
            "Config validated — seed=%s  window=%s  version=%s",
            pipe_cfg["seed"], pipe_cfg["window"], pipe_cfg["version"],
        )
 
        log.info("Loading dataset from: %s", args.input)
        pricing_df = load_data(args.input)
        log.info("Rows loaded: %d", len(pricing_df))
 
        log.info("Computing rolling mean (window=%d)", pipe_cfg["window"])
        pricing_df = compute_signals(pricing_df, pipe_cfg["window"])
        rows_valid = pricing_df["signal"].notna().sum()
        log.info("Rolling mean complete — %d rows have a valid signal", rows_valid)
 
        log.info("Generating binary signals (close > rolling_mean → 1, else 0)")
        signal_rate = round(float(pricing_df["signal"].mean()), 4)
        log.info("Signal rate: %.4f", signal_rate)
 
        latency_ms = round((time.perf_counter() - job_start) * 1000)
        metrics = {
            "version":        pipe_cfg["version"],
            "rows_processed": len(pricing_df),
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     latency_ms,
            "seed":           pipe_cfg["seed"],
            "status":         "success",
        }
        write_metrics(args.output, metrics)
        log.info(
            "Metrics written — rows=%d  signal_rate=%.4f  latency_ms=%d",
            len(pricing_df), signal_rate, latency_ms,
        )
        log.info("Job finished — status=success")
        print(json.dumps(metrics, indent=2))
 
    except Exception as exc:
        log.error("Pipeline failed: %s", exc, exc_info=True)
        error_payload = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
        }
        write_metrics(args.output, error_payload)
        print(json.dumps(error_payload, indent=2))
        sys.exit(1)
 
 
if __name__ == "__main__":
    main()