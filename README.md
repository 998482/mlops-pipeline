# MLOps Signal Pipeline

A minimal batch pipeline that loads OHLCV price data, computes a rolling mean on
the `close` column, and generates a binary signal indicating whether price is
above or below that mean. Designed for reproducibility, observability, and
one-command Docker deployment.

---

## Project Structure