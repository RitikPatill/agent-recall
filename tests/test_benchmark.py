"""Smoke test: bench_search.bench() runs end-to-end with TF-IDF, no API key."""
import sys


def test_bench_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("RECALL_BACKEND", "tfidf")
    monkeypatch.setenv("RECALL_DB_PATH", str(tmp_path / "bench_test.db"))

    sys.path.insert(0, "benchmarks")
    try:
        # Force a fresh import in case another test already imported bench_search
        if "bench_search" in sys.modules:
            del sys.modules["bench_search"]
        import bench_search  # noqa: F401

        result = bench_search.bench(10)
    finally:
        sys.path.remove("benchmarks")

    assert result["n"] == 10.0
    assert result["median_ms"] >= 0
    assert result["p95_ms"] >= result["median_ms"]
