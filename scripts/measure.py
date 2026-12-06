"""Measure a running server: what it refuses, how fast one request is, batch against single, and load.

Start the server first, then, from the repo root:
    python scripts/measure.py                      # http://localhost:8000
    python scripts/measure.py http://localhost:8001

Every number it prints is from this one run on this one machine, so expect them to move a little.
The load part sends 16 requests at a time from one Python process on the same computer as the
server, so the client can become the limit before the server does.
"""
import asyncio
import statistics
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import FEATURES  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
CAR = {"cylinders": 4, "displacement": 140, "horsepower": 90, "weight": 2264,
       "acceleration": 15.5, "model_year": 1971, "origin": "usa"}


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))]


def real_cars(n):
    """The first n cars of the cleaned data, as plain Python numbers."""
    df = pd.read_csv(ROOT / "data" / "auto_mpg_clean.csv").head(n)
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            for row in df[FEATURES].to_dict("records")]


def refusals(client):
    print("\n1. What the server answers")
    cases = [
        ("a valid car", CAR),
        ("origin 'mars'", {**CAR, "origin": "mars"}),
        ("50 cylinders, weight -5, year 1850", {**CAR, "cylinders": 50, "weight": -5, "model_year": 1850}),
        ("text where a number goes", {**CAR, "weight": "heavy"}),
        ("only one of seven fields", {"cylinders": 4}),
    ]
    for label, payload in cases:
        r = client.post("/predict", json=payload)
        extra = f"mpg {r.json()['mpg']}" if r.status_code == 200 else f"{len(r.json()['detail'])} error(s)"
        print(f"   {label:38s} HTTP {r.status_code}  {extra}")


def one_at_a_time(client, n=500):
    print(f"\n2. {n} valid requests, one after another")
    times = []
    for _ in range(n):
        start = time.perf_counter()
        client.post("/predict", json=CAR)
        times.append((time.perf_counter() - start) * 1000)
    print(f"   median {statistics.median(times):.2f} ms, p95 {pct(times, .95):.2f} ms, "
          f"min {min(times):.2f} ms, max {max(times):.2f} ms")


def batch_against_single(client, repeats=15):
    cars = real_cars(100)

    def singles():
        start = time.perf_counter()
        for car in cars:
            client.post("/predict", json=car)
        return (time.perf_counter() - start) * 1000

    def batch():
        start = time.perf_counter()
        client.post("/predict/batch", json={"cars": cars})
        return (time.perf_counter() - start) * 1000

    singles(), batch()  # warm up
    s = [singles() for _ in range(repeats)]
    b = [batch() for _ in range(repeats)]
    print(f"\n3. 100 cars, {repeats} repeats each")
    print(f"   100 single requests: median {statistics.median(s):.0f} ms (range {min(s):.0f}-{max(s):.0f})")
    print(f"   1 batch request:     median {statistics.median(b):.1f} ms (range {min(b):.1f}-{max(b):.1f})")
    print(f"   ratio: {statistics.median(s) / statistics.median(b):.0f}x")


async def under_load(workers=16, each=150):
    async with httpx.AsyncClient(base_url=BASE, timeout=60, limits=httpx.Limits(max_connections=64)) as client:
        for _ in range(30):
            await client.post("/predict", json=CAR)  # warm up
        predict_ms, health_ms, finished = [], [], False

        async def worker():
            for _ in range(each):
                start = time.perf_counter()
                r = await client.post("/predict", json=CAR)
                predict_ms.append((time.perf_counter() - start) * 1000)
                assert r.status_code == 200

        async def poller():
            while not finished:
                start = time.perf_counter()
                await client.get("/health")
                health_ms.append((time.perf_counter() - start) * 1000)
                await asyncio.sleep(0.02)

        poll = asyncio.create_task(poller())
        start = time.perf_counter()
        await asyncio.gather(*[worker() for _ in range(workers)])
        total = time.perf_counter() - start
        finished = True
        await poll
    n = workers * each
    print(f"\n4. {n} predictions, {workers} at a time")
    print(f"   {total:.2f} s in all = {n / total:.0f} predictions a second")
    print(f"   one prediction: median {pct(predict_ms, .5):.0f} ms, p95 {pct(predict_ms, .95):.0f} ms")
    print(f"   /health asked every 20 ms during the load: median {pct(health_ms, .5):.0f} ms, "
          f"p95 {pct(health_ms, .95):.0f} ms, max {max(health_ms):.0f} ms")


if __name__ == "__main__":
    print(f"Measuring {BASE}")
    with httpx.Client(base_url=BASE, timeout=30) as http:
        refusals(http)
        one_at_a_time(http)
        batch_against_single(http)
    asyncio.run(under_load())
