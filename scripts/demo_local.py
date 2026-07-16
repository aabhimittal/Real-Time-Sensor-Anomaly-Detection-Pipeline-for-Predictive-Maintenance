"""End-to-end demo with no infrastructure required.

Runs the full logical pipeline in a single process:

    simulator -> detectors -> CEP correlation -> alerting

It injects a bearing-wear fault partway through and prints the maintenance alerts
the pipeline raises, so you can see the whole thing working before standing up
Kafka/Flink/Spark/HDFS. This is what ``make demo-local`` runs and is a fast smoke
test of the detection logic.

    python -m scripts.demo_local
"""

from __future__ import annotations

import argparse

from flink_jobs.anomaly_job import run_local
from pipeline.sensors import Fleet


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Local end-to-end pipeline demo")
    p.add_argument("--assets", type=int, default=3)
    p.add_argument("--minutes", type=int, default=3)
    p.add_argument(
        "--fault",
        default="bearing_wear",
        choices=["bearing_wear", "seal_leak", "imbalance", "load_decoupling"],
    )
    p.add_argument("--fault-asset", default="asset-000")
    args = p.parse_args(argv)

    fleet = Fleet.default(n_assets=args.assets)
    duration_ms = args.minutes * 60_000
    # Inject the fault one third of the way in so we see healthy baseline first.
    fault_start = duration_ms // 3
    target = next(a for a in fleet.assets if a.asset_id == args.fault_asset)
    target.inject_fault(args.fault, start_ms=fault_start, ramp_ms=60_000)

    print(
        f"Simulating {args.assets} assets for {args.minutes} min; "
        f"injecting '{args.fault}' on {args.fault_asset} at t={fault_start / 1000:.0f}s\n"
    )

    # Generate an event-time-ordered stream (10 Hz per sensor is plenty here).
    readings = list(fleet.stream(0, duration_ms, step_ms=100))
    anoms, alerts = run_local(readings)

    print(f"Processed {len(readings):,} readings")
    print(f"Flagged   {len(anoms):,} raw anomalies")
    print(f"Raised    {len(alerts):,} maintenance alerts\n")

    if not alerts:
        print("No alerts raised.")
        return 0

    print("=== MAINTENANCE ALERTS ===")
    for a in alerts:
        t_s = a.event_time_ms / 1000
        print(
            f"[{a.severity.value.upper():8}] t={t_s:6.0f}s  {a.asset_id}  "
            f"({', '.join(a.contributing_sensors)})"
        )
        print(f"           {a.reason}")
        print(f"           -> {a.recommended_action}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
