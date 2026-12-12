from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from typing import List, Optional, Sequence

from woodblock_ink.atelier_store.service import AtelierStoreService
from woodblock_ink.block_batcher.contracts import BrayerImpressionSample
from woodblock_ink.http_api import create_http_server
from woodblock_ink.print_verify.service import PrintVerifyService


def run_demo_command(db_path: str = ":memory:") -> dict:
    """Execute end-to-end pearwood brayer ranking demo with sentinel and ink-bleed shard."""
    store = AtelierStoreService(db_path=db_path)
    store.ensure_default_version("v1.0.0")
    verifier = PrintVerifyService(store=store)

    stream: List[BrayerImpressionSample] = verifier.batcher.generate_atelier_stream(
        24,
        edition_run="ED-2026-SPRING",
    )
    # Inject one spectrophotometer sentinel reading to demonstrate strict mask exclusion.
    stream.append(
        BrayerImpressionSample(
            edition_run="ED-2026-SPRING",
            studio_id="ATELIER-SUZHOU",
            plate_id="PEAR-017",
            brayer_sku="BRY-S45-OIL",
            sample_seq=999,
            event_ts=1760000400,
            ink_tack=-999.0,
            pearwood_rh=12.0,
            shore_a=45.0,
            paper_gsm=90.0,
            grain_depth_um=420.0,
            transfer_score=0.72,
        )
    )
    summary = verifier.run_ranking_pipeline(
        samples=stream,
        edition_run="ED-2026-SPRING",
        batch_size=8,
        num_shards=2,
        pad_to_width=True,
        batch_prefix="demo-main",
    )

    # Inject a severely ink-bled shard to demonstrate drift gate quarantine isolation.
    bleed_samples = [
        BrayerImpressionSample(
            edition_run="ED-2026-SPRING",
            studio_id="ATELIER-HANGZHOU",
            plate_id="PEAR-031",
            brayer_sku="BRY-S35-PINE",
            sample_seq=2000 + idx,
            event_ts=1760000500 + idx,
            ink_tack=15.0 + idx * 0.4,
            pearwood_rh=14.2,
            shore_a=38.0,
            paper_gsm=80.0,
            grain_depth_um=380.0,
            transfer_score=0.04,
        )
        for idx in range(4)
    ]
    bleed_summary = verifier.run_ranking_pipeline(
        samples=bleed_samples,
        edition_run="ED-2026-SPRING",
        batch_size=4,
        num_shards=1,
        pad_to_width=False,
        batch_prefix="demo-bleed",
    )

    quarantines = store.list_quarantines(summary.rule_version)
    output = {
        "command": "demo",
        "active_version": summary.rule_version,
        "checkpoint_revision": bleed_summary.active_revision,
        "main_batch_drift": round(summary.max_shard_drift, 6),
        "bleed_batch_drift": round(bleed_summary.max_shard_drift, 6),
        "quarantine_count": len(quarantines),
        "sentinel_excluded_count": summary.reconcile.sentinel_count,
        "padded_slots_zeroed": summary.reconcile.padded_count,
        "conservation_ok": summary.reconcile.conservation_ok,
        "reconcile_digest": summary.reconcile.reconcile_sha256,
        "top_ranked_brayers": list(summary.top_ranked_brayers[:3]),
    }
    store.close()
    return output


def run_bench_command(items: int, batch_size: int) -> dict:
    """Run O(N) linear scaling benchmark and emit structured diagnostics."""
    verifier = PrintVerifyService()
    report = verifier.run_linear_benchmark(items=items, batch_size=batch_size)
    verifier.store.close()
    payload = asdict(report)
    payload["command"] = "bench"
    return payload


def run_fault_replay_command() -> dict:
    """Run 5-mode equivalence replay and rule-version swap dirty-batch isolation check."""
    verifier = PrintVerifyService()
    result = verifier.run_five_mode_equivalence_replay()
    verifier.store.close()
    payload = asdict(result)
    payload["command"] = "fault-replay"
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="woodblock_ink",
        description="Pearwood woodblock printmaking ink-brayer ranking alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    demo_p = sub.add_parser("demo", help="Run full pearwood atelier ranking pipeline demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite WAL path (default :memory:)")

    bench_p = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and memory benchmark")
    bench_p.add_argument("--items", type=int, default=1000, help="Number of brayer samples")
    bench_p.add_argument("--batch-size", type=int, default=32, help="Microbatch width")

    sub.add_parser("fault-replay", help="Replay 5 execution modes and version-swap isolation")

    serve_p = sub.add_parser("serve", help="Start pure-stdlib HTTP JSON API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=18619, help="Bind port")
    serve_p.add_argument("--db", default=":memory:", help="SQLite WAL ledger path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        print(json.dumps(run_demo_command(db_path=args.db), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.subcommand == "bench":
        print(json.dumps(run_bench_command(args.items, args.batch_size), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.subcommand == "fault-replay":
        print(json.dumps(run_fault_replay_command(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.subcommand == "serve":
        server, app = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
