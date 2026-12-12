"""Command-line entry point for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import Sequence

from astro_eyepiece.ephem_store.service import EphemLedgerService
from astro_eyepiece.http_api import create_http_server
from astro_eyepiece.optic_replay.service import OpticReplayService


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with demo, bench, fault-replay, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="astro_eyepiece",
        description="Deep-sky equatorial mount guiding eyepiece microbatch ranking & numerical alignment CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_cmd = subparsers.add_parser("demo", help="Run end-to-end guiding eyepiece ranking demo")
    demo_cmd.add_argument("--db", default=":memory:", help="SQLite database path (default :memory:)")
    demo_cmd.add_argument("--session-id", default="demo-ngc7000", help="Observing session identifier")

    bench_cmd = subparsers.add_parser("bench", help="Run O(N) throughput, P95 latency, and memory benchmark")
    bench_cmd.add_argument("--items", type=int, default=1000, help="Candidate observation count")
    bench_cmd.add_argument("--batch-size", type=int, default=32, help="Microbatch size")

    replay_cmd = subparsers.add_parser(
        "fault-replay",
        help="Replay 5 execution modes and verify version-swap isolation and light-pollution quarantine",
    )
    replay_cmd.add_argument("--db", default=":memory:", help="SQLite database path (default :memory:)")
    replay_cmd.add_argument("--session-id", default="night-replay-01", help="Replay session identifier")

    serve_cmd = subparsers.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=18616, help="Bind port")
    serve_cmd.add_argument(
        "--db",
        default=os.environ.get("ASTRO_EYEPIECE_DB", ":memory:"),
        help="SQLite database path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object] | None]:
    """Execute a CLI subcommand and return (exit_code, optional_json_payload)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        ledger = EphemLedgerService(db_path=args.db)
        try:
            replay = OpticReplayService(ledger)
            report = asdict(replay.run_demo_pipeline(session_id=args.session_id))
            return 0, report
        finally:
            ledger.close()

    if args.command == "bench":
        ledger = EphemLedgerService(db_path=":memory:")
        try:
            replay = OpticReplayService(ledger)
            metrics = asdict(replay.run_benchmark(items=args.items, batch_size=args.batch_size))
            return 0, metrics
        finally:
            ledger.close()

    if args.command == "fault-replay":
        ledger = EphemLedgerService(db_path=args.db)
        try:
            replay = OpticReplayService(ledger)
            report = asdict(replay.run_five_mode_replay(session_id=args.session_id))
            ok = bool(report["all_modes_match"]) and bool(report["version_swap_isolated"])
            return (0 if ok else 1), report
        finally:
            ledger.close()

    if args.command == "serve":
        server, api = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": server.server_address[1],
                        "db_path": args.db,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            api.ledger.close()
        return 0, None

    return 2, {"error": f"Unsupported command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point printing structured JSON to stdout."""
    code, payload = run_cli(argv)
    if payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
