"""Integration tests for astro_eyepiece CLI subcommands and ThreadingHTTPServer API."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from astro_eyepiece.cli import run_cli
from astro_eyepiece.ephem_store import EphemLedgerService, OpticRuleVersion
from astro_eyepiece.http_api import AstroEyepieceApi, create_http_server


def _batch_payload(batch_id: str = "http-b1", session_id: str = "http-s1") -> bytes:
    body = {
        "batch_id": batch_id,
        "session_id": session_id,
        "window_start_s": 1765400000,
        "window_end_s": 1765420000,
        "candidates": [
            {
                "eyepiece_sku": "TELEVUE-DELOS-12",
                "station_id": "Lijiang-240",
                "obs_epoch_s": 1765401000,
                "focal_mm": 12.0,
                "afov_deg": 72.0,
                "exit_pupil_mm": 2.4,
                "limiting_mag": 14.9,
                "seeing_arcsec": 1.4,
                "guide_rms": 0.38,
                "sky_sqm": 21.2,
            },
            {
                "eyepiece_sku": "PENTAX-XW-10",
                "station_id": "Lenghu-180",
                "obs_epoch_s": 1765401200,
                "focal_mm": 10.0,
                "afov_deg": 70.0,
                "exit_pupil_mm": 2.0,
                "limiting_mag": 15.1,
                "seeing_arcsec": 1.5,
                "guide_rms": 0.36,
                "sky_sqm": 21.0,
            },
        ],
    }
    return json.dumps(body).encode("utf-8")


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_returns_structured_diagnostics(self) -> None:
        code, payload = run_cli(["demo", "--session-id", "cli-demo-01"])
        self.assertEqual(code, 0)
        assert payload is not None
        self.assertEqual(payload["session_id"], "cli-demo-01")
        self.assertTrue(payload["reconciled"])
        self.assertIn("board_checksum", payload)

    def test_cli_bench_reports_throughput_and_memory(self) -> None:
        code, payload = run_cli(["bench", "--items", "128", "--batch-size", "16"])
        self.assertEqual(code, 0)
        assert payload is not None
        self.assertEqual(payload["item_count"], 128)
        self.assertGreater(float(payload["throughput_items_per_sec"]), 0.0)
        self.assertGreater(float(payload["peak_memory_kb"]), 0.0)

    def test_cli_fault_replay_passes_five_modes_and_isolation(self) -> None:
        code, payload = run_cli(["fault-replay", "--session-id", "cli-replay-01"])
        self.assertEqual(code, 0)
        assert payload is not None
        self.assertTrue(payload["all_modes_match"])
        self.assertTrue(payload["version_swap_isolated"])

    def test_direct_http_dispatch_rank_checkpoint_reconcile_flow(self) -> None:
        ledger = EphemLedgerService(":memory:")
        try:
            api = AstroEyepieceApi(ledger)
            st_h, body_h = api.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")

            st_r, body_r = api.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(body_r["routes"]), 6)

            st_b, body_b = api.dispatch("POST", "/api/eyepieces/rank-batches", _batch_payload())
            self.assertEqual(st_b, 200)
            self.assertTrue(body_b["accepted"])
            self.assertEqual(body_b["checkpoint_revision"], 1)

            st_c, body_c = api.dispatch("GET", "/api/eyepieces/checkpoints?session_id=http-s1")
            self.assertEqual(st_c, 200)
            self.assertEqual(body_c["revision"], 1)

            st_rec, body_rec = api.dispatch("GET", "/api/eyepieces/reconcile?session_id=http-s1")
            self.assertEqual(st_rec, 200)
            self.assertTrue(body_rec["reconciled"])
        finally:
            ledger.close()

    def test_direct_http_rollback_endpoint_isolates_version(self) -> None:
        ledger = EphemLedgerService(":memory:")
        try:
            ledger.register_version(
                OpticRuleVersion(
                    "v2.0-f4", 0.32, 0.22, 0.16, 0.25, 0.40, 1.1, 0.05, 0.2, 0.15, 19.2, status="active", created_seq=2
                )
            )
            api = AstroEyepieceApi(ledger)
            st_b, _ = api.dispatch("POST", "/api/eyepieces/rank-batches", _batch_payload("b-v2", "rb-s1"))
            self.assertEqual(st_b, 200)

            rb_req = json.dumps({"session_id": "rb-s1", "target_version_id": "v1.0-f5"}).encode("utf-8")
            st_rb, body_rb = api.dispatch("POST", "/api/eyepieces/versions/rollback", rb_req)
            self.assertEqual(st_rb, 200)
            self.assertEqual(body_rb["active_version"], "v1.0-f5")
            self.assertEqual(body_rb["retracted_batches"], 1)
        finally:
            ledger.close()

    def test_real_port_zero_threading_http_server_smoke(self) -> None:
        server, api = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/eyepieces/rank-batches",
                data=_batch_payload("live-b1", "live-s1"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["accepted"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            api.ledger.close()


if __name__ == "__main__":
    unittest.main()
