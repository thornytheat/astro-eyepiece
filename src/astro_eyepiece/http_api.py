"""Standard-library ThreadingHTTPServer and JSON router for astro_eyepiece."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from astro_eyepiece.ephem_store.contracts import (
    OptimisticLockError,
    PayloadConflictError,
    VersionMismatchError,
)
from astro_eyepiece.ephem_store.service import EphemLedgerService
from astro_eyepiece.frame_catalog.contracts import (
    EyepieceCandidate,
    NightWindowSpec,
    PartitionPlan,
)
from astro_eyepiece.frame_catalog.service import FrameCatalogService
from astro_eyepiece.mount_ranker.service import MountRankerService
from astro_eyepiece.optic_replay.service import OpticReplayService
from astro_eyepiece.seeing_guard.service import SeeingGuardService

ROUTE_TABLE = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness probe and active focal-ratio rule version"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "POST", "path": "/api/eyepieces/rank-batches", "summary": "Ingest, scale, merge, gate, and commit eyepiece candidate batch"},
    {"method": "GET", "path": "/api/eyepieces/checkpoints", "summary": "Fetch optimistically locked weight checkpoint for a session"},
    {"method": "POST", "path": "/api/eyepieces/versions/rollback", "summary": "Atomically roll back rule version and isolate stale batches"},
    {"method": "GET", "path": "/api/eyepieces/reconcile", "summary": "Generate session ledger and ranking reconciliation report"},
)


class AstroEyepieceApi:
    """Stateless JSON dispatcher backed by persistent SQLite WAL ledger and ranking services."""

    def __init__(self, ledger: EphemLedgerService) -> None:
        self.ledger = ledger
        self.catalog = FrameCatalogService()
        self.ranker = MountRankerService(ledger)
        self.guard = SeeingGuardService(ledger, self.ranker)
        self.replay = OpticReplayService(ledger)

    def dispatch(self, method: str, raw_path: str, raw_body: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper = method.upper()

        try:
            if upper == "GET" and path == "/healthz":
                active = self.ledger.get_active_version()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "active_version": active.version_id,
                    "db_mode": "memory" if self.ledger.db_path == ":memory:" else "sqlite_wal",
                }
            if upper == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}
            if upper == "POST" and path == "/api/eyepieces/rank-batches":
                payload = self._decode_json(raw_body)
                return self._handle_rank_batch(payload)
            if upper == "GET" and path == "/api/eyepieces/checkpoints":
                return self._handle_get_checkpoint(query)
            if upper == "POST" and path == "/api/eyepieces/versions/rollback":
                payload = self._decode_json(raw_body)
                return self._handle_rollback(payload)
            if upper == "GET" and path == "/api/eyepieces/reconcile":
                return self._handle_reconcile(query)
            return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {upper} {path}"}
        except (VersionMismatchError, OptimisticLockError, PayloadConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}
        except (ValueError, KeyError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

    def _decode_json(self, raw_body: bytes) -> dict[str, Any]:
        if not raw_body:
            raise ValueError("Request body must be non-empty JSON object")
        data = json.loads(raw_body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _handle_rank_batch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(payload["batch_id"])
        session_id = str(payload["session_id"])
        active_rule = self.ledger.get_active_version()
        requested_ver = str(payload.get("version_id") or active_rule.version_id)
        rule = self.ledger.assert_active_version(requested_ver)

        window = NightWindowSpec(
            window_start_s=int(payload["window_start_s"]),
            window_end_s=int(payload["window_end_s"]),
            max_shard_slots=int(payload.get("max_shard_slots", 8)),
        )
        raw_cands = payload.get("candidates", [])
        if not isinstance(raw_cands, list) or not raw_cands:
            raise ValueError("candidates must be a non-empty list")

        candidates = [
            EyepieceCandidate(
                eyepiece_sku=str(item["eyepiece_sku"]),
                station_id=str(item["station_id"]),
                session_id=session_id,
                obs_epoch_s=int(item["obs_epoch_s"]),
                focal_mm=float(item["focal_mm"]),
                afov_deg=float(item["afov_deg"]),
                exit_pupil_mm=float(item["exit_pupil_mm"]),
                limiting_mag=float(item["limiting_mag"]),
                seeing_arcsec=float(item["seeing_arcsec"]),
                guide_rms=float(item["guide_rms"]),
                sky_sqm=float(item["sky_sqm"]),
                is_padding=bool(item.get("is_padding", False)),
                cloud_obscured=bool(item.get("cloud_obscured", False)),
                is_late_review=bool(item.get("is_late_review", False)),
            )
            for item in raw_cands
        ]
        mode = str(payload.get("partition_mode", "padded_station_shards"))
        plan = PartitionPlan(
            mode=mode,
            microbatch_size=int(payload.get("microbatch_size", 4)),
            pad_to_slots=int(payload.get("pad_to_slots", window.max_shard_slots)),
        )
        board, shard_count = self.replay.execute_rank_mode(candidates, session_id, rule, window, plan)
        digest = self.catalog.batch_payload_digest(candidates)
        outcome = self.guard.gate_and_commit_board(
            batch_id=batch_id,
            board=board,
            payload_digest=digest,
            is_late_review=bool(payload.get("is_late_review", False)),
            window_closed=bool(payload.get("window_closed", False)),
        )
        return HTTPStatus.OK, {
            "batch_id": outcome.batch_id,
            "session_id": outcome.session_id,
            "version_id": outcome.version_id,
            "accepted": outcome.accepted,
            "commit_status": outcome.commit_status,
            "checkpoint_revision": outcome.checkpoint_revision,
            "shard_count": shard_count,
            "board_checksum": board.board_checksum,
            "aggregate_score": board.aggregate_score_str,
            "items": [asdict(item) for item in board.items],
            "quarantine": asdict(outcome.quarantine),
            "drift": asdict(outcome.drift),
        }

    def _handle_get_checkpoint(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        session_id = (query.get("session_id") or [""])[0].strip()
        if not session_id:
            raise ValueError("Missing required query parameter: session_id")
        ckpt = self.ledger.get_checkpoint(session_id)
        if ckpt is None:
            return HTTPStatus.NOT_FOUND, {"error": f"No checkpoint found for session {session_id}"}
        return HTTPStatus.OK, asdict(ckpt)

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session_id = str(payload["session_id"])
        target_version = str(payload["target_version_id"])
        outcome = self.guard.rollback_and_isolate(session_id=session_id, target_version_id=target_version)
        return HTTPStatus.OK, asdict(outcome)

    def _handle_reconcile(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        session_id = (query.get("session_id") or [""])[0].strip()
        if not session_id:
            raise ValueError("Missing required query parameter: session_id")
        report = self.replay.reconcile_session(session_id)
        return HTTPStatus.OK, asdict(report)


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18616,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, AstroEyepieceApi]:
    """Instantiate a ThreadingHTTPServer bound to the requested host and port."""
    ledger = EphemLedgerService(db_path=db_path)
    api = AstroEyepieceApi(ledger)

    class RequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, body = api.dispatch("GET", self.path)
            self._write_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status, body = api.dispatch("POST", self.path, raw)
            self._write_json(status, body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _write_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer((host, port), RequestHandler)
    return server, api
