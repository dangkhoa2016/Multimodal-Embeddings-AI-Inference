"""Offline key preservation for a frozen, reconciled synthetic inventory.

An inventory digest is an integrity witness, not proof of live authority.
No legacy access, no inference, no dispatch, no result or payload import.
"""

import hashlib
import json
import re
from dataclasses import dataclass

from .async_jobs import _ID_RE, job_key

HEX = re.compile(r"[0-9a-f]{64}")
TENANT = re.compile(r"(?:owner|[A-Za-z0-9][A-Za-z0-9_-]{1,63})")
MAX_RECORDS = 10000
ZERO_COUNTS = (
    "queued",
    "running",
    "unknown",
    "orphaned",
    "unresolved_claims",
    "unaccounted_keys",
    "unfenced_writers",
)


@dataclass(frozen=True)
class ImportPlan:
    snapshot_sha256: str
    rows: tuple


def inventory_digest(inventory):
    return hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def dry_run(inventory, *, expected_sha256):
    if not isinstance(inventory, dict) or set(inventory) != {
        "format",
        "frozen",
        "reconciliation_sha256",
        "counts",
        "records",
    }:
        raise ValueError("unsupported inventory structure")
    if inventory["format"] != 1 or inventory["frozen"] is not True:
        raise ValueError("frozen inventory required")
    if not isinstance(expected_sha256, str) or not HEX.fullmatch(expected_sha256):
        raise ValueError("expected digest required")
    if not isinstance(inventory["reconciliation_sha256"], str) or not HEX.fullmatch(
        inventory["reconciliation_sha256"]
    ):
        raise ValueError("reconciliation evidence required")
    counts, records = inventory["counts"], inventory["records"]
    if not isinstance(counts, dict) or set(counts) != {"accepted", *ZERO_COUNTS}:
        raise ValueError("incomplete reconciliation counts")
    if any(type(counts[k]) is not int or counts[k] != 0 for k in ZERO_COUNTS):
        raise ValueError("unresolved historical inventory")
    if (
        not isinstance(records, list)
        or type(counts["accepted"]) is not int
        or len(records) != counts["accepted"]
        or len(records) > MAX_RECORDS
    ):
        raise ValueError("inventory count mismatch")
    if inventory_digest(inventory) != expected_sha256:
        raise ValueError("inventory digest mismatch")
    rows, keys, pairs = [], set(), set()
    for r in records:
        if not isinstance(r, dict) or set(r) != {
            "job_id",
            "tenant_id",
            "request_id",
            "fingerprint",
            "terminal_state",
            "created_at",
            "updated_at",
            "evidence_sha256",
        }:
            raise ValueError("unsupported historical record")
        k, t, rid, fp, state, created, updated, evidence = (
            r[x]
            for x in (
                "job_id",
                "tenant_id",
                "request_id",
                "fingerprint",
                "terminal_state",
                "created_at",
                "updated_at",
                "evidence_sha256",
            )
        )
        if not all(isinstance(v, str) for v in (k, t, fp, state, evidence)):
            raise ValueError("invalid historical identity")
        if not TENANT.fullmatch(t) or not HEX.fullmatch(k):
            raise ValueError("ownership or stable key format mismatch")
        # Legacy records may not retain the request ID. A frozen, separately
        # verified inventory must attest the exact source key and its owner.
        # Never reverse, invent, or infer a missing request ID.
        if rid is not None and (
            not isinstance(rid, str) or not _ID_RE.fullmatch(rid) or k != job_key(rid, t)
        ):
            raise ValueError("stable key preimage mismatch")
        if not HEX.fullmatch(fp) or not HEX.fullmatch(evidence):
            raise ValueError("invalid fingerprint or terminal evidence")
        if (
            state not in ("SUCCEEDED", "FAILED")
            or type(created) is not int
            or type(updated) is not int
            or not 0 <= created <= updated <= 253402300799
        ):
            raise ValueError("nonterminal or invalid timestamps")
        if k in keys or (rid is not None and (t, rid) in pairs):
            raise ValueError("historical collision")
        keys.add(k)
        if rid is not None:
            pairs.add((t, rid))
        rows.append((k, t, rid, fp, state, created, updated, evidence))
    return ImportPlan(expected_sha256, tuple(rows))


async def import_offline(conn, inventory, *, expected_sha256):
    """One transaction on caller-owned isolated local PostgreSQL connection.

    Refuse TCP and non-idle connections. Caller must separately establish
    evidence authority; this helper cannot verify external inventory completeness.
    """
    from psycopg.pq import TransactionStatus

    plan = dry_run(inventory, expected_sha256=expected_sha256)
    if not conn.info.host.startswith("/") or conn.info.transaction_status != TransactionStatus.IDLE:
        raise ValueError("isolated Unix socket and idle connection required")
    async with conn.transaction():
        await conn.execute("SET LOCAL lock_timeout='1500ms'")
        await conn.execute("SET LOCAL statement_timeout='3000ms'")
        await conn.execute("LOCK TABLE durable_job.cutover_gate IN ACCESS EXCLUSIVE MODE")
        gate = await (
            await conn.execute(
                "SELECT admission_open FROM durable_job.cutover_gate WHERE singleton"
            )
        ).fetchone()
        version = await (
            await conn.execute("SELECT version FROM durable_job.schema_contract WHERE singleton")
        ).fetchone()
        if gate != (False,) or version != (7,):
            raise ValueError("closed schema-7 target required")
        await conn.execute(
            "LOCK TABLE durable_job.jobs,durable_job.historical_keys,"
            "durable_job.historical_import IN ACCESS EXCLUSIVE MODE"
        )
        for table in ("jobs", "historical_keys", "historical_import"):
            if await (await conn.execute(f"SELECT 1 FROM durable_job.{table} LIMIT 1")).fetchone():
                raise ValueError("nonempty target; no overwrite or replay")
        async with conn.cursor() as cur:
            if plan.rows:
                await cur.executemany(
                    "INSERT INTO durable_job.historical_keys VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                    plan.rows,
                )
            await cur.execute(
                "INSERT INTO durable_job.historical_import VALUES(true,%s,%s)",
                (plan.snapshot_sha256, len(plan.rows)),
            )
            await cur.execute("SELECT count(*) FROM durable_job.historical_keys")
            if await cur.fetchone() != (len(plan.rows),):
                raise ValueError("import count mismatch")
    return len(plan.rows)
