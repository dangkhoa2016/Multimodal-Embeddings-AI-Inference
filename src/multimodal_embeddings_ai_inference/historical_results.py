"""Result-preserving import, only for a frozen, externally reconciled inventory.

No provider reads, no payload replay and no fabricated outcomes. Source authority
and complete writer fencing remain external prerequisites. The local importer
intentionally refuses TCP; production transport requires a separate reviewed binding.
"""

import hashlib
import math
import re

from psycopg.pq import TransactionStatus
from psycopg.types.json import Jsonb

from .async_jobs import job_key
from .catalog import CATALOG, supported_dimension
from .historical_registry import ImportPlan, dry_run, inventory_digest
from .schemas import EmbeddingResponse


def full_plan(inventory, *, expected_sha256):
    if not isinstance(inventory, dict) or inventory.get("format") != 2:
        raise ValueError("full-result inventory required")
    if inventory_digest(inventory) != expected_sha256:
        raise ValueError("snapshot digest mismatch")
    records = inventory.get("records")
    if not isinstance(records, list) or any(
        not isinstance(r, dict) or "result" not in r for r in records
    ):
        raise ValueError("exact result field required")
    key_inventory = {
        **inventory,
        "format": 1,
        "records": [{k: v for k, v in r.items() if k != "result"} for r in records],
    }
    keys = dry_run(key_inventory, expected_sha256=inventory_digest(key_inventory))
    rows = []
    for key, record in zip(keys.rows, records, strict=True):
        result = record["result"]
        if key[4] == "FAILED":
            if result is not None:
                raise ValueError("failed result must be null")
        else:
            if not isinstance(result, dict):
                raise ValueError("successful result required")
            parsed = EmbeddingResponse.model_validate(result)
            # Preserve the original result, including original numeric values; never
            # silently normalize or discard unexpected fields from historical data.
            if set(result) != set(EmbeddingResponse.model_fields):
                raise ValueError("unrecognized historical result shape")
            if (
                parsed.model not in CATALOG
                or parsed.repository != CATALOG[parsed.model].repository
                or not re.fullmatch(r"[0-9a-f]{40}", parsed.revision)
                or not re.fullmatch(r"[0-9a-f]{64}", parsed.input_sha256)
                or parsed.backend != "modal"
                or type(result["dimension"]) is not int
                or not supported_dimension(CATALOG[parsed.model], parsed.dimension)
                or type(result["normalized"]) is not bool
                or not isinstance(result["vector"], list)
                or len(result["vector"]) != parsed.dimension
                or not all(type(x) in (int, float) and math.isfinite(x) for x in result["vector"])
                or not math.isfinite(parsed.elapsed_ms)
                or parsed.elapsed_ms < 0
            ):
                raise ValueError("historical result identity or vector mismatch")
            norm = math.hypot(*result["vector"])
            if (
                not math.isfinite(norm)
                or norm <= 1e-9
                or (parsed.normalized and abs(norm - 1) >= 0.001)
            ):
                raise ValueError("historical vector norm mismatch")
            if (
                not parsed.request_id
                or job_key(parsed.request_id, key[1]) != key[0]
                or (key[2] is not None and parsed.request_id != key[2])
            ):
                raise ValueError("historical result request identity mismatch")
            # The old fingerprint binds modality. Result does not expose modality;
            # exactly one of the two possible fingerprints must match, without
            # inventing original text/image bytes or altering the response.
            matches = 0
            for kind in ("text", "image"):
                material = "|".join(
                    (
                        parsed.model,
                        parsed.revision,
                        parsed.input_sha256,
                        kind,
                        str(parsed.dimension),
                        parsed.embedding_metadata.config_sha256,
                    )
                )
                matches += hashlib.sha256(material.encode()).hexdigest() == key[3]
            if matches != 1:
                raise ValueError("historical result fingerprint mismatch")
        rows.append((*key, result))
    return ImportPlan(expected_sha256, tuple(rows))


async def import_full_offline(conn, inventory, *, expected_sha256):
    plan = full_plan(inventory, expected_sha256=expected_sha256)
    if not conn.info.host.startswith("/") or conn.info.transaction_status != TransactionStatus.IDLE:
        raise ValueError("isolated Unix socket and idle connection required")
    async with conn.transaction():
        await conn.execute("SET LOCAL lock_timeout='1500ms'")
        await conn.execute("SET LOCAL statement_timeout='3000ms'")
        await conn.execute(
            "LOCK TABLE durable_job.cutover_gate,durable_job.schema_contract,"
            "durable_job.jobs,durable_job.claims,durable_job.outcomes,durable_job.cleanup,"
            "durable_job.historical_keys,durable_job.historical_import IN ACCESS EXCLUSIVE MODE"
        )
        gate = await (
            await conn.execute(
                "SELECT admission_open FROM durable_job.cutover_gate WHERE singleton"
            )
        ).fetchone()
        version = await (
            await conn.execute("SELECT version FROM durable_job.schema_contract WHERE singleton")
        ).fetchone()
        if gate != (False,) or version != (8,):
            raise ValueError("closed schema-8 target required")
        for name in (
            "jobs",
            "claims",
            "outcomes",
            "cleanup",
            "historical_keys",
            "historical_import",
        ):
            if await (await conn.execute(f"SELECT 1 FROM durable_job.{name} LIMIT 1")).fetchone():
                raise ValueError("nonempty target; no overwrite or replay")
        async with conn.cursor() as cur:
            if plan.rows:
                await cur.executemany(
                    "INSERT INTO durable_job.historical_keys VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    [(*r[:-1], Jsonb(r[-1]) if r[-1] is not None else None) for r in plan.rows],
                )
            await cur.execute(
                "SELECT job_id,result FROM durable_job.historical_keys ORDER BY job_id"
            )
            actual = await cur.fetchall()
            expected = sorted((r[0], r[-1]) for r in plan.rows)
            if actual != expected:
                raise ValueError("historical result readback mismatch")
            await cur.execute(
                "INSERT INTO durable_job.historical_import VALUES(true,%s,%s)",
                (plan.snapshot_sha256, len(plan.rows)),
            )
    return len(plan.rows)
