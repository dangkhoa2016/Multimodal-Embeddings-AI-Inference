"""Transactional runtime using the configured database identity."""

import asyncio
import secrets
import uuid
from dataclasses import dataclass, field

import psycopg
from fastapi import HTTPException
from psycopg.rows import dict_row

from .runtime_configuration import SCHEMA_VERSION, runtime_role, secure_dsn, validate_dsn
from .transactional_jobs import Claim, TransactionalAsyncJobs

RUNTIME_FUNCTIONS = (
    "gateway_status",
    "gateway_admit_controlled",
    "coordinator_start",
    "coordinator_touch",
    "producer_begin",
    "producer_complete",
    "recovery_finalize",
    "recover_one",
    "runtime_contract",
)


@dataclass(frozen=True)
class RoleDatabase:
    dsn: str = field(repr=False)

    role: str | None = None
    production: bool = False
    capacities: tuple[int, int] | None = None
    connect_timeout_seconds: int = 3
    least_privilege: bool = False

    def __post_init__(self):
        if (
            type(self.connect_timeout_seconds) is not int
            or not 1 <= self.connect_timeout_seconds <= 15
        ):
            raise ValueError("invalid database connect timeout")
        if self.production and self.role is None:
            object.__setattr__(self, "role", runtime_role(self.dsn))
        if self.role is not None:
            object.__setattr__(self, "dsn", secure_dsn(self.dsn, production=self.production))
            validate_dsn(self.dsn, self.role, production=self.production)
        if type(self.least_privilege) is not bool:
            raise ValueError("least_privilege must be boolean")

    async def connect(self):
        conn = await psycopg.AsyncConnection.connect(
            self.dsn,
            connect_timeout=self.connect_timeout_seconds,
            row_factory=dict_row,
            options="-c statement_timeout=3000 -c lock_timeout=1500",
        )
        if self.role is None:
            return conn
        try:
            if self.production and not conn.pgconn.ssl_in_use:
                raise ValueError("TLS connection required")
            row = await (
                await conn.execute(
                    "SELECT current_user AS role,session_user AS session_role,"
                    " has_schema_privilege(current_user,n.oid,'USAGE') AS schema_usage,"
                    " pg_has_role(current_user,n.nspowner,'MEMBER') AS owner_member,"
                    " has_schema_privilege(current_user,n.oid,'CREATE') AS schema_create,"
                    " has_database_privilege(current_user,current_database(),'CREATE')"
                    " AS db_create,"
                    " EXISTS(SELECT 1 FROM pg_class c WHERE c.relnamespace=n.oid"
                    " AND c.relkind IN ('r','p','v','m','f','S') AND ("
                    " pg_has_role(current_user,c.relowner,'MEMBER') OR"
                    " CASE WHEN c.relkind='S' THEN"
                    " has_sequence_privilege(current_user,c.oid,'USAGE,SELECT,UPDATE')"
                    " ELSE has_table_privilege(current_user,c.oid,"
                    " 'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER') OR"
                    " has_any_column_privilege(current_user,c.oid,"
                    " 'SELECT,INSERT,UPDATE,REFERENCES')"
                    " END)) AS raw_access,"
                    " EXISTS(SELECT 1 FROM pg_proc p WHERE p.pronamespace=n.oid"
                    " AND pg_has_role(current_user,p.proowner,'MEMBER')) AS function_owner,"
                    " (SELECT array_agg(p.proname::text ORDER BY p.proname) FROM pg_proc p"
                    " WHERE p.pronamespace=n.oid AND has_function_privilege("
                    " current_user,p.oid,'EXECUTE')) AS executable,"
                    " r.rolsuper,r.rolcreaterole,r.rolcreatedb,r.rolreplication,r.rolbypassrls"
                    " FROM pg_roles r CROSS JOIN pg_namespace n"
                    " WHERE r.rolname=current_user AND n.nspname='durable_job'"
                )
            ).fetchone()
            if (
                row is None
                or row["role"] != self.role
                or row["session_role"] != self.role
                or not row["schema_usage"]
                or not set(RUNTIME_FUNCTIONS).issubset(row["executable"] or ())
            ):
                raise ValueError("runtime identity or required privileges mismatch")
            if self.least_privilege and (
                any(
                    row[k]
                    for k in (
                        "owner_member",
                        "schema_create",
                        "db_create",
                        "raw_access",
                        "function_owner",
                        "rolsuper",
                        "rolcreaterole",
                        "rolcreatedb",
                        "rolreplication",
                        "rolbypassrls",
                    )
                )
                or row["executable"] != sorted(RUNTIME_FUNCTIONS)
            ):
                raise ValueError("least-privilege policy mismatch")
            contract = await (
                await conn.execute("SELECT * FROM durable_job.runtime_contract()")
            ).fetchone()
            if contract is None or contract["schema_version"] != SCHEMA_VERSION:
                raise ValueError("schema contract mismatch")
            if self.capacities is not None and self.capacities != (
                contract["global_limit"],
                contract["client_limit"],
            ):
                raise ValueError("capacity contract mismatch")
            await conn.commit()
            return conn
        except BaseException:
            await conn.close()
            raise

    async def one(self, query, args=()):
        async with await self.connect() as conn:
            cursor = await conn.execute(query, args)
            return await cursor.fetchone()


async def sync_admission_open(db, *, capacities=None):
    # No caching: query the durable control plane for each new sync admission.
    # A closed gate does not cancel work already admitted.
    row = await db.one("SELECT * FROM durable_job.runtime_contract()")
    return (
        isinstance(row, dict)
        and row.get("schema_version") == SCHEMA_VERSION
        and type(row.get("global_limit")) is int
        and type(row.get("client_limit")) is int
        and 1 <= row["client_limit"] <= row["global_limit"] <= 256
        and (capacities is None or capacities == (row["global_limit"], row["client_limit"]))
        and row.get("admission_open") is True
    )


class GatewayStore:
    def __init__(self, db):
        self.db = db

    async def status(self, tenant, key):
        return await self.db.one("SELECT * FROM durable_job.gateway_status(%s,%s)", (tenant, key))

    async def admit(self, tenant, key, fp):
        row = await self.db.one(
            "SELECT * FROM durable_job.gateway_admit_controlled(%s,%s,%s,%s)",
            (tenant, key, fp, str(uuid.uuid4())),
        )
        decision = row["disposition"]
        if decision in ("HOLD", "HISTORICAL"):
            raise HTTPException(503, "Async admission on hold")
        if decision == "NOT_FOUND":
            raise HTTPException(404, "Job not found")
        if decision == "CONFLICT":
            raise HTTPException(409, "request_id already used for different input or profile")
        if decision == "FULL":
            raise HTTPException(
                429, "Async outstanding job limit reached", headers={"Retry-After": "3"}
            )
        if decision not in ("CREATED", "EXISTING"):
            raise RuntimeError("unexpected admission disposition")
        return Claim(key, row["acquisition"], decision == "CREATED")


class CoordinatorStore:
    def __init__(self, db):
        self.db = db

    async def start(self, tenant, claim):
        cap = secrets.token_hex(32)
        row = await self.db.one(
            "SELECT durable_job.coordinator_start(%s,%s,%s,%s) AS won",
            (tenant, claim.job_id, claim.acquisition, cap),
        )
        return cap if row["won"] else None

    async def heartbeat(self, tenant, claim):
        await self.db.one(
            "SELECT durable_job.coordinator_touch(%s,%s,%s,false)",
            (tenant, claim.job_id, claim.acquisition),
        )

    async def unknown(self, tenant, claim):
        await self.db.one(
            "SELECT durable_job.coordinator_touch(%s,%s,%s,true)",
            (tenant, claim.job_id, claim.acquisition),
        )


class RecoveryStore:
    def __init__(self, db):
        self.db = db

    async def recover(self, tenant, claim):
        row = await self.db.one(
            "SELECT durable_job.recovery_finalize(%s,%s,%s) AS disposition",
            (tenant, claim.job_id, claim.acquisition),
        )
        return row["disposition"]

    async def pass_once(self, *, limit=8, seconds=10):
        if type(limit) is not int or not 1 <= limit <= 8 or not 0 < seconds <= 10:
            raise ValueError("invalid recovery budget")
        tally = {"FINALIZED": 0, "DEFERRED": 0, "EMPTY": 0, "UNCERTAIN": 0}
        try:
            async with asyncio.timeout(seconds):
                for _ in range(limit):
                    row = await self.db.one("SELECT durable_job.recover_one() AS disposition")
                    d = row["disposition"]
                    if d not in ("FINALIZED", "DEFERRED", "EMPTY"):
                        raise RuntimeError("unexpected recovery disposition")
                    tally[d] += 1
                    if d == "EMPTY":
                        break
        except (TimeoutError, psycopg.Error):
            # A lost COMMIT acknowledgement is not a new outcome.
            # Return bounded uncertainty, no retries within this pass.
            tally["UNCERTAIN"] += 1
        return tally


def make_gateway(
    *,
    database_url,
    dispatch,
    settings=None,
    production=False,
    connect_timeout_seconds=3,
    least_privilege=False,
):
    """Use the configured identity; gateway still requires capacity contract."""
    if production and settings is None:
        raise ValueError("gateway capacity contract required")
    caps = (
        None
        if settings is None
        else (settings.max_async_jobs_global, settings.max_async_jobs_per_client)
    )
    db = RoleDatabase(
        database_url,
        role=runtime_role(database_url) if settings is not None or production else None,
        production=production,
        capacities=caps,
        connect_timeout_seconds=connect_timeout_seconds,
        least_privilege=least_privilege,
    )
    return TransactionalAsyncJobs(GatewayStore(db), dispatch)


class Coordinator:
    """Coordinator orchestration; shared database identity is not component isolation."""

    def __init__(self, store, producer, *, heartbeat_seconds=30):
        self.store, self.producer = store, producer
        self.heartbeat_seconds = heartbeat_seconds

    async def run(self, tenant, claim):
        cap = await self.store.start(tenant, claim)
        if cap is None:
            return False
        stop = asyncio.Event()

        async def monitor():
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), self.heartbeat_seconds)
                except TimeoutError:
                    try:
                        await self.store.heartbeat(tenant, claim)
                    except Exception:
                        pass

        task = asyncio.create_task(monitor())
        try:
            # Producer is responsible for committing its own definitive receipt.
            ack = await self.producer(tenant, claim, cap)
            if ack is not True:
                raise RuntimeError("producer receipt acknowledgement uncertain")
        except asyncio.CancelledError:
            # Preserve RUNNING; stale public status becomes INDETERMINATE.
            raise
        except Exception:
            try:
                await self.store.unknown(tenant, claim)
            except Exception:
                pass  # Receipt, if committed, remains authoritative.
            return False
        finally:
            stop.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        # Independent bounded recovery process will finalize committed receipts.
        return True
