"""Initialize an empty database under caller-selected PostgreSQL identities."""

import argparse
import hashlib
import os
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from multimodal_embeddings_ai_inference.runtime_configuration import (
    async_capacity,
    runtime_role,
    secure_dsn,
    validate_dsn,
)

SQL_ROOT = Path(__file__).resolve().parents[1] / "src/multimodal_embeddings_ai_inference/sql"
FUNCTIONS = (
    "gateway_status(text,text)",
    "gateway_admit_controlled(text,text,text,text)",
    "coordinator_start(text,text,text,text)",
    "coordinator_touch(text,text,text,boolean)",
    "producer_begin(text,text,text,text,text,text,text,text,text)",
    "producer_complete(text,text,text,text,text,jsonb)",
    "recovery_finalize(text,text,text)",
    "recover_one()",
    "runtime_contract()",
)


def bootstrap(conn, *, owner=None, runtime=None, fresh_install=False, capacities=None):
    """Initialize a fresh schema; use the connected identity unless roles are supplied."""
    capacities = async_capacity() if capacities is None else capacities
    global_limit, client_limit = capacities
    if (
        type(global_limit) is not int
        or type(client_limit) is not int
        or not 1 <= client_limit <= global_limit <= 256
    ):
        raise ValueError("invalid async capacity")
    with conn.transaction():
        conn.execute("SET LOCAL lock_timeout='1500ms'")
        conn.execute("SET LOCAL statement_timeout='15s'")
        if not conn.execute(
            "SELECT pg_try_advisory_xact_lock(hashtext('durable_job.bootstrap'))"
        ).fetchone()[0]:
            raise ValueError("bootstrap already running")
        if conn.execute(
            "SELECT EXISTS(SELECT 1 FROM pg_namespace WHERE nspname='durable_job')"
        ).fetchone()[0]:
            raise ValueError("existing schema: do not replay migrations")
        identity = conn.execute("SELECT current_user").fetchone()[0]
        owner = owner or identity
        runtime = runtime or identity
        if owner != identity:
            conn.execute(sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(owner)))
        files = sorted(SQL_ROOT.glob("0*.sql"))
        if len(files) != 8:
            raise ValueError("incomplete schema migrations")
        for path in files:
            body = "".join(
                line
                for line in path.read_text().splitlines(keepends=True)
                if line.strip() not in ("BEGIN;", "COMMIT;")
            )
            conn.execute(body)
        conn.execute(
            "UPDATE durable_job.capacity SET global_limit=%s,client_limit=%s",
            (global_limit, client_limit),
        )
        conn.execute("REVOKE ALL ON ALL FUNCTIONS IN SCHEMA durable_job FROM PUBLIC")
        if runtime != owner:
            conn.execute(
                sql.SQL("GRANT USAGE ON SCHEMA durable_job TO {}").format(sql.Identifier(runtime))
            )
            conn.execute(
                sql.SQL("GRANT EXECUTE ON FUNCTION {} TO {}").format(
                    sql.SQL(",").join(sql.SQL("durable_job." + f) for f in FUNCTIONS),
                    sql.Identifier(runtime),
                )
            )
        if fresh_install:
            digest = hashlib.sha256(
                b"fresh installation: operator confirms no legacy jobs"
            ).hexdigest()
            conn.execute("INSERT INTO durable_job.historical_import VALUES(true,%s,0)", (digest,))
            conn.execute("UPDATE durable_job.cutover_gate SET admission_open=true WHERE singleton")
        if conn.execute("SELECT * FROM durable_job.runtime_contract()").fetchone() != (
            8,
            global_limit,
            client_limit,
            fresh_install,
        ):
            raise ValueError("unexpected runtime contract")
        if owner != identity:
            conn.execute("RESET ROLE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--owner", help="Optional existing schema owner; defaults to connection user"
    )
    parser.add_argument(
        "--fresh-install",
        action="store_true",
        help="Confirm this is a new installation with no legacy jobs",
    )
    args = parser.parse_args()
    try:
        dsn = secure_dsn(os.environ["DATABASE_URL"], production=True)
        runtime = runtime_role(dsn)
        validate_dsn(dsn, runtime, production=True)
        admin = secure_dsn(os.getenv("DATABASE_ADMIN_URL") or dsn, production=True)
        validate_dsn(admin, runtime_role(admin), production=True)
        target = conninfo_to_dict(dsn)
        admin_target = conninfo_to_dict(admin)
        if any(
            target.get(k, default) != admin_target.get(k, default)
            for k, default in (("host", ""), ("port", "5432"), ("dbname", ""))
        ):
            raise ValueError("administrator and runtime must target the same database")
        with psycopg.connect(admin, connect_timeout=15) as conn:
            if not conn.pgconn.ssl_in_use:
                raise ValueError("TLS required")
            bootstrap(conn, owner=args.owner, runtime=runtime, fresh_install=args.fresh_install)
        print("Database initialized; admission " + ("open" if args.fresh_install else "closed"))
    except Exception as exc:
        parser.exit(1, "Database initialization failed: " + type(exc).__name__ + "\n")


if __name__ == "__main__":
    main()
