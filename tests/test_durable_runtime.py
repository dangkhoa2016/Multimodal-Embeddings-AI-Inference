"""Offline regressions for the durable runtime; all records and I/O are synthetic."""

import asyncio
import copy
import hashlib
import time
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import psycopg
import pytest
from fastapi import HTTPException
from psycopg.pq import TransactionStatus

from multimodal_embeddings_ai_inference import cpu_staging
from multimodal_embeddings_ai_inference.async_jobs import build_response, fingerprint, job_key
from multimodal_embeddings_ai_inference.config import Settings
from multimodal_embeddings_ai_inference.historical_registry import (
    ZERO_COUNTS,
    dry_run,
    import_offline,
    inventory_digest,
)
from multimodal_embeddings_ai_inference.historical_results import full_plan, import_full_offline
from multimodal_embeddings_ai_inference.restricted_jobs import (
    RUNTIME_FUNCTIONS,
    Coordinator,
    CoordinatorStore,
    GatewayStore,
    RecoveryStore,
    RoleDatabase,
    make_gateway,
)
from multimodal_embeddings_ai_inference.runtime_configuration import (
    async_capacity,
    require_least_privilege,
    secure_dsn,
    validate_dsn,
    validate_secret_name,
)
from multimodal_embeddings_ai_inference.transactional_jobs import Claim, TransactionalAsyncJobs
from multimodal_embeddings_ai_inference.validation import Prepared

REV = "a" * 40
RUN = "b" * 32
TOKEN = "synthetic-offline-test-token"
LOCAL_DSN = "host=/tmp user=dj_gateway dbname=fixture"
TLS_DSN = (
    "host=db.example.invalid user=dj_gateway dbname=fixture sslmode=verify-full sslrootcert=/ca"
)
REDIS = "rediss://example.invalid:6380/0"


def fixture(rid="synthetic-request-001", *, dimension=1024, text="synthetic fixture"):
    return Prepared(
        "wemm-embedding-9b",
        text,
        "text",
        dimension,
        hashlib.sha256(text.encode()).hexdigest(),
        rid,
    )


@pytest.fixture
def inventory(monkeypatch):
    monkeypatch.setenv("VISION_EMBEDDINGS_WEMM9_REVISION", REV)
    records = []
    for rid, tenant, state in (
        ("synthetic-request-001", "owner", "SUCCEEDED"),
        ("synthetic-request-002", "clientA", "FAILED"),
    ):
        p = fixture(rid)
        records.append(
            dict(
                job_id=job_key(rid, tenant),
                tenant_id=tenant,
                request_id=rid,
                fingerprint=fingerprint(p),
                terminal_state=state,
                created_at=100,
                updated_at=101,
                evidence_sha256="c" * 64,
                result=build_response(p, [1.0] + [0.0] * 1023, None, 1.25, "modal")
                if state == "SUCCEEDED"
                else None,
            )
        )
    return dict(
        format=2,
        frozen=True,
        reconciliation_sha256="d" * 64,
        counts={"accepted": 2, **dict.fromkeys(ZERO_COUNTS, 0)},
        records=records,
    )


def key_only(inv):
    return {
        **inv,
        "format": 1,
        "records": [{k: v for k, v in r.items() if k != "result"} for r in inv["records"]],
    }


def test_historical_exact_result_and_nullable_preimage(inventory):
    inventory["records"][0]["request_id"] = None
    plan = full_plan(inventory, expected_sha256=inventory_digest(inventory))
    assert plan.rows[0][-1] == inventory["records"][0]["result"]
    assert plan.rows[0][2] is None
    assert plan.rows[1][-1] is None
    keys = key_only(inventory)
    assert dry_run(keys, expected_sha256=inventory_digest(keys)).rows == tuple(
        row[:-1] for row in plan.rows
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format", 3),
        ("frozen", False),
        ("reconciliation_sha256", "bad"),
        ("counts", {}),
        ("records", []),
    ],
)
def test_historical_invalid_envelope(inventory, field, value):
    inventory[field] = value
    with pytest.raises(ValueError):
        full_plan(inventory, expected_sha256=inventory_digest(inventory))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("job_id", "f" * 64),
        ("tenant_id", "bad tenant"),
        ("request_id", 8),
        ("fingerprint", "bad"),
        ("terminal_state", "RUNNING"),
        ("updated_at", 99),
        ("evidence_sha256", False),
        ("unexpected", 1),
    ],
)
def test_historical_invalid_key_record(inventory, field, value):
    inventory["records"][0][field] = value
    with pytest.raises(ValueError):
        full_plan(inventory, expected_sha256=inventory_digest(inventory))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("vector", [1.0]),
        ("vector", [0.0] * 1024),
        ("vector", [2.0] + [0.0] * 1023),
        ("backend", "mock"),
        ("request_id", "different-request"),
        ("revision", "e" * 40),
        ("repository", "invalid/repository"),
        ("unexpected", "value"),
    ],
)
def test_historical_invalid_result(inventory, field, value):
    inventory["records"][0]["result"][field] = value
    with pytest.raises(ValueError):
        full_plan(inventory, expected_sha256=inventory_digest(inventory))


def test_historical_rejects_unresolved_duplicate_and_wrong_digest(inventory):
    for key in ZERO_COUNTS:
        bad = copy.deepcopy(inventory)
        bad["counts"][key] = 1
        with pytest.raises(ValueError):
            full_plan(bad, expected_sha256=inventory_digest(bad))
    bad = copy.deepcopy(inventory)
    bad["records"][1] = bad["records"][0]
    with pytest.raises(ValueError, match="collision"):
        full_plan(bad, expected_sha256=inventory_digest(bad))
    with pytest.raises(ValueError, match="digest"):
        full_plan(inventory, expected_sha256="e" * 64)
    bad = copy.deepcopy(inventory)
    bad["records"][1]["result"] = {}
    with pytest.raises(ValueError, match="failed result"):
        full_plan(bad, expected_sha256=inventory_digest(bad))


class Cursor:
    def __init__(self, row=None, rows=None):
        self.row = row
        self.rows = rows

    async def fetchone(self):
        return self.row

    async def fetchall(self):
        return self.rows


class ImportConnection:
    """Scripted database interface; tests SQL ordering, not PostgreSQL semantics."""

    def __init__(self, version, rows, *, host="/tmp", gate=False, nonempty=False):
        self.info = SimpleNamespace(host=host, transaction_status=TransactionStatus.IDLE)
        self.version, self.rows, self.gate = version, rows, gate
        self.nonempty = nonempty
        self.statements = []
        self.inserts = []
        self.transaction_ctx = MagicMock()
        self.transaction_ctx.__aenter__ = AsyncMock(return_value=self)
        self.transaction_ctx.__aexit__ = AsyncMock(return_value=False)

    def transaction(self):
        return self.transaction_ctx

    def cursor(self):
        return self.transaction_ctx

    async def execute(self, query, params=None):
        self.statements.append((query, params))
        if "SELECT admission_open" in query:
            return Cursor((self.gate,))
        if "SELECT version" in query:
            return Cursor((self.version,))
        if "SELECT 1 FROM" in query:
            return Cursor((1,) if self.nonempty else None)
        if "SELECT count(*)" in query:
            return Cursor((len(self.rows),))
        if "SELECT job_id,result" in query:
            return Cursor(rows=sorted((r[0], r[-1]) for r in self.rows))
        return Cursor()

    async def executemany(self, query, rows):
        self.inserts.append((query, rows))

    async def fetchone(self):
        return (len(self.rows),)

    async def fetchall(self):
        return sorted((r[0], r[-1]) for r in self.rows)


@pytest.mark.parametrize("version", [7, 8])
def test_import_sql_scope_and_seal(inventory, version):
    inv = inventory if version == 8 else key_only(inventory)
    digest = inventory_digest(inv)
    plan = (
        full_plan(inv, expected_sha256=digest)
        if version == 8
        else dry_run(inv, expected_sha256=digest)
    )
    conn = ImportConnection(version, plan.rows)
    importer = import_full_offline if version == 8 else import_offline
    assert asyncio.run(importer(conn, inv, expected_sha256=digest)) == 2
    assert len(conn.inserts) == 1
    seals = [(q, p) for q, p in conn.statements if "INSERT INTO durable_job.historical_import" in q]
    assert len(seals) == 1 and seals[0][1] == (digest, 2)
    assert any("ACCESS EXCLUSIVE" in q for q, _ in conn.statements)
    assert all("UPDATE durable_job.cutover_gate" not in q for q, _ in conn.statements)


@pytest.mark.parametrize("version", [7, 8])
@pytest.mark.parametrize("fault", ["tcp", "wrong_version", "gate", "nonempty"])
def test_import_rejects_unsafe_target(inventory, version, fault):
    inv = inventory if version == 8 else key_only(inventory)
    importer = import_full_offline if version == 8 else import_offline
    conn = ImportConnection(
        9 if fault == "wrong_version" else version,
        (),
        host="db.example.invalid" if fault == "tcp" else "/tmp",
        gate=fault == "gate",
        nonempty=fault == "nonempty",
    )
    with pytest.raises(ValueError):
        asyncio.run(importer(conn, inv, expected_sha256=inventory_digest(inv)))
    assert not conn.inserts
    assert not any("INSERT INTO durable_job.historical_import" in q for q, _ in conn.statements)


@pytest.mark.parametrize(
    ("dsn", "role", "production"),
    [
        (LOCAL_DSN, "other", False),
        ("not-a-connection-string", "dj_gateway", False),
        ("host=/tmp user=wrong dbname=fixture", "dj_gateway", False),
        ("host=/tmp,/other user=dj_gateway dbname=fixture", "dj_gateway", False),
        (LOCAL_DSN, "dj_gateway", True),
        (TLS_DSN, "dj_gateway", False),
        (TLS_DSN.replace("verify-full", "require"), "dj_gateway", True),
    ],
)
def test_runtime_dsn_rejections(dsn, role, production):
    with pytest.raises(ValueError):
        validate_dsn(dsn, role, production=production)


def test_runtime_configuration_and_gateway_binding():
    assert validate_dsn(LOCAL_DSN, "dj_gateway", production=False) is None
    assert validate_dsn(TLS_DSN, "dj_gateway", production=True) is None
    assert validate_secret_name("fixture-binding") is None
    for value in ("", " blank", None):
        with pytest.raises(ValueError):
            validate_secret_name(value)
    for timeout in (0, 16, True):
        with pytest.raises(ValueError):
            RoleDatabase(LOCAL_DSN, connect_timeout_seconds=timeout)
    assert RoleDatabase(TLS_DSN, production=True).role == "dj_gateway"
    assert (
        RoleDatabase(TLS_DSN.replace("dj_gateway", "embedding_user"), production=True).role
        == "embedding_user"
    )
    with pytest.raises(ValueError):
        make_gateway(database_url=TLS_DSN, dispatch=AsyncMock(), production=True)
    g = make_gateway(
        database_url=TLS_DSN,
        dispatch=AsyncMock(),
        production=True,
        settings=Settings(api_token=TOKEN, max_async_jobs_global=3, max_async_jobs_per_client=2),
    )
    assert g.store.db.capacities == (3, 2)
    assert g.store.db.role == "dj_gateway"
    other = make_gateway(
        database_url=TLS_DSN.replace("dj_gateway", "custom_runtime"),
        dispatch=AsyncMock(),
        production=True,
        settings=Settings(api_token=TOKEN, max_async_jobs_global=3, max_async_jobs_per_client=2),
    )
    assert other.store.db.role == "custom_runtime"


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "tls",
        "role",
        "schema",
        "capacity",
        "owner_member",
        "raw_access",
        "function_owner",
        "schema_create",
        "db_create",
        "executable",
        "missing_function",
        "no_usage",
        "wrong_identity",
    ],
)
def test_runtime_connection_attestation(monkeypatch, fault):
    row = dict(
        role="chosen_runtime",
        session_role="chosen_runtime",
        schema_usage=True,
        owner_member=False,
        schema_create=False,
        db_create=False,
        raw_access=False,
        function_owner=False,
        executable=sorted(RUNTIME_FUNCTIONS),
        rolsuper=False,
        rolcreaterole=False,
        rolcreatedb=False,
        rolreplication=False,
        rolbypassrls=False,
    )
    if fault == "role":
        row["rolsuper"] = True
    if fault in ("owner_member", "raw_access", "function_owner", "schema_create", "db_create"):
        row[fault] = True
    if fault == "executable":
        row[fault].append("gateway_admit")
    if fault == "missing_function":
        row["executable"].remove("gateway_status")
    if fault == "no_usage":
        row["schema_usage"] = False
    if fault == "wrong_identity":
        row["session_role"] = "other"
    contract = dict(
        schema_version=7 if fault == "schema" else 8,
        global_limit=4 if fault == "capacity" else 3,
        client_limit=2,
    )
    conn = MagicMock()
    conn.pgconn.ssl_in_use = fault != "tls"
    conn.execute = AsyncMock(side_effect=[Cursor(row), Cursor(contract), Cursor({"ok": True})])
    conn.close = AsyncMock()
    conn.commit = AsyncMock()
    conn.__aenter__ = AsyncMock(return_value=conn)
    conn.__aexit__ = AsyncMock(return_value=False)
    connector = AsyncMock(return_value=conn)
    monkeypatch.setattr(psycopg.AsyncConnection, "connect", connector)
    db = RoleDatabase(
        TLS_DSN.replace("dj_gateway", "chosen_runtime"),
        production=True,
        capacities=(3, 2),
        least_privilege=True,
    )
    if fault:
        with pytest.raises(ValueError):
            asyncio.run(db.connect())
        conn.close.assert_awaited_once()
        conn.commit.assert_not_awaited()
    else:
        assert asyncio.run(db.one("SELECT fixture")) == {"ok": True}
        conn.commit.assert_awaited_once()
        assert connector.call_args.kwargs["connect_timeout"] == 3


@pytest.mark.parametrize(
    ("disposition", "status"),
    [
        ("HOLD", 503),
        ("HISTORICAL", 503),
        ("NOT_FOUND", 404),
        ("CONFLICT", 409),
        ("FULL", 429),
    ],
)
def test_gateway_admission_dispositions(disposition, status):
    db = SimpleNamespace(one=AsyncMock(return_value={"disposition": disposition}))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(GatewayStore(db).admit("owner", "key", "fp"))
    assert exc.value.status_code == status


def test_gateway_claim_and_recovery_store():
    async def scenario():
        db = SimpleNamespace(
            one=AsyncMock(
                side_effect=[
                    {"state": "FAILED"},
                    {"disposition": "CREATED", "acquisition": "a"},
                    {"disposition": "EXISTING", "acquisition": "a"},
                    {"disposition": "invalid"},
                    {"won": True},
                    {"won": False},
                    None,
                    None,
                    {"disposition": "FINALIZED"},
                    {"disposition": "DEFERRED"},
                    {"disposition": "EMPTY"},
                    psycopg.Error("synthetic timeout"),
                ]
            )
        )
        gateway = GatewayStore(db)
        assert await gateway.status("owner", "key") == {"state": "FAILED"}
        claim = await gateway.admit("owner", "key", "fp")
        assert claim.created and claim.acquisition == "a"
        assert not (await gateway.admit("owner", "key", "fp")).created
        with pytest.raises(RuntimeError):
            await gateway.admit("owner", "key", "fp")
        store = CoordinatorStore(db)
        assert len(await store.start("owner", claim)) == 64
        assert await store.start("owner", claim) is None
        await store.heartbeat("owner", claim)
        await store.unknown("owner", claim)
        recovery = RecoveryStore(db)
        assert await recovery.recover("owner", claim) == "FINALIZED"
        assert await recovery.pass_once() == dict(FINALIZED=0, DEFERRED=1, EMPTY=1, UNCERTAIN=0)
        assert (await recovery.pass_once())["UNCERTAIN"] == 1
        with pytest.raises(ValueError):
            await recovery.pass_once(limit=9)

    asyncio.run(scenario())


@pytest.mark.parametrize("ack", [True, False, None, RuntimeError("synthetic ACK loss")])
def test_coordinator_receipt_outcome(ack):
    store = SimpleNamespace(
        start=AsyncMock(return_value="cap"), heartbeat=AsyncMock(), unknown=AsyncMock()
    )
    producer = AsyncMock(side_effect=ack if isinstance(ack, Exception) else None, return_value=ack)
    claim = Claim("key", "acq", True)
    assert asyncio.run(Coordinator(store, producer).run("owner", claim)) is (ack is True)
    assert store.unknown.await_count == int(ack is not True)
    store.start.return_value = None
    producer.reset_mock()
    assert asyncio.run(Coordinator(store, producer).run("owner", claim)) is False
    producer.assert_not_awaited()


def test_transactional_idempotency_uncertain_dispatch_and_status(monkeypatch):
    monkeypatch.setenv("VISION_EMBEDDINGS_WEMM9_REVISION", REV)
    p = fixture()
    key = job_key(p.request_id)
    now = int(time.time())
    row = dict(state="QUEUED", fingerprint=fingerprint(p), created_at=now, updated_at=now)
    store = SimpleNamespace(
        status=AsyncMock(side_effect=[None, row, row, row]),
        admit=AsyncMock(return_value=Claim(key, "acq", True)),
    )
    dispatch = AsyncMock(side_effect=RuntimeError("synthetic lost ACK"))
    quota = SimpleNamespace(acquire=MagicMock(), release=MagicMock())
    distributed = SimpleNamespace(admit=AsyncMock())
    gateway = TransactionalAsyncJobs(store, dispatch)

    async def scenario():
        value, code = await gateway.submit(p, quota, distributed_quota=distributed)
        assert code == 202 and value["job_id"] == key
        assert await gateway.submit(p, quota) == (value, code)
        assert await gateway.status_by_request(p.request_id) == (value, code)
        assert dispatch.await_count == store.admit.await_count == 1
        assert quota.acquire.call_count == quota.release.call_count == 1
        assert distributed.admit.await_count == 1
        with pytest.raises(HTTPException) as exc:
            await gateway.status("invalid")
        assert exc.value.status_code == 404
        with pytest.raises(HTTPException):
            await gateway.status_by_request("short")
        store.status.side_effect = None
        store.status.return_value = None
        with pytest.raises(HTTPException) as exc:
            await gateway.status(key)
        assert exc.value.status_code == 404
        store.status.side_effect = RuntimeError("synthetic DB unavailable")
        with pytest.raises(HTTPException) as exc:
            await gateway.status(key)
        assert exc.value.status_code == 503
        with pytest.raises(HTTPException) as exc:
            await gateway.submit(p, quota)
        assert exc.value.status_code == 503
        store.status.side_effect = None
        store.status.return_value = {**row, "fingerprint": "other"}
        with pytest.raises(HTTPException) as exc:
            await gateway.submit(p, quota)
        assert exc.value.status_code == 409
        store.status.return_value = None
        store.admit.side_effect = RuntimeError("synthetic admission failure")
        with pytest.raises(HTTPException) as exc:
            await gateway.submit(p, quota)
        assert exc.value.status_code == 503
        assert quota.acquire.call_count == quota.release.call_count

    asyncio.run(scenario())


def test_cpu_staging_exact_fixture_and_disabled_inference(monkeypatch):
    monkeypatch.setenv("VISION_EMBEDDINGS_WEMM9_REVISION", REV)
    req = cpu_staging.fixture_request(RUN, 0)
    p = fixture(req["request_id"], dimension=64, text=req["text"])
    data = asdict(p)
    cpu_staging.validate_fixture(RUN, data)
    for bad in (
        {**data, "extra": 1},
        {**data, "payload": "other"},
        {**data, "request_id": "unrelated"},
    ):
        with pytest.raises(ValueError):
            cpu_staging.validate_fixture(RUN, bad)
    with pytest.raises(ValueError):
        cpu_staging.fixture_text(RUN, 8)
    with pytest.raises(ValueError):
        cpu_staging.fixture_text("bad", 0)
    with pytest.raises(ValueError):
        cpu_staging.settings_for(RUN, TOKEN, "redis://example.invalid")
    settings = cpu_staging.settings_for(RUN, TOKEN, REDIS)
    assert settings.backend == "mock" and settings.max_async_jobs_global == 3
    assert cpu_staging.database(TLS_DSN).capacities == (3, 2)
    assert (
        cpu_staging.quota_for(settings, object()).namespace == settings.distributed_rate_namespace
    )
    cpu_staging.fixture_env()
    with pytest.raises(RuntimeError):
        asyncio.run(cpu_staging.DisabledInference().encode_many_profiled())


def test_private_cpu_fixture_http_boundary(monkeypatch):
    monkeypatch.setenv("VISION_EMBEDDINGS_WEMM9_REVISION", REV)
    req = cpu_staging.fixture_request(RUN, 0)
    p = fixture(req["request_id"], dimension=64, text=req["text"])
    received = []
    dispatcher = AsyncMock()

    def make_gateway_fake(**kwargs):
        received.append(kwargs["dispatch"])
        return object()

    async def fake_app(scope, receive, send):
        if scope["method"] == "POST":
            assert (await receive())["type"] == "http.request"
        await send({"type": "http.response.start", "status": 202, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    monkeypatch.setattr(cpu_staging, "make_gateway", make_gateway_fake)
    monkeypatch.setattr(cpu_staging, "create_app", lambda *a, **k: fake_app)
    app = cpu_staging.make_private_api(RUN, TOKEN, TLS_DSN, REDIS, object(), dispatcher)

    async def scenario():
        claim = Claim(job_key(p.request_id), "acq", True)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://fixture.invalid"
        ) as client:
            assert (await client.post("/v1/embeddings", json=req)).status_code == 404
            assert (await client.post("/v1/embeddings/async", json={})).status_code == 422
            assert (await client.post("/v1/embeddings/async", json=req)).status_code == 202
            path = "/v1/embeddings/jobs/by-request/" + p.request_id
            assert (await client.get(path)).status_code == 202
        await received[0]("owner", claim, p)
        dispatcher.assert_awaited_once_with("owner", claim, asdict(p))
        with pytest.raises(ValueError):
            await received[0]("clientA", claim, p)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "fault", [None, "missing_function", "identity", "schema", "capacity", "tls"]
)
def test_owner_connection_is_supported_without_username_exception(monkeypatch, fault):
    # Synthetic provider owner, deliberately not the name of a specific managed service.
    row = dict(
        role="arbitrary_owner",
        session_role="arbitrary_owner",
        schema_usage=True,
        owner_member=True,
        raw_access=True,
        function_owner=True,
        db_create=True,
        schema_create=True,
        rolcreaterole=True,
        rolcreatedb=True,
        rolsuper=False,
        rolreplication=False,
        rolbypassrls=False,
        executable=sorted((*RUNTIME_FUNCTIONS, "gateway_admit")),
    )
    if fault == "missing_function":
        row["executable"].remove("gateway_status")
    if fault == "identity":
        row["session_role"] = "unexpected_user"
    contract = dict(
        schema_version=7 if fault == "schema" else 8,
        global_limit=8 if fault == "capacity" else 7,
        client_limit=4,
    )
    conn = MagicMock()
    conn.pgconn.ssl_in_use = fault != "tls"
    conn.execute = AsyncMock(side_effect=[Cursor(row), Cursor(contract)])
    conn.close = AsyncMock()
    conn.commit = AsyncMock()
    monkeypatch.setattr(psycopg.AsyncConnection, "connect", AsyncMock(return_value=conn))
    db = RoleDatabase(
        TLS_DSN.replace("dj_gateway", "arbitrary_owner"), production=True, capacities=(7, 4)
    )
    if fault:
        with pytest.raises(ValueError):
            asyncio.run(db.connect())
        conn.close.assert_awaited_once()
        conn.commit.assert_not_awaited()
    else:
        assert asyncio.run(db.connect()) is conn
        conn.commit.assert_awaited_once()


def test_deployment_settings_and_secure_dsn_defaults(monkeypatch):
    from psycopg.conninfo import conninfo_to_dict

    monkeypatch.setenv("VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL", "11")
    monkeypatch.setenv("VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT", "5")
    monkeypatch.setenv("VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE", "0")
    assert async_capacity() == (11, 5)
    assert require_least_privilege() is False
    monkeypatch.setenv("VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE", "1")
    assert require_least_privilege() is True
    monkeypatch.setenv("VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE", "invalid")
    with pytest.raises(ValueError):
        require_least_privilege()
    monkeypatch.setenv("VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT", "12")
    with pytest.raises(ValueError):
        async_capacity()
    params = conninfo_to_dict(
        secure_dsn("host=db.example.invalid user=custom_owner dbname=fixture", production=True)
    )
    assert params["user"] == "custom_owner"
    assert params["sslmode"] == "verify-full" and params["sslrootcert"]
    explicit = conninfo_to_dict(secure_dsn(TLS_DSN, production=True))
    assert explicit["sslrootcert"] == "/ca"
    assert secure_dsn(LOCAL_DSN, production=False) == LOCAL_DSN
