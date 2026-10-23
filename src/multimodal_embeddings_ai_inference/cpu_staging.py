"""Private CPU qualification composition. No model, volume or public server."""

import asyncio
import hashlib
import os
import re
from dataclasses import asdict

from .api import create_app
from .checkpoints import MODEL_REPOSITORIES
from .config import Settings
from .distributed_quota import RedisDistributedQuota
from .model_options import effective_encoding_profile
from .provider_authority import execute_authoritative
from .restricted_jobs import (
    Coordinator,
    CoordinatorStore,
    RecoveryStore,
    RoleDatabase,
    make_gateway,
)

# Synthetic marker, NOT an actual repository revision or model witness.
FIXTURE_REVISION = "f" * 40
FIXTURE_MODEL = "wemm-embedding-9b"


class DisabledInference:
    backend = "disabled"

    async def encode_many_profiled(self, *args, **kwargs):
        raise RuntimeError("model execution forbidden")


def check_scope(run_id):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("invalid synthetic run identity")


def settings_for(run_id, token, redis_url):
    check_scope(run_id)
    if not redis_url.startswith("rediss://"):
        raise ValueError("staging Redis TLS required")
    return Settings(
        api_token=token,
        backend="mock",
        max_async_jobs_global=3,
        max_async_jobs_per_client=2,
        distributed_rate_enabled=True,
        distributed_rate_redis_url=redis_url,
        distributed_rate_namespace="embedding-cpu-fixture:" + run_id,
        max_embeddings_per_minute=8,
        max_embeddings_per_client_per_minute=4,
        max_inflight_requests=3,
    )


def quota_for(settings, redis_client):
    return RedisDistributedQuota(
        redis_client,
        namespace=settings.distributed_rate_namespace,
        global_units_per_minute=settings.max_embeddings_per_minute,
        client_units_per_minute=settings.max_embeddings_per_client_per_minute,
        global_sync_inflight=2,
        client_sync_inflight=1,
        lease_seconds=10,
    )


def database(database_url):
    return RoleDatabase(
        database_url,
        production=True,
        capacities=(3, 2),
        connect_timeout_seconds=15,
    )


def fixture_env():
    os.environ["VISION_EMBEDDINGS_WEMM9_REVISION"] = FIXTURE_REVISION


def fixture_text(run_id, index):
    check_scope(run_id)
    if type(index) is not int or not 0 <= index < 8:
        raise ValueError("fixture index out of range")
    return f"cpu qualification {run_id} fixture {index}"


def fixture_request(run_id, index):
    return {
        "model": FIXTURE_MODEL,
        "text": fixture_text(run_id, index),
        "dimension": 64,
        "request_id": f"cpu-{run_id}-{index}",
    }


def validate_fixture(run_id, prepared_data):
    check_scope(run_id)
    if set(prepared_data) != {
        "model",
        "payload",
        "kind",
        "dimension",
        "input_sha256",
        "request_id",
        "instruction",
        "options",
    }:
        raise ValueError("invalid fixture fields")
    rid = prepared_data.get("request_id", "")
    for i in range(8):
        f = fixture_request(run_id, i)
        if rid == f["request_id"]:
            if (
                prepared_data.get("model") == FIXTURE_MODEL
                and prepared_data.get("payload") == f["text"]
                and prepared_data.get("kind") == "text"
                and prepared_data.get("dimension") == 64
                and prepared_data.get("instruction") is None
                and prepared_data.get("input_sha256")
                == hashlib.sha256(f["text"].encode()).hexdigest()
            ):
                return
    raise ValueError("only exact synthetic fixture accepted")


def make_private_api(run_id, token, database_url, redis_url, redis_client, dispatch):
    fixture_env()
    settings = settings_for(run_id, token, redis_url)

    async def guarded_dispatch(tenant, claim, prepared):
        data = asdict(prepared)
        validate_fixture(run_id, data)
        if tenant != "owner":
            raise ValueError("synthetic tenant scope mismatch")
        await dispatch(tenant, claim, data)

    app = create_app(
        settings,
        DisabledInference(),
        async_jobs=make_gateway(
            database_url=database_url,
            dispatch=guarded_dispatch,
            settings=settings,
            production=True,
            connect_timeout_seconds=15,
        ),
        distributed_quota=quota_for(settings, redis_client),
    )

    # Restrict even the in-process ASGI interface: no sync or general input.
    async def private(scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http":
            raise RuntimeError("only private HTTP fixture interface")
        allowed = (
            scope["method"] == "POST"
            and path == "/v1/embeddings/async"
            or scope["method"] == "GET"
            and path.startswith("/v1/embeddings/jobs/by-request/cpu-" + run_id + "-")
        )
        if not allowed:
            from starlette.responses import JSONResponse

            await JSONResponse({"detail": "fixture route only"}, status_code=404)(
                scope, receive, send
            )
            return
        if scope["method"] == "POST":
            import json

            try:
                raw = b""
                async with asyncio.timeout(2):
                    for _ in range(8):
                        part = await receive()
                        if part.get("type") != "http.request":
                            raise ValueError()
                        raw += part.get("body", b"")
                        if len(raw) > 1024:
                            raise ValueError()
                        if not part.get("more_body"):
                            break
                    else:
                        raise ValueError()
                body = {"type": "http.request", "body": raw, "more_body": False}
                req = json.loads(raw)
                if req not in [fixture_request(run_id, i) for i in range(8)]:
                    raise ValueError()
            except (TypeError, ValueError, TimeoutError):
                from starlette.responses import JSONResponse

                await JSONResponse({"detail": "fixture input only"}, status_code=422)(
                    scope, receive, send
                )
                return
            replayed = False

            async def replay():
                nonlocal replayed
                if replayed:
                    return await receive()
                replayed = True
                return body

            await app(scope, replay, send)
            return
        await app(scope, receive, send)

    return private


async def producer(run_id, database_url, tenant, claim, capability, prepared_data):
    fixture_env()
    validate_fixture(run_id, prepared_data)
    if tenant != "owner":
        raise ValueError("synthetic tenant scope mismatch")

    async def inert(model, items):
        if model != FIXTURE_MODEL or len(items) != 1:
            raise ValueError("fixture only")
        item = items[0]
        profile = effective_encoding_profile(
            model,
            kind=item["kind"],
            dimension=item["dimension"],
            instruction=item.get("instruction"),
            options=item.get("model_config"),
        )
        return {
            "checkpoint_identity": {
                "model": model,
                "repository": MODEL_REPOSITORIES[model][0],
                "revision": FIXTURE_REVISION,
            },
            "effective_profiles": [profile],
            "vectors": [[1.0] + [0.0] * 63],
        }

    async with asyncio.timeout(45):
        return await execute_authoritative(
            database(database_url), tenant, claim, capability, prepared_data, inert
        )


async def coordinate(run_id, database_url, tenant, claim, prepared_data, remote_producer):
    validate_fixture(run_id, prepared_data)
    if tenant != "owner":
        raise ValueError("synthetic tenant scope mismatch")
    async with asyncio.timeout(60):
        return await Coordinator(
            CoordinatorStore(database(database_url)), remote_producer, heartbeat_seconds=5
        ).run(tenant, claim)


async def recover_fixture(database_url, tenant, claim):
    # Exact claim only: never scan historical or unrelated jobs.
    async with asyncio.timeout(10):
        return await RecoveryStore(database(database_url)).recover(tenant, claim)
