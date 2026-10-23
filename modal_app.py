"""Modal composition for the durable multimodal embedding runtime."""

import os
import time
import uuid
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
# Non-secret deployment settings are resolved once, then propagated to each image.
# Workspace and environment default to the active Modal CLI context.
DEPLOY_CONFIG = {
    key: os.getenv(key, default)
    for key, default in {
        "VISION_EMBEDDINGS_MODAL_ENVIRONMENT": "",
        "VISION_EMBEDDINGS_MODAL_APP_NAME": "multimodal-embeddings-ai-inference",
        "VISION_EMBEDDINGS_QWEN_VOLUME_NAME": "multimodal-embeddings-qwen-weights",
        "VISION_EMBEDDINGS_WEMM_VOLUME_NAME": "multimodal-embeddings-wemm-weights",
        "VISION_EMBEDDINGS_DB_SECRET_NAME": "multimodal-embeddings-durable-db",
        "VISION_EMBEDDINGS_REDIS_SECRET_NAME": "multimodal-embeddings-durable-redis",
        "VISION_EMBEDDINGS_API_SECRET_NAME": os.getenv(
            "VISION_EMBEDDINGS_MODAL_SECRET_NAME", "multimodal-embeddings-api"
        ),
        "VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE": "0",
        "VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL": "3",
        "VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT": "2",
        "VISION_EMBEDDINGS_RATE_REDIS_NAMESPACE": "multimodal-embeddings-durable-v8",
        "VISION_EMBEDDINGS_GATEWAY_MAX_CONTAINERS": "1",
        "VISION_EMBEDDINGS_GATEWAY_MAX_INPUTS": "16",
        "VISION_EMBEDDINGS_GPU_TYPE": "L40S",
        "VISION_EMBEDDINGS_GPU_CPU": "8",
        "VISION_EMBEDDINGS_GPU_MEMORY_MIB": "65536",
        "VISION_EMBEDDINGS_GPU_MAX_CONTAINERS": "1",
        "VISION_EMBEDDINGS_GPU_STARTUP_TIMEOUT": "180",
        "VISION_EMBEDDINGS_GPU_MODEL_STARTUP_TIMEOUT": "900",
        "VISION_EMBEDDINGS_GPU_SCALEDOWN_SECONDS": "180",
        "VISION_EMBEDDINGS_GPU_TIMEOUT": "1800",
        "VISION_EMBEDDINGS_COORDINATOR_CPU": "0.5",
        "VISION_EMBEDDINGS_COORDINATOR_MEMORY_MIB": "512",
        "VISION_EMBEDDINGS_COORDINATOR_MAX_CONTAINERS": "2",
        "VISION_EMBEDDINGS_COORDINATOR_TIMEOUT": "3600",
        "VISION_EMBEDDINGS_RECOVERY_INTERVAL_SECONDS": "30",
        "VISION_EMBEDDINGS_RECOVERY_TIMEOUT": "20",
        "VISION_EMBEDDINGS_GATEWAY_TIMEOUT": "1800",
    }.items()
}
DEFAULT_PINS = {
    "VISION_EMBEDDINGS_QWEN8_REVISION": "2c4565515e0f265c6511776e7193b22c0968ddc7",
    "VISION_EMBEDDINGS_WEMM9_REVISION": "00c52839de57a6d4fd5b78cf5522ccf0ac8ea482",
}
PINS = {key: os.getenv(key, default) for key, default in DEFAULT_PINS.items()}
if any(
    len(value) != 40 or any(ch not in "0123456789abcdef" for ch in value) for value in PINS.values()
):
    raise ValueError("model revisions must be immutable commit hashes")
MODEL_ENV = DEPLOY_CONFIG["VISION_EMBEDDINGS_MODAL_ENVIRONMENT"] or None
app = modal.App(DEPLOY_CONFIG["VISION_EMBEDDINGS_MODAL_APP_NAME"])
qwen_volume = modal.Volume.from_name(
    DEPLOY_CONFIG["VISION_EMBEDDINGS_QWEN_VOLUME_NAME"],
    environment_name=MODEL_ENV,
    create_if_missing=False,
)
wemm_volume = modal.Volume.from_name(
    DEPLOY_CONFIG["VISION_EMBEDDINGS_WEMM_VOLUME_NAME"],
    environment_name=MODEL_ENV,
    create_if_missing=False,
)
gpu_type = DEPLOY_CONFIG["VISION_EMBEDDINGS_GPU_TYPE"]
gpu_cpu = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GPU_CPU"])
gpu_memory = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GPU_MEMORY_MIB"])
gpu_max_containers = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GPU_MAX_CONTAINERS"])
gpu_startup_timeout = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GPU_STARTUP_TIMEOUT"])
gpu_model_startup_timeout = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GPU_MODEL_STARTUP_TIMEOUT"])
gpu_scaledown = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GPU_SCALEDOWN_SECONDS"])
gpu_timeout = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GPU_TIMEOUT"])
coordinator_cpu = float(DEPLOY_CONFIG["VISION_EMBEDDINGS_COORDINATOR_CPU"])
coordinator_memory = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_COORDINATOR_MEMORY_MIB"])
coordinator_max_containers = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_COORDINATOR_MAX_CONTAINERS"])
coordinator_timeout = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_COORDINATOR_TIMEOUT"])
recovery_interval = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_RECOVERY_INTERVAL_SECONDS"])
recovery_timeout = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_RECOVERY_TIMEOUT"])
gateway_timeout = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GATEWAY_TIMEOUT"])
gateway_max_containers = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GATEWAY_MAX_CONTAINERS"])
gateway_max_inputs = int(DEPLOY_CONFIG["VISION_EMBEDDINGS_GATEWAY_MAX_INPUTS"])
base_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "fastapi==0.162.2",
    "pydantic==2.14.3",
    "numpy==2.3.5",
    "pillow==12.3.0",
)
common_env = {
    **DEPLOY_CONFIG,
    **PINS,
    "PYTHONPATH": "/opt/embedding-src",
    "VISION_EMBEDDINGS_BACKEND": "modal",
    "VISION_EMBEDDINGS_MODEL_ROOT": "/models/checkpoints",
    "HF_HUB_OFFLINE": "1",
}
qwen_image = (
    base_image.add_local_file(
        str(ROOT / "constraints" / "gpu-qwen.txt"), remote_path="/opt/gpu-qwen.txt", copy=True
    )
    .apt_install("git")
    .run_commands(
        "python -m venv /opt/venv-qwen",
        "/opt/venv-qwen/bin/pip install --no-cache-dir -r /opt/gpu-qwen.txt",
        (
            "git init /opt/Qwen3-VL-Embedding && cd /opt/Qwen3-VL-Embedding && "
            "git remote add origin https://github.com/QwenLM/Qwen3-VL-Embedding.git && "
            "git fetch --depth 1 origin 393e2978d27852b0d0230d6994f37f9c15bed73c && "
            "git checkout --detach FETCH_HEAD"
        ),
    )
    .env({**common_env, "VISION_EMBEDDINGS_QWEN_SOURCE_PATH": "/opt/Qwen3-VL-Embedding"})
    .add_local_dir(str(ROOT / "src"), remote_path="/opt/embedding-src")
    .add_local_python_source("modal_app")
)
wemm_image = (
    base_image.add_local_file(
        str(ROOT / "constraints" / "gpu-wemm.txt"), remote_path="/opt/gpu-wemm.txt", copy=True
    )
    .run_commands(
        "python -m venv /opt/venv-wemm",
        "/opt/venv-wemm/bin/pip install --no-cache-dir -r /opt/gpu-wemm.txt",
    )
    .env(common_env)
    .add_local_dir(str(ROOT / "src"), remote_path="/opt/embedding-src")
    .add_local_python_source("modal_app")
)


@app.cls(
    gpu=gpu_type,
    cpu=(gpu_cpu, gpu_cpu),
    memory=(gpu_memory, gpu_memory),
    retries=0,
    serialized=False,
    include_source=False,
    startup_timeout=gpu_startup_timeout,
    image=qwen_image,
    env=PINS,
    volumes={"/models": qwen_volume.read_only()},
    min_containers=0,
    max_containers=gpu_max_containers,
    scaledown_window=gpu_scaledown,
    timeout=gpu_timeout,
)
class QwenL40SGpu:
    @modal.enter()
    def initialize(self):
        from multimodal_embeddings_ai_inference.gpu_supervisor import ModelSupervisor

        self.supervisor = ModelSupervisor(
            python_paths={"qwen3-vl-embedding-8b": "/opt/venv-qwen/bin/python"},
            startup_timeout=gpu_model_startup_timeout,
        )
        self.gpu_worker_id = uuid.uuid4().hex

    @modal.method()
    def encode_many(self, model_id: str, items: list[dict]) -> dict:
        if model_id != "qwen3-vl-embedding-8b":
            raise ValueError("This worker only serves Qwen3-VL-Embedding-8B")
        started = time.perf_counter()
        result = self.supervisor.encode_many_profiled(model_id, items)
        result["timing"]["gpu_worker_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        result["timing"]["gpu_worker_id"] = self.gpu_worker_id
        return result

    @modal.exit()
    def cleanup(self):
        self.supervisor.close()


@app.cls(
    gpu=gpu_type,
    cpu=(gpu_cpu, gpu_cpu),
    memory=(gpu_memory, gpu_memory),
    retries=0,
    serialized=False,
    include_source=False,
    startup_timeout=gpu_startup_timeout,
    image=wemm_image,
    env=PINS,
    volumes={"/models": wemm_volume.read_only()},
    min_containers=0,
    max_containers=gpu_max_containers,
    scaledown_window=gpu_scaledown,
    timeout=gpu_timeout,
)
class WeMML40SGpu:
    @modal.enter()
    def initialize(self):
        from multimodal_embeddings_ai_inference.gpu_supervisor import ModelSupervisor

        self.supervisor = ModelSupervisor(
            python_paths={"wemm-embedding-9b": "/opt/venv-wemm/bin/python"},
            startup_timeout=gpu_model_startup_timeout,
        )
        self.gpu_worker_id = uuid.uuid4().hex

    @modal.method()
    def encode_many(self, model_id: str, items: list[dict]) -> dict:
        if model_id != "wemm-embedding-9b":
            raise ValueError("This worker only serves WeMM-Embedding-9B")
        started = time.perf_counter()
        result = self.supervisor.encode_many_profiled(model_id, items)
        result["timing"]["gpu_worker_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        result["timing"]["gpu_worker_id"] = self.gpu_worker_id
        return result

    @modal.exit()
    def cleanup(self):
        self.supervisor.close()


# Credentials remain in named secrets, never in deployment settings or image layers.
db_name = DEPLOY_CONFIG["VISION_EMBEDDINGS_DB_SECRET_NAME"]
redis_name = DEPLOY_CONFIG["VISION_EMBEDDINGS_REDIS_SECRET_NAME"]
api_name = DEPLOY_CONFIG["VISION_EMBEDDINGS_API_SECRET_NAME"]
db_secret = modal.Secret.from_name(db_name, environment_name=MODEL_ENV)
redis_secret = modal.Secret.from_name(redis_name, environment_name=MODEL_ENV)
gateway_secret = modal.Secret.from_name(api_name, environment_name=MODEL_ENV)
gateway_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi==0.162.2",
        "pydantic==2.14.3",
        "numpy==2.3.5",
        "pillow==12.3.0",
        "uvicorn==0.55.0",
        "psycopg[binary]==3.2.13",
        "certifi==2026.10.23",
        "redis==6.4.0",
        "httpx==0.28.1",
        extra_options="--only-binary=:all: --timeout 10 --retries 0",
    )
    .env({**common_env, **PINS})
    .add_local_dir(str(ROOT / "src"), remote_path="/opt/embedding-src")
    .add_local_python_source("modal_app")
)


def workers():
    return {"qwen3-vl-embedding-8b": QwenL40SGpu(), "wemm-embedding-9b": WeMML40SGpu()}


def database():
    from multimodal_embeddings_ai_inference.restricted_jobs import RoleDatabase
    from multimodal_embeddings_ai_inference.runtime_configuration import (
        async_capacity,
        require_least_privilege,
    )

    os.environ.update(DEPLOY_CONFIG)
    return RoleDatabase(
        os.environ["DATABASE_URL"],
        production=True,
        capacities=async_capacity(),
        least_privilege=require_least_privilege(),
        connect_timeout_seconds=15,
    )


@app.function(
    image=gateway_image,
    secrets=[db_secret],
    cpu=(coordinator_cpu, coordinator_cpu),
    memory=(coordinator_memory, coordinator_memory),
    min_containers=0,
    max_containers=coordinator_max_containers,
    timeout=coordinator_timeout,
    retries=0,
    serialized=False,
    include_source=False,
)
async def run_embedding_job(tenant, job_id, acquisition, prepared_data):
    from multimodal_embeddings_ai_inference.gpu_runtime import DurableGpuRuntime
    from multimodal_embeddings_ai_inference.transactional_jobs import Claim

    runtime = DurableGpuRuntime(database(), workers())
    claim = Claim(job_id, acquisition, False)

    async def producer(t, c, cap, data):
        return await runtime.produce(t, c, cap, data)

    ack = await runtime.coordinate(tenant, claim, prepared_data, producer)
    if ack is not True:
        return False
    return await runtime.recover(tenant, claim) in ("FINALIZED", "ALREADY_FINALIZED")


@app.function(
    image=gateway_image,
    secrets=[db_secret],
    schedule=modal.Period(seconds=recovery_interval),
    timeout=recovery_timeout,
    max_containers=1,
    retries=0,
    serialized=False,
    include_source=False,
)
async def recover_embedding_jobs():
    from multimodal_embeddings_ai_inference.restricted_jobs import RecoveryStore

    return await RecoveryStore(database()).pass_once()


@app.function(
    image=gateway_image,
    secrets=[gateway_secret, db_secret, redis_secret],
    min_containers=0,
    max_containers=gateway_max_containers,
    timeout=gateway_timeout,
    serialized=False,
    include_source=False,
)
@modal.concurrent(max_inputs=gateway_max_inputs)
@modal.asgi_app()
def api_entrypoint():
    from dataclasses import asdict

    from redis.asyncio import Redis
    from redis.backoff import NoBackoff
    from redis.retry import Retry

    from multimodal_embeddings_ai_inference.api import create_app
    from multimodal_embeddings_ai_inference.config import Settings
    from multimodal_embeddings_ai_inference.distributed_quota import RedisDistributedQuota
    from multimodal_embeddings_ai_inference.restricted_jobs import make_gateway, sync_admission_open
    from multimodal_embeddings_ai_inference.runtime_configuration import (
        async_capacity,
        require_least_privilege,
    )
    from multimodal_embeddings_ai_inference.service import InferenceService

    # Deployment settings take precedence over legacy API secret configuration.
    os.environ.update(
        {
            **DEPLOY_CONFIG,
            **PINS,
            "VISION_EMBEDDINGS_BACKEND": "modal",
            "VISION_EMBEDDINGS_DISTRIBUTED_RATE_LIMIT": "1",
        }
    )
    settings = Settings.from_env()
    if (
        settings.backend != "modal"
        or not settings.distributed_rate_enabled
        or not settings.distributed_rate_redis_url.startswith("rediss://")
        or (settings.max_async_jobs_global, settings.max_async_jobs_per_client) != async_capacity()
        or settings.max_inflight_requests >= gateway_max_inputs
    ):
        raise ValueError("production configuration contract mismatch")
    redis = Redis.from_url(
        settings.distributed_rate_redis_url,
        ssl_cert_reqs="required",
        ssl_check_hostname=True,
        socket_connect_timeout=2,
        socket_timeout=3,
        retry=Retry(NoBackoff(), 0),
        retry_on_timeout=False,
    )
    quota = RedisDistributedQuota(
        redis,
        namespace=settings.distributed_rate_namespace,
        global_units_per_minute=settings.max_embeddings_per_minute,
        client_units_per_minute=settings.max_embeddings_per_client_per_minute,
        global_sync_inflight=settings.max_distributed_sync_inflight,
        client_sync_inflight=settings.max_distributed_client_sync_inflight,
        lease_seconds=int(settings.inference_timeout_seconds) + 60,
    )

    async def dispatch(tenant, claim, prepared):
        await run_embedding_job.spawn.aio(tenant, claim.job_id, claim.acquisition, asdict(prepared))

    jobs = make_gateway(
        database_url=os.environ["DATABASE_URL"],
        dispatch=dispatch,
        settings=settings,
        production=True,
        connect_timeout_seconds=15,
        least_privilege=require_least_privilege(),
    )
    sync_db = database()

    async def admit_sync():
        return await sync_admission_open(sync_db, capacities=async_capacity())

    return create_app(
        settings,
        InferenceService("modal", workers()),
        async_jobs=jobs,
        distributed_quota=quota,
        sync_admission_guard=admit_sync,
    )
