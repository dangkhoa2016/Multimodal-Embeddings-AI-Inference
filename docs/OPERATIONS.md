# Modal deployment and operations

> **Current architecture:** PostgreSQL stores jobs and results; Redis provides distributed admission. Modal Dict is relevant only to legacy upgrades. See [durable storage](DURABLE_PRODUCTION.md).

🌐 Language / Ngôn ngữ: **English** | [Tiếng Việt](OPERATIONS.vi.md)

Follow the steps below to deploy and operate the **Multimodal Embeddings AI Inference API** on Modal.

## Deployment scope and business adoption

This is an operator-managed reference backend for individual and self-hosted
inference use, rather than a turnkey multi-user or enterprise SaaS platform.
Per-client keys, job ownership and optional shared gateway limits authenticate
API callers; they do not provide end-user identities, organization accounts,
role-based authorization, per-tenant billing or contractual service guarantees.
Do not treat an API client ID as an independently managed enterprise tenant.

Business or shared-service adopters must design and verify their own identity
and tenant boundaries, authenticated ingress, per-client quotas and spending
allocation, centralized audit/monitoring, incident response and operational
recovery. Apply the [security checklist](SECURITY.md#production-operator-checklist)
and the workspace budget/spend limits below before opening the API to external
callers. The project's MIT license permits reuse, but production suitability
depends on each deployment and the separate model/dependency licenses.

### Operator quick navigation

| Your task | Start with | GPU/Secret impact |
| --- | --- | --- |
| Deploy from scratch | [First-time checklist](#first-time-deployment-prerequisites-and-order) | Downloads/builds may cost; GPU checks require explicit approval |
| Prepare model checkpoints | [Download and pin checkpoints](#download-and-pin-checkpoints) | Remote CPU/storage |
| Configure API, database and Redis Secrets | [Configure authentication](#configure-authentication) | Creates or updates Secrets only by deliberate operator action |
| Add or rotate client keys | [Per-client keys](#optional-multi-client-api-keys-and-durable-async-admission) | Offline staging first; Secret rollout is manual |
| Scale CPU gateways | [Distributed rate limiting](#distributed-rate-limiting-and-gateway-overload-protection) | Requires shared Redis/Valkey and operator-controlled deploy |
| Verify a deployment | [Deployment checks](#check-the-deployment) | Includes separately approved billable GPU tests |
| Investigate uncertain async work | [Controlled reconciliation](#controlled-reconciliation-for-overdue-async-jobs) | GET/read-only first; never automatically retry GPU |

The [root README](../README.md) explains the API and local mock quickstart; this guide is for **operators**. The [API contract](API_CONTRACT.md) and [client integration guide](CLIENT_INTEGRATION.md) are for applications consuming a deployed endpoint.

### Configuration reference

The included `.env.example` is a local mock starter, not a complete production
configuration. For multi-client or multi-gateway deployments, consult the
[client key setup](#optional-multi-client-api-keys-and-durable-async-admission)
and [distributed rate limit setup](#distributed-rate-limiting-and-gateway-overload-protection).
The corresponding defaults in `Settings.from_env()` are:


The table below describes local Settings defaults. Modal has different defaults for global async capacity (3) and Redis namespace (explicit overrides still apply); distributed admission is mandatory; see [deployment settings](DURABLE_PRODUCTION.md).

| Setting | Default |
| --- | --- |
| `VISION_EMBEDDINGS_CLIENT_KEY_HASHES_JSON` | `{}` |
| `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL` | `8` |
| `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT` | `2` |
| `VISION_EMBEDDINGS_MAX_CLIENT_EMBEDDINGS_PER_MINUTE` | `60` |
| `VISION_EMBEDDINGS_MAX_BODY_REQUESTS` | `8` |
| `VISION_EMBEDDINGS_DISTRIBUTED_RATE_LIMIT` | Auto when unset/empty; explicitly `0` in `.env.example` |
| `REDIS_URL` | Unset |
| `VISION_EMBEDDINGS_RATE_REDIS_NAMESPACE` | `multimodal-embeddings-v1` |
| `VISION_EMBEDDINGS_MAX_DISTRIBUTED_SYNC_INFLIGHT` | `4` |
| `VISION_EMBEDDINGS_MAX_DISTRIBUTED_CLIENT_SYNC_INFLIGHT` | `2` |
| `VISION_EMBEDDINGS_GATEWAY_MAX_CONTAINERS` | `1` (deploy-time) |

## Security and operational telemetry

Use authenticated `GET /v1/ops/metrics` with the **owner token** for
per-gateway response counts (especially HTTP 401/429/503), uptime and
observed async job states. These counters reset after restart and do
not query Redis or PostgreSQL. They do **not** give the number of active
GPU jobs across all workers; for that, reconcile the job store and Modal
execution logs with spending records. Keep responses private. Run the
offline audit without GPU or cloud credentials:

```bash
python scripts/security_audit.py
python -m pytest -q tests/test_security_monitoring.py
```

The audit checks known source invariants, and tests cover owner-only
access, token redaction, sanitized request errors and no secret-bearing
exception logs. See the bilingual [Security guide](SECURITY.md).
This does not replace Redis provider, network, dependency or live Modal
security assessments.

## Runtime layout

- The CPU FastAPI gateway authenticates Bearer tokens and uses Redis for distributed admission.
- PostgreSQL stores asynchronous state, results and capacity claims transactionally. A detached CPU coordinator and recovery function manage job lifecycle; disconnecting a client does not cancel accepted work.
- Each model uses an independent GPU worker and checkpoint Volume. L40S is the configurable default. GPU workers receive no API, database or Redis Secrets.
- The gateway uses API, database and Redis Secrets; the coordinator and recovery function use only the database Secret. Model revisions are non-secret deployment settings.

## First-time deployment: prerequisites and order

Requirements: Python 3.11–3.13, Git, Bash, a Modal account with App/Volume/Secret permissions, GPU and storage quota, PostgreSQL and TLS Redis. Use an existing PostgreSQL account; no extra role or password is required. No local GPU is needed. Check [workspace budget and spend limits](https://modal.com/docs/guide/budgets) before billable model downloads or inference.

1. [Set up](#setup) and authenticate Modal.
2. [Select one Workspace and Environment](#select-a-consistent-workspace-and-environment) for all resources.
3. [Load private configuration and initialize PostgreSQL](#configure-authentication). Set Volume/revision overrides before downloads; use fresh-install bootstrap only for an installation without historical jobs.
4. [Download pinned checkpoints](#download-and-pin-checkpoints) and [create three Secrets](#create-three-secrets-from-environment-variables).
5. [Deploy](#deploy) and capture the URL from Modal.
6. [Check the deployment](#check-the-deployment): read-only GETs before billable inference.

For an upgrade with historical jobs, see [durable storage and migration](DURABLE_PRODUCTION.md) before opening admission. CLI deployment success does not establish model initialization or successful inference.

## Interpreting delayed async jobs

GPU scheduling and model loading can take time. Prefer the asynchronous API: keep the request ID, save the job ID and poll with GET. If a POST acknowledgement is lost, look up the original request ID under the same client identity; do not automatically resend the POST. `INDETERMINATE` means the outcome is not known, not a definitive failure. See the [API contract](API_CONTRACT.md) and [async recovery](ASYNC_RELIABILITY.md).

## Controlled reconciliation for overdue async jobs

Use the [job inspector](../scripts/inspect_async_job.py) and authenticated GET with the original client ID. Correlate gateway/coordinator/GPU logs with the PostgreSQL record. Do not remove claims or mark an uncertain outcome FAILED. Recovery finalizes only persisted outcomes; otherwise retain the uncertainty and investigate. Never resubmit automatically or change request IDs to escape a prior job. For legacy Modal Dict upgrades, fence writers and preserve the original data before migration; see [durable storage](DURABLE_PRODUCTION.md).

## Names and resource ownership

- Environment variables use the `VISION_EMBEDDINGS_` prefix (for example `VISION_EMBEDDINGS_API_TOKEN`).
- Python import package: `multimodal_embeddings_ai_inference`.
- Modal App: `multimodal-embeddings-ai-inference`.
- Modal Secret: `multimodal-embeddings-api`.
- Model Volumes: `multimodal-embeddings-qwen-weights` and `multimodal-embeddings-wemm-weights`.

Configure `VISION_EMBEDDINGS_QWEN_VOLUME_NAME` and `VISION_EMBEDDINGS_WEMM_VOLUME_NAME` independently for checkpoint downloads and GPU inference. Create the API, database and Redis Secrets as described below.

## Setup

```bash
bash scripts/setup.sh
source .venv/bin/activate
python -m pip install -e '.[modal]'
python -m modal --version
python -m modal setup
```

The `modal` extra installs both the Modal CLI and `python-dotenv`, needed for dotenv-based Secret creation. The Secret helper invokes the Modal CLI through the active Python interpreter and checks dependencies before any upload. If a package is missing, activate the correct virtual environment and rerun `python -m pip install -e '.[modal]'`.

This command sequence runs locally without a GPU; Modal handles remote model downloads and inference.

## Select a consistent Workspace and Environment

After `modal setup`, inspect the active Modal profile/Workspace and available
Environments. Pick one Environment **before** creating resources. The
`MODAL_ENVIRONMENT` variable is inherited by the Modal CLI, including the
`modal secret create` commands launched by the authentication helper:

```bash
modal profile list
modal environment list
export MODAL_ENVIRONMENT="YOUR_ENVIRONMENT"
export VISION_EMBEDDINGS_MODAL_ENVIRONMENT="$MODAL_ENVIRONMENT"
modal config show --redact
```

Replace `YOUR_ENVIRONMENT` with an existing Environment shown by Modal.
The active profile selects the Workspace; do not switch profiles or change
`MODAL_ENVIRONMENT` midway. Apps, Secrets and Volumes are looked up in their
respective Environment. Creating checkpoints in one Environment and deploying
into another will leave expected resources missing. See the
[Modal Environments guide](https://modal.com/docs/guide/environments).

## Download and pin checkpoints

Set VISION_EMBEDDINGS_QWEN_VOLUME_NAME, VISION_EMBEDDINGS_WEMM_VOLUME_NAME and revision overrides before downloading if you change defaults; retain the same configuration for deployment.

```bash
modal run --env "$MODAL_ENVIRONMENT" modal_models.py --selection both
```

Record the immutable revisions for [Qwen/Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) and [tencent/WeMM-Embedding-9B](https://huggingface.co/tencent/WeMM-Embedding-9B). The default pinned revisions are:

- `Qwen/Qwen3-VL-Embedding-8B`: `2c4565515e0f265c6511776e7193b22c0968ddc7`.
- `tencent/WeMM-Embedding-9B`: `00c52839de57a6d4fd5b78cf5522ccf0ac8ea482`.

Set the corresponding VISION_EMBEDDINGS_QWEN8_REVISION and VISION_EMBEDDINGS_WEMM9_REVISION variables before download and deploy if you select other immutable revisions. The SHAs identify public upstream model snapshots; they are **not access tokens**. Do not silently replace them with moving `main` when reproducing results.

Both model-download functions print `READY <repository> @ <40-character-SHA> -> <volume>`
only after a snapshot download and Volume commit succeed. Confirm **both**
outputs, and use the **same exact SHAs** below when creating Secrets; do not
guess from `main`. This step does **not** start an L40S GPU or prove that
the model can load. If a download fails, inspect the Modal function logs,
available storage and model access before changing revision or retrying.

## Reproducible GPU dependencies

The CPU gateway and the Qwen/WeMM GPU workers use separate Python environments. Worker dependencies are pinned in [Qwen lock](../constraints/gpu-qwen.txt) and [WeMM lock](../constraints/gpu-wemm.txt); their editable direct requirements are in the corresponding `.in` files. The two models intentionally use different Transformers and Hugging Face Hub versions.

To intentionally refresh a GPU lock, run the following commands with `uv` on a trusted machine, review the diff, then check GPU inference on the updated environment to associate performance reports with the correct dependency versions:

```bash
uv pip compile constraints/gpu-qwen.in --python-version 3.11 --python-platform x86_64-manylinux_2_28 --no-header --no-annotate -o constraints/gpu-qwen.txt
uv pip compile constraints/gpu-wemm.in --python-version 3.11 --python-platform x86_64-manylinux_2_28 --no-header --no-annotate -o constraints/gpu-wemm.txt
```

These locks target **Python 3.11 / Linux x86_64**. Package resolution is not GPU validation or a guarantee of identical wheel artifacts across package indexes. After deployment, record the actual installed packages (`pip freeze`), CUDA/GPU environment, source SHA and model revisions with the results of your GPU checks so you can reproduce the environment when troubleshooting. Never publish API tokens or private inputs.

## Configure authentication

### Private configuration and initialization

Prepare a trusted, owner-readable configuration file outside the repository with `DATABASE_URL`, `REDIS_URL` and `VISION_EMBEDDINGS_API_TOKEN` (application token of at least 32 characters; use an existing token or generate one in your secret manager). Use TLS provider URLs. A Modal CLI token is not an application Bearer token. Load non-secret overrides before bootstrap, checkpoint downloads and deployment. The trusted file sourced by Bash must use shell-compatible assignments with quoted URLs; do not source the JSON-bearing dotenv used by client-key tools.

Set `TOKEN_FILE` to the path of your trusted configuration file and `MODAL_ENVIRONMENT` to your chosen environment. The following is for a new installation; never overwrite existing Secrets or a client registry. If some resources already exist, create only the missing ones.

```bash
# Set this to your trusted private configuration file.
TOKEN_FILE="/path/to/private-config.env"
set -a
source "$TOKEN_FILE"
set +a
python scripts/bootstrap_database.py --fresh-install
```

Do not replay bootstrap on an existing schema. Do not use `--fresh-install` for historical upgrades; see [migration](DURABLE_PRODUCTION.md).

### Create three Secrets from environment variables

```bash
export VISION_EMBEDDINGS_MODAL_ENVIRONMENT="$MODAL_ENVIRONMENT"
python - <<'PYCODE'
import os
import modal

environment = os.environ["MODAL_ENVIRONMENT"]
api_name = os.getenv("VISION_EMBEDDINGS_API_SECRET_NAME",
                    os.getenv("VISION_EMBEDDINGS_MODAL_SECRET_NAME",
                              "multimodal-embeddings-api"))
bindings = [
    (api_name, "VISION_EMBEDDINGS_API_TOKEN"),
    (os.getenv("VISION_EMBEDDINGS_DB_SECRET_NAME",
               "multimodal-embeddings-durable-db"), "DATABASE_URL"),
    (os.getenv("VISION_EMBEDDINGS_REDIS_SECRET_NAME",
               "multimodal-embeddings-durable-redis"), "REDIS_URL"),
]
if len({name for name, _ in bindings}) != len(bindings):
    raise SystemExit("Choose three distinct Secret names.")
values = {key: os.environ[key] for _, key in bindings}
if not all(values.values()) or len(values["VISION_EMBEDDINGS_API_TOKEN"]) < 32:
    raise SystemExit("Configure nonempty URLs and an application token (32+ characters).")
for name, key in bindings:
    modal.Secret.objects.create(
        name, {key: values[key]}, allow_existing=False,
        environment_name=environment,
    )
    print("Created:", name)
PYCODE
```

Each Secret contains only its required value. Model revisions and Volume names are non-secret deployment configuration; no fourth Secret is required. Retain the application token in your client secret manager, not a shared notebook or repository. Secret creation is not a single transaction; inspect existing resources if interrupted.

The `scripts/create_modal_secret.py` helper supports the legacy revision-Secret layout; it is unnecessary for a fresh installation. For existing client keys, preserve the private credential file and registry and follow the gateway Secret update instructions below.

## Optional multi-client API keys and durable async admission

The original owner Bearer token remains supported as client `owner`. For independent clients, configure the **gateway-only** environment variable `VISION_EMBEDDINGS_CLIENT_KEY_HASHES_JSON` as a JSON object mapping opaque client IDs (2–64 allowed letters/digits/underscore/hyphen) to 1–4 lowercase SHA-256 hex digests. For example, `{"client_a":["<64-HEX-SHA256>"]}`. Generate independent random tokens with a cryptographically secure generator; compute SHA-256 locally, distribute the **raw token only to its intended client** via a secret manager, and keep just the digest in the gateway configuration. Never give tokens or client-key digests to GPU workers. Duplicate digests, reserved client ID `owner`, and malformed registries fail startup.

**Offline client key lifecycle (no network/GPU):** Two CPU-only CLI helpers create and stage the complete configuration. `scripts/manage_client_keys.py` keeps a 0600 JSON digest registry and writes each newly generated raw token to a different, non-overwriting 0600 file. It never prints raw tokens; client IDs remain stable through rotation. The private directories must have mode 0700.

```bash
# Private API-only file containing the token, both revisions and existing API settings.
OWNER_CREDENTIAL_FILE="/path/to/private-api-config.env"
KEY_DIR="$(dirname "$OWNER_CREDENTIAL_FILE")"
API_SECRET_NAME="${VISION_EMBEDDINGS_API_SECRET_NAME:-${VISION_EMBEDDINGS_MODAL_SECRET_NAME:-multimodal-embeddings-api}}"
# Examples only: execute manually on your trusted operator computer.
python scripts/manage_client_keys.py create --client-id client_a \
  --registry "$KEY_DIR/client-keys.json" --token-out "$KEY_DIR/client-a.key"
python scripts/manage_client_keys.py rotate --client-id client_a \
  --registry "$KEY_DIR/client-keys.json" --token-out "$KEY_DIR/client-a-new.key"
python scripts/manage_client_keys.py inspect --registry "$KEY_DIR/client-keys.json"
# After securely distributing and activating the new key, retire the old digest:
python scripts/manage_client_keys.py revoke-key --client-id client_a \
  --registry "$KEY_DIR/client-keys.json" --digest '<OLD_KEY_SHA256_HEX>'
# To revoke every key: revoke-client --client-id client_a --confirm-revoke-all
```

`scripts/client_registry_bundle.py` takes your private API-only configuration file (owner Bearer token, both pinned revisions and any existing API settings; never DATABASE_URL or REDIS_URL), merges the current client registry, preserves any other `VISION_EMBEDDINGS_*` owner settings and stages a **new** complete 0600 dotenv outside the repository. It does not contact Modal, overwrite a running Secret or reveal credentials. If neither owner file nor registry declares any clients, staging fails closed unless `--confirm-empty-registry` is supplied. A missing registry is **not** silently treated as a revocation.

```bash
python scripts/client_registry_bundle.py --owner-file "$OWNER_CREDENTIAL_FILE" \
  --registry "$KEY_DIR/client-keys.json" --output "$KEY_DIR/gateway-next.env"
# Review the staged file PRIVATELY, checking the original token and pinned
# revisions before applying it with the authenticated Modal CLI.
# When approved by the operator only, update the existing gateway Secret:
# modal secret create --env "$MODAL_ENVIRONMENT" --from-dotenv "$KEY_DIR/gateway-next.env" \
#   --force "$API_SECRET_NAME"
```

The basic `scripts/create_modal_secret.py --force` helper does **not** automatically retain an externally managed client registry: do not invoke it after onboarding unless its complete registry is also restored. Changing a Modal Secret does not update existing running containers immediately; the operator must deploy/restart when appropriate and verify new credentials without triggering GPU inference. **Do not `source` the staged JSON-bearing dotenv in Bash**; use it as input to a dotenv-aware Secret tool, not as a shell script. Never commit the owner file, staged dotenv or raw tokens.

Rotation: add a second digest for the same client, distribute its new raw token privately, then remove the old digest and update the gateway Secret. Revocation removes that client's digest(s). Existing authorized jobs remain owned by the **stable client ID**, not the particular key, and therefore do not cause GPU re-embedding when a key rotates. A revoked client has no further access to its jobs. Legacy records without `client_id` are accessible only to `owner`.

Modal async capacity defaults to three global and two per client. Set `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL` and `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT` consistently at bootstrap and deployment; they must match the PostgreSQL contract. PostgreSQL reserves global/client claims and persists terminal outcomes transactionally. Uncertain jobs must not be freed or resubmitted automatically. HTTP 429 indicates rate or capacity exhaustion; do not change request IDs to bypass limits. Redis controls distributed rate and sync concurrency; workspace budgets remain necessary.

## Distributed rate limiting and gateway overload protection

**Modal deployment:** TLS Redis/Valkey is required by the distributed runtime even with one gateway. Use a dedicated service database and the separate Redis Secret containing `REDIS_URL`. The deploy-time `VISION_EMBEDDINGS_RATE_REDIS_NAMESPACE` default is defined in [modal_app.py](../modal_app.py); retain the namespace when upgrading on the same Redis database. Set `VISION_EMBEDDINGS_GATEWAY_MAX_CONTAINERS` before deployment. Local mock does not need Redis; `.env.example` is a local configuration, not a production template.

Application rate and sync inflight limits remain configurable; do not disable the distributed limiter for Modal. Use a `rediss://` URI for the remote Redis service. The local-only `VISION_EMBEDDINGS_DISTRIBUTED_RATE_LIMIT=0` example must not be carried into a Modal deployment; retain its mandatory distributed admission settings.

**Algorithm:** One Redis Lua `EVAL` checks the global and client token buckets
and optional synchronous concurrency leases **atomically**, using Redis server
time. On acceptance it deducts `batch_size` units once from each applicable
bucket. On rejection it deducts nothing. Buckets allow bursts up to capacity and
refill steadily over 60 seconds: this is **not** a strict rolling-window
counter. Keys use opaque hashed client IDs, TTLs and a common Redis Cluster
hash-tag for one atomic shard; no tokens, images or vectors are written there.
A synchronous lease is released early only after a confirmed result. On
timeout, disconnection or uncertain GPU failure, it remains held until the
inference deadline plus 60 seconds. Lease expiry is not proof GPU work stopped.
Async jobs instead use the existing durable global/per-client outstanding
permits; both sync and async *new* work consume shared rate units.

**Failure behavior:** If Redis is unreachable, its reply is malformed or
an acknowledgement is lost, inference returns **HTTP 503** and never falls
back to local rate accounting. Budget/concurrency rejection returns **429**
with `Retry-After`, and bounded body capacity also returns 429. Public `GET /health` and `GET /v1/models` remain readable without any
Bearer token. All private inference and job routes still require authentication.
The legacy in-process guard remains an additional per-gateway layer; it is
not the distributed accounting authority.

**Operational constraints:** The Redis/Valkey account must permit `EVAL`,
`TIME`, `HGET/HSET`, `EXPIRE`, `ZADD/ZCARD/ZREM/ZREMRANGEBYSCORE`.
Provision secure persistent storage, backups and monitoring for resets/failover.
A datastore reset can reset active quota and concurrency history; this is **not**
a billing hard stop. Keep Modal workspace budget and spend limits enabled.
Apply the updated gateway Secret through the private staged-file workflow
above; do not print the Redis connection URI or include it in the repository,
notebooks or worker Secrets. This release provides CPU-only tests with a
shared in-memory Redis emulator; actual provider latency and HA/failover
behavior must be validated separately before increasing gateway replicas.

## Failed Bearer-token attempts and temporary lockouts

Protected API routes validate authentication before reading the request body or dispatching GPU work, including mounted apps and path prefixes. For each ASGI client peer, the first two invalid or missing tokens receive HTTP 401; the third failure within five minutes returns HTTP 429 and blocks every further authentication attempt for 15 minutes. Locked peers are rejected before token comparison, including requests with the correct token. `Retry-After` states the remaining delay; requests during the lock do not extend it. Successful authentication before a lockout clears prior failures. Clients sharing a NAT or proxy address share the lockout.

The policy is configurable in the gateway environment. Default values are: VISION_EMBEDDINGS_AUTH_FAILURE_LIMIT=3, VISION_EMBEDDINGS_AUTH_FAILURE_WINDOW_SECONDS=300, VISION_EMBEDDINGS_AUTH_LOCKOUT_SECONDS=900, VISION_EMBEDDINGS_AUTH_MAX_TRACKED_CLIENTS=4096.

**Proxy trust:** The application deliberately does not read user-provided X-Forwarded-For or Forwarded headers for access control. It uses the ASGI peer address, which must only be modified by a verified trusted proxy. If Modal or another proxy presents the same peer address for many clients, they share this counter and lockout: original-client IP attribution is not guaranteed without verifying the deployment's proxy chain.

**Scope:** The thread-safe, memory-bounded limiter is local to each CPU gateway process; counters and locks reset on restart or tracked-peer eviction. Modal defaults to one gateway container; horizontal scaling requires a shared atomic store or trusted edge/WAF rate limiter. A rotating-IP distributed attack can still evade per-peer protection; use edge controls where needed. Use long random tokens and rotate exposed credentials. Modal proxy authentication is an optional additional layer that requires client changes.

## Deliberate API token rotation

**Existing deployments with client keys:** Do **not** use `scripts/create_modal_secret.py --force --rotate-token`. That setup helper uploads an owner-only gateway Secret and can silently remove an externally managed `VISION_EMBEDDINGS_CLIENT_KEY_HASHES_JSON` registry. Its `--force` option alone also replaces the full Secret; it does not merge keys.

To change only `VISION_EMBEDDINGS_API_TOKEN`, first stage a **complete** replacement gateway dotenv on the trusted operator machine. This offline helper changes only that one value, preserves pinned Qwen/WeMM revisions and every other `VISION_EMBEDDINGS_*` setting, and verifies that client IDs/digests match the canonical registry.

~~~bash
KEY_DIR="/path/to/private/credentials"
python scripts/rotate_owner_token.py \
  --source "$KEY_DIR/gateway-next.env" \
  --registry "$KEY_DIR/client-keys.json" \
  --output "$KEY_DIR/gateway-rotated.env"
~~~

The source and registry must be owner-controlled regular files (mode `0600`). The output must **not exist**, must be outside the repository and is created mode `0600` in a private directory. Missing/mismatched client registries cause a fail-closed error. For deployments that genuinely have no clients, `--confirm-empty-registry` explicitly permits an empty registry. The helper **never uploads Secrets, deploys, runs inference or prints token values**. Do not `source` a dotenv containing JSON in Bash, and do not commit or upload this private file.

After privately checking the staged configuration and preparing consumers to switch tokens, the **operator explicitly applies and deploys** it in the intended Modal workspace/environment:

~~~bash
# Choose the environment already hosting this deployment.
export MODAL_ENVIRONMENT="YOUR_EXISTING_MODAL_ENVIRONMENT"
export VISION_EMBEDDINGS_MODAL_ENVIRONMENT="$MODAL_ENVIRONMENT"
API_SECRET_NAME="${VISION_EMBEDDINGS_API_SECRET_NAME:-${VISION_EMBEDDINGS_MODAL_SECRET_NAME:-multimodal-embeddings-api}}"
modal secret create --env "$MODAL_ENVIRONMENT" \
  --from-dotenv "$KEY_DIR/gateway-rotated.env" \
  --force "$API_SECRET_NAME"
modal deploy --env "$MODAL_ENVIRONMENT" modal_app.py
~~~

Do **not** update database/Redis Secrets or model revisions when rotating the API token. Secret replacement is not an in-place update to running containers; redeployment is necessary. Changing the owner token can interrupt old owner clients until they update their secret manager. This is **not a zero-downtime dual-owner-token rotation**.

Verify by **GET only**, without GPU inference: the new owner token receives HTTP 200 at protected `GET /v1/ops/metrics`, an independently authenticated `client_main` still receives HTTP 200 at `GET /v1/models/qwen3-vl-embedding-8b`, and the former owner token is rejected (normally HTTP 401). Limit invalid-token checks to **one** to avoid lockout; public `/health` or `/v1/models` do **not** prove authentication works. Update the local owner credential files and consuming clients **after** a successful rollout, preserving their expected file layout and keeping a secure rollback copy until verified; do not overwrite the canonical registry. If upload/deployment fails, investigate and recover without printing tokens or automatically applying the old Secret. See the client-key lifecycle section above for rotating independent client keys.

## Deploy

```bash
modal deploy --env "$MODAL_ENVIRONMENT" modal_app.py
```

Use the deployment URL printed by your own Modal account. Configure it in your API caller or server-side secret manager; do not hardcode a live service URL in the repository.

## Check the deployment

First confirm the App and resource names in the selected Environment without
starting GPU work:

```bash
modal app list
modal volume list
modal secret list
```

The following commands are **separate, billable inference checks**, not
read-only setup tests. Use an image you are permitted to process and approve
their possible GPU charges:

```bash
# Direct Modal SDK to both GPU workers (does not test HTTPS authentication).
python scripts/smoke_modal_gpu.py --image /path/to/authorized-image.png

# HTTPS end-to-end: async by default, suitable for GPU cold starts.
# Load the owner-only token and expected pinned revisions as shown above.
python scripts/smoke_both.py \
  --base-url 'https://YOUR_DEPLOYMENT.modal.run' \
  --image /path/to/authorized-image.png --dimension 1024 --mode async

# Read-only recovery of a previously submitted job (never submits a POST).
python scripts/smoke_both.py \
  --base-url 'https://YOUR_DEPLOYMENT.modal.run' \
  --image /path/to/authorized-image.png --dimension 1024 \
  --model wemm-embedding-9b --resume
```

Replace the URL with the **HTTPS base URL of your own deployed App**, not an
author's endpoint. The direct worker check validates model execution but
bypasses the gateway's Bearer authentication. The HTTPS check exercises the
gateway, both model routes, expected pinned SHA and normalized vectors.
The HTTPS script now uses **async by default** and can target only one
model with `--model wemm-embedding-9b` or
`--model qwen3-vl-embedding-8b`. Its public health/catalog preflight
checks only CPU metadata; it does not warm GPU workers. A stable
`request_id` is printed before the one new async POST. Recover by running
the same options with `--resume`, which performs only GET requests; keep
the same input/revision/client identity or reuse the original custom
`--request-id`. A missing acknowledgement or indeterminate status must
not cause another POST. A record may expire, so do not treat 404 as proof
that inference never ran. The older synchronous behavior is available with
`--mode sync` and still has a default **60-second gateway deadline**
(including GPU scheduling). See
[Verification](VERIFICATION.md) for recovery and PASS criteria.

## Access control and spending safeguards

**Before opening a hosted API to untrusted clients, the operator must set both a Workspace budget (monthly total usage cap before credits) and a Workspace spend limit (monthly out-of-pocket charge cap after credits)** in Modal's **Usage & Billing** settings. These are enforced by Modal, unlike billing alerts. Remaining applicable credits may continue to fund workloads after the spend limit is reached, until the Workspace usage budget is exhausted. Owners/Managers configure the limits; source code and CI cannot verify their account-specific values. See the [official Modal budgets guide](https://modal.com/docs/guide/budgets). On supported Team/Enterprise workspaces, an Environment compute budget adds isolation but does not replace the Workspace caps.

The reference deployment limits the CPU gateway to **one container** and each GPU model worker to one container, with `min_containers=0`. The gateway applies best-effort limits of **120 embedding items/minute** and **4 in-flight embedding requests** by default (HTTP 429 and `Retry-After`). Each batch item consumes one unit. The counters reset after gateway restart and are **not durable distributed quotas, per-client quotas or monetary caps**; other environments and overlapping deployments can still incur charges.

The CPU gateway accepts **16 HTTP inputs concurrently** in that container, leaving room for health checks and immediate quota responses while GPU calls wait. The synchronous route admits at most 4 inference requests by default; each GPU worker processes one input at a time. With ten overlapping synchronous requests while four slots are occupied, the other six receive HTTP 429 without entering the GPU queue. If you raise the inference limit, keep it below 16 so control requests have capacity; an invalid configuration is rejected at startup. See [Modal input concurrency](https://modal.com/docs/guide/concurrent-inputs).

`VISION_EMBEDDINGS_INFERENCE_TIMEOUT_SECONDS` defaults to 60 (maximum 120), including GPU scheduling and execution. Expiry returns HTTP 504 with `Retry-After`, releases the inference slot and requests cancellation of the owned remote inputs. The workers process a single input at a time, allowing cancellation to terminate the affected container without interrupting another concurrent input. A failed batch group also cancels unfinished sibling work. A short, bounded cleanup may add up to 5 seconds to the response.

For multiple clients, configure **per-client rate limits and quotas at an authenticated ingress/proxy**, and never share the application Bearer token with untrusted callers. Monitor resource usage, ensure billing guards are configured, and retain an operator shutdown path (`modal app stop multimodal-embeddings-ai-inference`). Before sharing the service with others, verify the Workspace budget, spend limit and ingress controls in your Modal account.

## Durable async jobs and cold GPU scheduling

Use the [async endpoint](API_CONTRACT.md#async-gpu-jobs-cold-starts-and-resume) for GPU cold starts. The CPU coordinator dispatches inference; PostgreSQL persists jobs, claims, outcomes and results, and Redis controls admission. Terminal persistence and permit release are transactional. Recovery finalizes recorded outcomes only; it does not infer a failure or retry uncertain work. Keep request/job IDs and use GET lookups before considering new work. Do not delete claims because a heartbeat is old. Legacy Modal Dict records have a separate expiry policy; preserve them before migration. See [async reliability](ASYNC_RELIABILITY.md) and [durable storage](DURABLE_PRODUCTION.md). The local mock uses synchronous endpoints.

## Updating checkpoint revisions and workers

Deploy the gateway, detached coordinator and both GPU worker classes from the
same source after setting pinned revision environment variables and downloading the matching
snapshots. Replace old worker containers as part of that deployment; changing a
Secret does not relabel weights already in memory. Do not replace model Volume
contents while active workers are loading from them.

The supervisor compares the request's expected revision with the subprocess's
load-time identity before encoding, and the service validates the returned
model/repository/SHA before accepting vectors. A warm worker with an older SHA
or a legacy worker without identity fails closed. Redeploy the complete app
rather than updating only the coordinator. Existing failed async IDs remain
terminal: inspect the failure before explicitly authorizing any new billable job.

## Logs, reliability and cost

```bash
modal app list
modal app logs multimodal-embeddings-ai-inference
```

Treat provider logs as private operational data. Avoid logging tokens, uploaded images, raw embeddings or identifiable input metadata.
Requests can incur cold-start and queueing latency. Account for GPU, CPU, storage and network charges; configure budget protection and rate limits before inviting external users.

For API fields, see [API contract](API_CONTRACT.md); for verification procedures, see [Verification](VERIFICATION.md).
