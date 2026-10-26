# Durable production runtime

PostgreSQL stores asynchronous jobs and results transactionally; Redis provides distributed admission limits. The runtime uses the account supplied in `DATABASE_URL`, with separate CPU coordination and GPU inference.

For a fresh deployment, follow the complete [Operations quickstart](OPERATIONS.md#first-time-deployment-prerequisites-and-order) for checkpoint setup, private credentials, three Secrets and deployment. This guide focuses on the database and admission contract.

## Configuration

- Set `DATABASE_URL` to your existing PostgreSQL account with an explicit username, database and host. TLS defaults to `sslmode=verify-full` and the bundled Certifi CA trust store; an explicit CA can be provided with `sslrootcert`. Weaker TLS settings are rejected.
- Set `REDIS_URL` to a TLS Redis connection string. Configure the API authentication secret separately.
- Use your selected Modal environment. Set resource names and deployment configuration through the non-secret environment variables declared in [modal_app.py](../modal_app.py) (generic defaults are provided). GPU model revisions remain pinned by default; supply immutable revision hashes if changing checkpoints.

## Initialize a new database

No additional database roles or passwords are required. The default setup creates the schema using the account in `DATABASE_URL`. It may be your database owner or another account with the required privileges. Load your private configuration, install the project and run:

```bash
python scripts/bootstrap_database.py --fresh-install
```

Use `--fresh-install` only when the deployment has never had legacy jobs. Otherwise omit it to keep admission closed for migration. The command runs the SQL migrations in a transaction and refuses an existing schema. It does not create database roles or replace data. For existing installations, retain the schema and ensure the configured account has the necessary function privileges.

For production or shared databases, a restricted runtime account is recommended because an owner credential can modify or delete database objects. Optionally supply `DATABASE_ADMIN_URL` during initialization and `--owner YOUR_OWNER_ROLE` if using a separate pre-existing owner. Set `VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE=1` to enforce restricted runtime privileges. No administrator DSN is needed in restricted-mode runtime.

## Deployment settings

The following settings are optional overrides, with defaults in the source. Use the same values when initializing the database and deploying the application.

| Setting | Purpose |
| --- | --- |
| `VISION_EMBEDDINGS_MODAL_ENVIRONMENT`, `VISION_EMBEDDINGS_MODAL_APP_NAME` | Environment (active CLI environment by default) and app name |
| `VISION_EMBEDDINGS_QWEN_VOLUME_NAME`, `VISION_EMBEDDINGS_WEMM_VOLUME_NAME` | Model volumes |
| `VISION_EMBEDDINGS_DB_SECRET_NAME`, `VISION_EMBEDDINGS_REDIS_SECRET_NAME`, `VISION_EMBEDDINGS_API_SECRET_NAME` | Secret names; values remain in Modal Secrets |
| `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL`, `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT` | Durable capacity contract |
| `VISION_EMBEDDINGS_RATE_REDIS_NAMESPACE` | Distributed rate-limit key namespace; retain the existing value during upgrades |
| `VISION_EMBEDDINGS_GPU_TYPE`, `VISION_EMBEDDINGS_GPU_CPU`, `VISION_EMBEDDINGS_GPU_MEMORY_MIB` | GPU worker resources |
| `VISION_EMBEDDINGS_GATEWAY_MAX_CONTAINERS`, `VISION_EMBEDDINGS_GATEWAY_MAX_INPUTS` | Gateway scaling and concurrency |
| `VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE` | Optional restricted runtime enforcement |

Other worker resource and timeout defaults are listed in [modal_app.py](../modal_app.py). Capacity changes on an initialized database must be coordinated with the database capacity row; do not replay bootstrap.

## Migration and verification

Identify all legacy writers, stop new admissions and drain workloads before freezing their inventory. Preserve exact result data and stable identifiers privately. Uncertain outcomes must not be relabeled as failures or silently discarded. Import and verify the complete reconciled inventory in a closed target before opening admission; the offline importer accepts only an isolated Unix socket. A live TLS import requires a reviewed administrative binding.

Verify health, model revisions, authenticated requests, historical lookups, tenant isolation and admission behavior. Test bounded inference without automatic retries on uncertain acknowledgments. Closing admission does not cancel admitted work. Do not restore a legacy writer after accepting durable jobs without reconciling new state.

A shared database account does not provide database-enforced isolation between runtime components. Configure retention, private backups and recovery according to your workload; scheduled recovery may incur compute costs.

[Tiếng Việt](DURABLE_PRODUCTION.vi.md)
