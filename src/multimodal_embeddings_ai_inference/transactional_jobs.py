"""Opt-in gateway interface for the restricted transactional runtime.

No production wiring or model execution. A trusted local producer is injected;
provider receipt authenticity/transport is a separate deployment contract.
"""
import logging
from dataclasses import dataclass

from fastapi import HTTPException

from .async_jobs import _ID_RE, fingerprint, job_key, public_job
from .service import model_revision

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Claim:
    job_id: str
    acquisition: str
    created: bool


class TransactionalAsyncJobs:
    """Implements existing create_app async_jobs interface, opt-in only."""
    def __init__(self, store, dispatch):
        self.store = store
        self.dispatch = dispatch

    @staticmethod
    def response(key, row):
        if row["state"] == "HISTORICAL_UNAVAILABLE":
            raise HTTPException(503, "Historical job key retained; result unavailable")
        value = public_job(key, row)
        return value, 200 if value["state"] in (
            "SUCCEEDED", "FAILED", "INDETERMINATE"
        ) else 202

    async def status(self, key, client_id="owner"):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise HTTPException(404, "Job not found")
        try:
            row = await self.store.status(client_id, key)
        except Exception:
            raise HTTPException(503, "Job registry temporarily unavailable") from None
        if row is None:
            raise HTTPException(404, "Job not found or expired")
        return self.response(key, row)

    async def status_by_request(self, request_id, client_id="owner"):
        if not _ID_RE.fullmatch(request_id):
            raise HTTPException(404, "Job not found")
        return await self.status(job_key(request_id, client_id), client_id)

    async def submit(self, prepared, quota, client_id="owner", *, distributed_quota=None):
        rid = prepared.request_id
        if not rid or not _ID_RE.fullmatch(rid):
            raise HTTPException(422, "Async inference requires a stable request_id")
        key = job_key(rid, client_id)
        fp = fingerprint(prepared, revision=model_revision(prepared.model))
        try:
            prior = await self.store.status(client_id, key)
        except Exception:
            raise HTTPException(503, "Job registry temporarily unavailable") from None
        if prior:
            if prior["fingerprint"] != fp:
                raise HTTPException(409, "request_id already used for different input or profile")
            return self.response(key, prior)
        quota.acquire(1, client_id)
        try:
            if distributed_quota is not None:
                await distributed_quota.admit(1, client_id, sync=False)
            try:
                claim = await self.store.admit(client_id, key, fp)
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(503, "Job admission temporarily unavailable") from None
            if claim.created:
                try:
                    # No repeat on uncertain ACK. No payload persisted.
                    await self.dispatch(client_id, claim, prepared)
                except Exception:
                    try:
                        logger.error("Transactional dispatch acknowledgement uncertain")
                    except Exception:
                        pass
        finally:
            quota.release(client_id)
        return await self.status(key, client_id)
