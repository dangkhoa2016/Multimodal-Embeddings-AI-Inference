"""Durable asynchronous GPU routing; dependency-injected, no deployment side effects."""

from dataclasses import asdict

from .catalog import CATALOG
from .provider_authority import execute_authoritative
from .restricted_jobs import Coordinator, CoordinatorStore, RecoveryStore
from .validation import Prepared


class DurableGpuRuntime:
    """Workers are existing dedicated Modal classes, not new model engines.

    A producer claims execution before calling the selected worker, and commits
    its authoritative receipt before ACK. Unknown transport outcomes stay unknown.
    This shared identity does not provide database-level component isolation.
    """

    def __init__(self, db, workers):
        if set(workers) != set(CATALOG):
            raise ValueError("exact dedicated model mapping required")
        self.db = db
        self.workers = dict(workers)

    async def produce(self, tenant, claim, capability, prepared_data):
        p = Prepared(**prepared_data)

        async def encode(model, items):
            if model != p.model or len(items) != 1:
                raise ValueError("producer model/cardinality mismatch")
            return await self.workers[model].encode_many.remote.aio(model, items)

        return await execute_authoritative(self.db, tenant, claim, capability, asdict(p), encode)

    async def coordinate(self, tenant, claim, prepared_data, invoke_producer):
        async def invoke(t, c, cap):
            return await invoke_producer(t, c, cap, prepared_data)

        return await Coordinator(CoordinatorStore(self.db), invoke).run(tenant, claim)

    async def recover(self, tenant, claim):
        return await RecoveryStore(self.db).recover(tenant, claim)
