import unittest

from fastapi.testclient import TestClient

from multimodal_embeddings_ai_inference.api import create_app
from multimodal_embeddings_ai_inference.config import Settings
from multimodal_embeddings_ai_inference.restricted_jobs import sync_admission_open
from multimodal_embeddings_ai_inference.service import InferenceService


class Database:
    def __init__(self, row):
        self.row = row
        self.calls = 0

    async def one(self, query):
        assert query == "SELECT * FROM durable_job.runtime_contract()"
        self.calls += 1
        if isinstance(self.row, Exception):
            raise self.row
        return self.row


class CountingService(InferenceService):
    def __init__(self):
        super().__init__("mock")
        self.calls = 0

    async def encode_many_profiled(self, prepared):
        self.calls += 1
        return await super().encode_many_profiled(prepared)


def contract(open_gate):
    return dict(schema_version=8, global_limit=3, client_limit=2,
                admission_open=open_gate)


class SyncAdmissionGuardTests(unittest.TestCase):
    settings = Settings(api_token="synthetic-test-only-value", backend="mock")
    headers = {"Authorization": "Bearer synthetic-test-only-value"}
    payload = dict(model="qwen3-vl-embedding-8b", text="Synthetic gate test",
                   dimension=1024)

    def test_closed_invalid_and_failed_database_are_fail_closed(self):
        for row in (contract(False), None, {}, contract(1),
                    {**contract(True), "schema_version": 7},
                    {**contract(True), "global_limit": 8},
                    RuntimeError("synthetic database failure")):
            with self.subTest(row_type=type(row).__name__):
                db = Database(row)
                service = CountingService()

                async def gate(db=db):
                    return await sync_admission_open(db, capacities=(3, 2))

                with TestClient(create_app(self.settings, service,
                                            sync_admission_guard=gate)) as client:
                    self.assertEqual(client.get("/health").status_code, 200)
                    self.assertEqual(db.calls, 0)
                    for path, body in (("/v1/embeddings", self.payload),
                                       ("/v1/embeddings/batches",
                                        {"items": [self.payload]})):
                        result = client.post(path, json=body, headers=self.headers)
                        self.assertEqual(result.status_code, 503)
                        self.assertEqual(result.json(), {"detail": "Inference admission on hold"})
                        self.assertEqual(result.headers["cache-control"], "no-store")
                    self.assertEqual(service.calls, 0)
                    self.assertEqual(db.calls, 2)
                    self.assertEqual(client.post("/v1/embeddings",
                                                 json=self.payload).status_code, 401)
                    self.assertEqual(db.calls, 2)

    def test_open_contract_allows_sync_and_batch(self):
        db = Database(contract(True))
        service = CountingService()

        async def gate():
            return await sync_admission_open(db, capacities=(3, 2))

        with TestClient(create_app(self.settings, service,
                                    sync_admission_guard=gate)) as client:
            for path, body in (("/v1/embeddings", self.payload),
                               ("/v1/embeddings/batches", {"items": [self.payload]})):
                self.assertEqual(client.post(path, json=body,
                                             headers=self.headers).status_code, 200)
        self.assertEqual(service.calls, 2)
        self.assertEqual(db.calls, 2)

    def test_local_mock_remains_backward_compatible(self):
        with TestClient(create_app(self.settings, CountingService())) as client:
            self.assertEqual(client.post("/v1/embeddings", json=self.payload,
                                         headers=self.headers).status_code, 200)

    def test_nondefault_capacities_are_supported(self):
        import asyncio

        row = {**contract(True), "global_limit": 11, "client_limit": 5}
        db = Database(row)
        self.assertTrue(asyncio.run(sync_admission_open(db, capacities=(11, 5))))
        self.assertFalse(asyncio.run(sync_admission_open(db, capacities=(3, 2))))
