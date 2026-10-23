"""Candidate provider boundary. No provider execution during local qualification."""

import hashlib
import time
import uuid

from psycopg.types.json import Jsonb

from .async_jobs import build_response, fingerprint, job_key
from .checkpoints import SHA_PATTERN, validate_checkpoint_identity
from .embedding_config import embedding_metadata
from .model_options import effective_encoding_profile
from .service import model_revision
from .validation import Prepared
from .vector_utils import normalize_vector


async def execute_authoritative(db, tenant, claim, capability, prepared_data, encode):
    """Remote producer claims execution, validates result, commits before ACK.

    encode is an explicitly injected function. Exceptions leave the acquisition
    uncertain; no automatic retry or invented failure receipt.
    """
    prepared = Prepared(**prepared_data)
    revision = model_revision(prepared.model)
    if not SHA_PATTERN.fullmatch(revision):
        raise ValueError("pinned model revision required")
    if job_key(prepared.request_id, tenant) != claim.job_id:
        raise ValueError("job identity mismatch")
    raw = (
        prepared.payload.encode("utf-8") if isinstance(prepared.payload, str) else prepared.payload
    )
    if hashlib.sha256(raw).hexdigest() != prepared.input_sha256:
        raise ValueError("payload digest mismatch")
    meta = embedding_metadata(
        prepared.model, revision, prepared.dimension, prepared.instruction, prepared.options
    )
    fp = fingerprint(prepared, revision=revision)
    execution = uuid.uuid4().hex
    row = await db.one(
        "SELECT durable_job.producer_begin(%s,%s,%s,%s,%s,%s,%s,%s,%s) AS won",
        (
            tenant,
            claim.job_id,
            claim.acquisition,
            capability,
            fp,
            execution,
            prepared.model,
            revision,
            meta.config_sha256,
        ),
    )
    if not row["won"]:
        return False
    item = {
        "payload": prepared.payload,
        "kind": prepared.kind,
        "dimension": prepared.dimension,
        "expected_revision": revision,
    }
    if prepared.instruction is not None:
        item["instruction"] = prepared.instruction
    if prepared.options:
        item["model_config"] = prepared.options
    started = time.perf_counter()
    result = await encode(prepared.model, [item])
    validate_checkpoint_identity(result.get("checkpoint_identity"), prepared.model, revision)
    expected = effective_encoding_profile(
        prepared.model,
        kind=prepared.kind,
        dimension=prepared.dimension,
        instruction=prepared.instruction,
        options=prepared.options,
    )
    if result.get("effective_profiles") != [expected]:
        raise ValueError("effective profile mismatch")
    vectors = result.get("vectors")
    if not isinstance(vectors, list) or len(vectors) != 1:
        raise ValueError("invalid result cardinality")
    vector = normalize_vector(
        vectors[0], prepared.dimension, normalize=prepared.options.get("normalize", True)
    )
    response = build_response(
        prepared,
        vector,
        result.get("timing"),
        (time.perf_counter() - started) * 1000,
        "modal",
        revision=revision,
    )
    await db.one(
        "SELECT durable_job.producer_complete(%s,%s,%s,%s,%s,%s)",
        (tenant, claim.job_id, claim.acquisition, capability, execution, Jsonb(response)),
    )
    return True
