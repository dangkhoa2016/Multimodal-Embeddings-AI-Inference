-- Isolated, generic storage contract candidate; not a production migration.
-- A trusted outcome producer must supply a definitive receipt; timeout is never authority.
CREATE SCHEMA durable_job;
CREATE TABLE durable_job.jobs (
  job_id text PRIMARY KEY, tenant_id text NOT NULL, acquisition_id text NOT NULL,
  state text NOT NULL CHECK (state IN ('RUNNING','SUCCEEDED','FAILED')),
  result jsonb,
  UNIQUE(job_id,tenant_id,acquisition_id),
  CHECK ((state='SUCCEEDED') = (result IS NOT NULL))
);
CREATE TABLE durable_job.claims (
  scope text NOT NULL CHECK (scope IN ('client','global')),
  slot text NOT NULL, job_id text NOT NULL, tenant_id text NOT NULL,
  acquisition_id text NOT NULL,
  PRIMARY KEY(scope,slot),
  UNIQUE(job_id,scope),
  FOREIGN KEY(job_id,tenant_id,acquisition_id)
    REFERENCES durable_job.jobs(job_id,tenant_id,acquisition_id)
);
CREATE TABLE durable_job.outcomes (
  job_id text PRIMARY KEY, tenant_id text NOT NULL, acquisition_id text NOT NULL,
  outcome text NOT NULL CHECK(outcome IN ('SUCCEEDED','FAILED')),
  result jsonb, producer_receipt_id text NOT NULL UNIQUE,
  CHECK ((outcome='SUCCEEDED') = (result IS NOT NULL)),
  FOREIGN KEY(job_id,tenant_id,acquisition_id)
    REFERENCES durable_job.jobs(job_id,tenant_id,acquisition_id)
);
CREATE TABLE durable_job.cleanup (
  job_id text PRIMARY KEY, tenant_id text NOT NULL, acquisition_id text NOT NULL,
  client_slot text NOT NULL, global_slot text NOT NULL,
  FOREIGN KEY(job_id,tenant_id,acquisition_id)
    REFERENCES durable_job.jobs(job_id,tenant_id,acquisition_id)
);
CREATE FUNCTION durable_job.record_outcome(
  p_job text,p_tenant text,p_acq text,p_outcome text,p_result jsonb,p_receipt text
) RETURNS void LANGUAGE plpgsql AS $$
DECLARE j durable_job.jobs%ROWTYPE; o durable_job.outcomes%ROWTYPE;
BEGIN
  SELECT * INTO STRICT j FROM durable_job.jobs WHERE job_id=p_job FOR UPDATE;
  IF j.tenant_id IS DISTINCT FROM p_tenant OR j.acquisition_id IS DISTINCT FROM p_acq
    THEN RAISE EXCEPTION 'ownership mismatch'; END IF;
  SELECT * INTO o FROM durable_job.outcomes WHERE job_id=p_job;
  IF FOUND THEN
    IF (o.tenant_id,o.acquisition_id,o.outcome,o.result,o.producer_receipt_id)
       IS DISTINCT FROM (p_tenant,p_acq,p_outcome,p_result,p_receipt)
      THEN RAISE EXCEPTION 'conflicting outcome receipt'; END IF;
    RETURN;
  END IF;
  IF j.state<>'RUNNING' THEN RAISE EXCEPTION 'not running'; END IF;
  INSERT INTO durable_job.outcomes VALUES(p_job,p_tenant,p_acq,p_outcome,p_result,p_receipt);
END $$;
CREATE FUNCTION durable_job.finalize(p_job text,p_tenant text,p_acq text)
RETURNS text LANGUAGE plpgsql AS $$
DECLARE j durable_job.jobs%ROWTYPE; o durable_job.outcomes%ROWTYPE;
  c durable_job.cleanup%ROWTYPE; client_key text; global_key text; n integer;
BEGIN
  SELECT * INTO STRICT j FROM durable_job.jobs WHERE job_id=p_job FOR UPDATE;
  IF j.tenant_id IS DISTINCT FROM p_tenant OR j.acquisition_id IS DISTINCT FROM p_acq
    THEN RAISE EXCEPTION 'ownership mismatch'; END IF;
  SELECT * INTO o FROM durable_job.outcomes WHERE job_id=p_job;
  IF NOT FOUND THEN RAISE EXCEPTION 'no authoritative outcome receipt'; END IF;
  SELECT * INTO c FROM durable_job.cleanup WHERE job_id=p_job;
  IF FOUND THEN
    IF j.state IS DISTINCT FROM o.outcome OR j.result IS DISTINCT FROM o.result
      OR EXISTS(SELECT 1 FROM durable_job.claims WHERE job_id=p_job)
      THEN RAISE EXCEPTION 'inconsistent completed cleanup'; END IF;
    RETURN 'ALREADY_FINALIZED';
  END IF;
  IF j.state<>'RUNNING' THEN RAISE EXCEPTION 'unexpected terminal state'; END IF;
  SELECT slot INTO STRICT client_key FROM durable_job.claims
    WHERE job_id=p_job AND tenant_id=p_tenant AND acquisition_id=p_acq AND scope='client' FOR UPDATE;
  SELECT slot INTO STRICT global_key FROM durable_job.claims
    WHERE job_id=p_job AND tenant_id=p_tenant AND acquisition_id=p_acq AND scope='global' FOR UPDATE;
  UPDATE durable_job.jobs SET state=o.outcome,result=o.result WHERE job_id=p_job;
  DELETE FROM durable_job.claims WHERE job_id=p_job AND tenant_id=p_tenant
    AND acquisition_id=p_acq AND scope IN ('client','global');
  GET DIAGNOSTICS n=ROW_COUNT;
  IF n<>2 THEN RAISE EXCEPTION 'incomplete permit release'; END IF;
  INSERT INTO durable_job.cleanup VALUES(p_job,p_tenant,p_acq,client_key,global_key);
  RETURN 'FINALIZED';
END $$;
