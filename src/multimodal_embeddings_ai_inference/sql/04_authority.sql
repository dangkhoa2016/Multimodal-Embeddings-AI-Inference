-- Local isolated schema only. Runtime roles never own schema/tables.
REVOKE ALL ON SCHEMA durable_job FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA durable_job FROM PUBLIC;
ALTER TABLE durable_job.jobs ADD COLUMN recovery_after timestamptz NOT NULL DEFAULT '-infinity';
CREATE INDEX pending_recovery ON durable_job.jobs(recovery_after,job_id) WHERE state='RUNNING';

CREATE FUNCTION durable_job.gateway_status(t text,k text)
RETURNS TABLE(state text,result jsonb,fingerprint text,created_at bigint,updated_at bigint,outcome_uncertain boolean,client_id text)
LANGUAGE sql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
 SELECT j.state,j.result,j.fingerprint,extract(epoch from j.created_at)::bigint,
 extract(epoch from j.updated_at)::bigint,j.outcome_uncertain,j.tenant_id
 FROM durable_job.jobs j WHERE j.tenant_id=t AND j.job_id=k
$$;
CREATE FUNCTION durable_job.gateway_admit(t text,k text,fp text,acq text)
RETURNS TABLE(disposition text,acquisition text)
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
DECLARE limits durable_job.capacity%ROWTYPE; j durable_job.jobs%ROWTYPE;
BEGIN
 SELECT * INTO STRICT limits FROM durable_job.capacity WHERE singleton FOR UPDATE;
 SELECT * INTO j FROM durable_job.jobs WHERE job_id=k;
 IF FOUND THEN
  IF j.tenant_id<>t THEN RETURN QUERY SELECT 'NOT_FOUND'::text,NULL::text;
  ELSIF j.fingerprint<>fp THEN RETURN QUERY SELECT 'CONFLICT'::text,NULL::text;
  ELSE RETURN QUERY SELECT 'EXISTING'::text,j.acquisition_id; END IF;
  RETURN;
 END IF;
 IF (SELECT count(*) FROM durable_job.claims WHERE scope='global')>=limits.global_limit OR
    (SELECT count(*) FROM durable_job.claims WHERE scope='client' AND tenant_id=t)>=limits.client_limit THEN
  RETURN QUERY SELECT 'FULL'::text,NULL::text; RETURN;
 END IF;
 INSERT INTO durable_job.jobs(job_id,tenant_id,acquisition_id,state,request_id,fingerprint)
 VALUES(k,t,acq,'QUEUED',k,fp);
 INSERT INTO durable_job.claims VALUES ('client',acq,k,t,acq),('global',acq,k,t,acq);
 RETURN QUERY SELECT 'CREATED'::text,acq;
END $$;
CREATE FUNCTION durable_job.coordinator_start(t text,k text,a text,cap text)
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
BEGIN
 IF cap IS NULL OR cap !~ '^[a-f0-9]{64}$' THEN RAISE EXCEPTION 'invalid capability'; END IF;
 UPDATE durable_job.jobs SET state='RUNNING',producer_digest=encode(sha256(convert_to(cap,'UTF8')),'hex')
 WHERE job_id=k AND tenant_id=t AND acquisition_id=a AND state='QUEUED'
 AND (SELECT count(*) FROM durable_job.claims WHERE job_id=k)=2;
 RETURN FOUND;
END $$;
CREATE FUNCTION durable_job.coordinator_touch(t text,k text,a text,uncertain boolean)
RETURNS void LANGUAGE sql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
 UPDATE durable_job.jobs SET updated_at=clock_timestamp(),outcome_uncertain=outcome_uncertain OR uncertain
 WHERE job_id=k AND tenant_id=t AND acquisition_id=a AND state='RUNNING'
 AND (uncertain OR NOT outcome_uncertain)
$$;
CREATE FUNCTION durable_job.producer_receipt(t text,k text,a text,cap text,o text,r jsonb,rid text)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
DECLARE d text;
BEGIN
 SELECT producer_digest INTO d FROM durable_job.jobs WHERE job_id=k AND tenant_id=t AND acquisition_id=a FOR UPDATE;
 IF d IS NULL OR cap IS NULL OR d IS DISTINCT FROM encode(sha256(convert_to(cap,'UTF8')),'hex')
 THEN RAISE EXCEPTION 'producer authority rejected' USING ERRCODE='42501'; END IF;
 PERFORM durable_job.record_outcome(k,t,a,o,r,rid);
END $$;
CREATE FUNCTION durable_job.recovery_finalize(t text,k text,a text)
RETURNS text LANGUAGE sql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
 SELECT durable_job.finalize(k,t,a)
$$;
-- One job per transaction. Skip contested locks; defer failed jobs, never infer outcome.
CREATE FUNCTION durable_job.recover_one()
RETURNS text LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
DECLARE j durable_job.jobs%ROWTYPE;
BEGIN
 SELECT x.* INTO j FROM durable_job.jobs x
 WHERE x.state='RUNNING' AND x.recovery_after<=clock_timestamp()
 AND EXISTS(SELECT 1 FROM durable_job.outcomes o WHERE o.job_id=x.job_id)
 ORDER BY x.recovery_after,x.job_id LIMIT 1 FOR UPDATE OF x SKIP LOCKED;
 IF NOT FOUND THEN RETURN 'EMPTY'; END IF;
 BEGIN
  PERFORM durable_job.finalize(j.job_id,j.tenant_id,j.acquisition_id);
  RETURN 'FINALIZED';
 EXCEPTION WHEN OTHERS THEN
  UPDATE durable_job.jobs SET recovery_after=clock_timestamp()+interval '5 seconds' WHERE job_id=j.job_id;
  RETURN 'DEFERRED';
 END;
END $$;
REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA durable_job FROM PUBLIC;
