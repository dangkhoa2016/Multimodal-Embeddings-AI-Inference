-- Fresh isolated candidate only. Never apply directly to live data.
BEGIN;
CREATE TABLE durable_job.schema_contract (
 singleton boolean PRIMARY KEY CHECK(singleton), version integer NOT NULL CHECK(version=7)
);
INSERT INTO durable_job.schema_contract VALUES(true,7);
CREATE TABLE durable_job.historical_keys (
 job_id text PRIMARY KEY CHECK(job_id ~ '^[0-9a-f]{64}$'),
 tenant_id text NOT NULL,
 request_id text, -- legacy registry may retain only the exact hashed key
 fingerprint text NOT NULL CHECK(fingerprint ~ '^[0-9a-f]{64}$'),
 terminal_state text NOT NULL CHECK(terminal_state IN ('SUCCEEDED','FAILED')),
 created_at bigint NOT NULL CHECK(created_at>=0),
 updated_at bigint NOT NULL CHECK(updated_at>=created_at),
 evidence_sha256 text NOT NULL CHECK(evidence_sha256 ~ '^[0-9a-f]{64}$'),
 UNIQUE(tenant_id,request_id)
);
CREATE TABLE durable_job.historical_import (
 singleton boolean PRIMARY KEY CHECK(singleton),
 snapshot_sha256 text NOT NULL CHECK(snapshot_sha256 ~ '^[0-9a-f]{64}$'),
 record_count integer NOT NULL CHECK(record_count>=0)
);
REVOKE ALL ON durable_job.schema_contract,durable_job.historical_keys,durable_job.historical_import FROM PUBLIC;
CREATE OR REPLACE FUNCTION durable_job.gateway_status(t text,k text)
RETURNS TABLE(state text,result jsonb,fingerprint text,created_at bigint,updated_at bigint,outcome_uncertain boolean,client_id text)
LANGUAGE sql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
 SELECT j.state,j.result,j.fingerprint,extract(epoch from j.created_at)::bigint,
 extract(epoch from j.updated_at)::bigint,j.outcome_uncertain,j.tenant_id
 FROM durable_job.jobs j WHERE j.tenant_id=t AND j.job_id=k
 UNION ALL
 SELECT CASE WHEN h.terminal_state='FAILED' THEN 'FAILED' ELSE 'HISTORICAL_UNAVAILABLE' END,
 NULL::jsonb,h.fingerprint,h.created_at,h.updated_at,false,h.tenant_id
 FROM durable_job.historical_keys h WHERE h.tenant_id=t AND h.job_id=k
$$;
CREATE OR REPLACE FUNCTION durable_job.gateway_admit_controlled(t text,k text,fp text,acq text)
RETURNS TABLE(disposition text,acquisition text) LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
DECLARE h durable_job.historical_keys%ROWTYPE;
BEGIN
 IF (SELECT admission_open FROM durable_job.cutover_gate WHERE singleton FOR SHARE) IS DISTINCT FROM true
 OR NOT EXISTS(SELECT 1 FROM durable_job.historical_import WHERE singleton) THEN
  RETURN QUERY SELECT 'HOLD'::text,NULL::text; RETURN;
 END IF;
 SELECT * INTO h FROM durable_job.historical_keys WHERE job_id=k;
 IF FOUND THEN
  RETURN QUERY SELECT CASE WHEN h.tenant_id<>t THEN 'NOT_FOUND' WHEN h.fingerprint<>fp THEN 'CONFLICT' ELSE 'HISTORICAL' END::text,NULL::text;
  RETURN;
 END IF;
 RETURN QUERY SELECT * FROM durable_job.gateway_admit(t,k,fp,acq);
END $$;
CREATE FUNCTION durable_job.runtime_contract()
RETURNS TABLE(schema_version integer,global_limit integer,client_limit integer,admission_open boolean)
LANGUAGE sql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
 SELECT s.version,c.global_limit,c.client_limit,g.admission_open
 FROM durable_job.schema_contract s CROSS JOIN durable_job.capacity c CROSS JOIN durable_job.cutover_gate g
 WHERE s.singleton AND c.singleton AND g.singleton
$$;
REVOKE ALL ON FUNCTION durable_job.runtime_contract() FROM PUBLIC;
COMMIT;
