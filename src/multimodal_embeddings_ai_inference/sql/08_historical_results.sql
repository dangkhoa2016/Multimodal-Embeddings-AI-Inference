-- Candidate migration. Fresh closed target only; never rewrite historical records.
BEGIN;
LOCK TABLE durable_job.cutover_gate,durable_job.schema_contract,durable_job.jobs,
 durable_job.claims,durable_job.outcomes,durable_job.cleanup,
 durable_job.historical_keys,durable_job.historical_import IN ACCESS EXCLUSIVE MODE;
DO $guard$
BEGIN
 IF (SELECT admission_open FROM durable_job.cutover_gate WHERE singleton) IS DISTINCT FROM false
 OR (SELECT version FROM durable_job.schema_contract WHERE singleton) IS DISTINCT FROM 7
 OR EXISTS(SELECT 1 FROM durable_job.jobs)
 OR EXISTS(SELECT 1 FROM durable_job.claims)
 OR EXISTS(SELECT 1 FROM durable_job.outcomes)
 OR EXISTS(SELECT 1 FROM durable_job.cleanup)
 OR EXISTS(SELECT 1 FROM durable_job.historical_keys)
 OR EXISTS(SELECT 1 FROM durable_job.historical_import)
 THEN RAISE EXCEPTION 'nonempty or unqualified historical migration target'; END IF;
END $guard$;
ALTER TABLE durable_job.historical_keys ADD COLUMN result jsonb;
ALTER TABLE durable_job.historical_keys ADD CONSTRAINT historical_terminal_result
 CHECK ((terminal_state='SUCCEEDED')=(result IS NOT NULL)
 AND (result IS NULL OR jsonb_typeof(result)='object'));
ALTER TABLE durable_job.schema_contract DROP CONSTRAINT schema_contract_version_check;
ALTER TABLE durable_job.schema_contract ADD CONSTRAINT schema_contract_version_check CHECK(version=8) NOT VALID;
UPDATE durable_job.schema_contract SET version=8 WHERE singleton;
ALTER TABLE durable_job.schema_contract VALIDATE CONSTRAINT schema_contract_version_check;
CREATE OR REPLACE FUNCTION durable_job.gateway_status(t text,k text)
RETURNS TABLE(state text,result jsonb,fingerprint text,created_at bigint,updated_at bigint,outcome_uncertain boolean,client_id text)
LANGUAGE sql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
 SELECT j.state,j.result,j.fingerprint,extract(epoch from j.created_at)::bigint,
 extract(epoch from j.updated_at)::bigint,j.outcome_uncertain,j.tenant_id
 FROM durable_job.jobs j WHERE j.tenant_id=t AND j.job_id=k
 UNION ALL
 SELECT h.terminal_state,h.result,h.fingerprint,h.created_at,h.updated_at,false,h.tenant_id
 FROM durable_job.historical_keys h WHERE h.tenant_id=t AND h.job_id=k
$$;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA durable_job FROM PUBLIC;
COMMIT;
