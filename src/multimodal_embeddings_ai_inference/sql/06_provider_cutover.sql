-- Candidate-only additive schema. Apply only to a fresh isolated database.
ALTER TABLE durable_job.jobs ADD COLUMN producer_execution text;
ALTER TABLE durable_job.jobs ADD COLUMN producer_model text;
ALTER TABLE durable_job.jobs ADD COLUMN producer_revision text;
ALTER TABLE durable_job.jobs ADD COLUMN producer_profile text;
CREATE FUNCTION durable_job.producer_begin(t text,k text,a text,cap text,fp text,
 execution text,model_id text,revision text,profile text)
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
BEGIN
 IF execution IS NULL OR execution !~ '^[a-f0-9]{32}$'
 OR revision IS NULL OR revision !~ '^[a-f0-9]{40}$'
 OR profile IS NULL OR profile !~ '^[a-f0-9]{64}$'
 OR model_id NOT IN ('qwen3-vl-embedding-8b','wemm-embedding-9b') THEN
  RAISE EXCEPTION 'invalid execution identity';
 END IF;
 UPDATE durable_job.jobs SET producer_execution=execution,producer_model=model_id,
 producer_revision=revision,producer_profile=profile
 WHERE job_id=k AND tenant_id=t AND acquisition_id=a AND state='RUNNING'
 AND producer_execution IS NULL AND fingerprint=fp
 AND producer_digest=encode(sha256(convert_to(cap,'UTF8')),'hex');
 RETURN FOUND;
END $$;
CREATE FUNCTION durable_job.producer_complete(t text,k text,a text,cap text,execution text,r jsonb)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
DECLARE j durable_job.jobs%ROWTYPE;
BEGIN
 SELECT * INTO STRICT j FROM durable_job.jobs WHERE job_id=k AND tenant_id=t AND acquisition_id=a FOR UPDATE;
 IF execution IS NULL OR j.producer_execution IS DISTINCT FROM execution
 OR cap IS NULL OR j.producer_digest IS DISTINCT FROM encode(sha256(convert_to(cap,'UTF8')),'hex')
 OR r IS NULL OR r->>'model' IS DISTINCT FROM j.producer_model
 OR r->>'revision' IS DISTINCT FROM j.producer_revision
 OR r#>>'{embedding_metadata,config_sha256}' IS DISTINCT FROM j.producer_profile
 THEN RAISE EXCEPTION 'producer execution mismatch' USING ERRCODE='42501'; END IF;
 PERFORM durable_job.record_outcome(k,t,a,'SUCCEEDED',r,execution);
END $$;
REVOKE ALL ON FUNCTION durable_job.producer_begin(text,text,text,text,text,text,text,text,text),durable_job.producer_complete(text,text,text,text,text,jsonb) FROM PUBLIC;
-- All new admissions blocked until controlled cutover is authorized.
CREATE TABLE durable_job.cutover_gate(singleton boolean PRIMARY KEY CHECK(singleton), admission_open boolean NOT NULL);
INSERT INTO durable_job.cutover_gate VALUES(true,false);
CREATE FUNCTION durable_job.gateway_admit_controlled(t text,k text,fp text,acq text)
RETURNS TABLE(disposition text,acquisition text) LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,durable_job AS $$
BEGIN
 IF NOT (SELECT admission_open FROM durable_job.cutover_gate WHERE singleton FOR SHARE) THEN
  RETURN QUERY SELECT 'HOLD'::text,NULL::text; RETURN;
 END IF;
 RETURN QUERY SELECT * FROM durable_job.gateway_admit(t,k,fp,acq);
END $$;
REVOKE ALL ON FUNCTION durable_job.gateway_admit_controlled(text,text,text,text) FROM PUBLIC;
