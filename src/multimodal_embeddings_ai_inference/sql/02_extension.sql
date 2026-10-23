ALTER TABLE durable_job.jobs DROP CONSTRAINT jobs_state_check;
ALTER TABLE durable_job.jobs ADD CONSTRAINT jobs_state_check
 CHECK (state IN ('QUEUED','RUNNING','SUCCEEDED','FAILED'));
ALTER TABLE durable_job.jobs ADD COLUMN request_id text NOT NULL;
ALTER TABLE durable_job.jobs ADD COLUMN fingerprint text NOT NULL;
ALTER TABLE durable_job.jobs ADD COLUMN updated_at timestamptz NOT NULL DEFAULT clock_timestamp();
ALTER TABLE durable_job.jobs ADD UNIQUE(tenant_id,request_id);
CREATE TABLE durable_job.capacity (
 singleton boolean PRIMARY KEY CHECK(singleton),
 global_limit integer NOT NULL CHECK(global_limit>0),
 client_limit integer NOT NULL CHECK(client_limit>0 AND client_limit<=global_limit)
);
INSERT INTO durable_job.capacity VALUES (true,3,2);
CREATE FUNCTION durable_job.touch_state() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF NEW.state IS DISTINCT FROM OLD.state THEN NEW.updated_at=clock_timestamp(); END IF;
 RETURN NEW;
END $$;
CREATE TRIGGER touch_state BEFORE UPDATE ON durable_job.jobs
 FOR EACH ROW EXECUTE FUNCTION durable_job.touch_state();
