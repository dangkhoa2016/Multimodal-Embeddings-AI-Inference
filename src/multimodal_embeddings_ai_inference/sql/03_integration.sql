ALTER TABLE durable_job.jobs ADD COLUMN created_at timestamptz NOT NULL DEFAULT clock_timestamp();
ALTER TABLE durable_job.jobs ADD COLUMN producer_digest text;
ALTER TABLE durable_job.jobs ADD COLUMN outcome_uncertain boolean NOT NULL DEFAULT false;
