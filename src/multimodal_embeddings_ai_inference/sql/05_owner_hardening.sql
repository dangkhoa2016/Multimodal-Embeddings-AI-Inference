-- Run all migrations as the chosen restricted schema owner.
-- Ownership is inherited from the executing role, not a hardcoded name.
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA durable_job FROM PUBLIC;
