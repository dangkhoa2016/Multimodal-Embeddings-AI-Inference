"""Explicit provider configuration checks; no SDK import or provider I/O."""

import os

import certifi
from psycopg.conninfo import conninfo_to_dict, make_conninfo

SCHEMA_VERSION = 8


def secure_dsn(dsn, *, production):
    """Keep caller-selected credentials; supply secure TLS defaults when absent."""
    if not production:
        return dsn
    try:
        params = conninfo_to_dict(dsn)
    except Exception:
        raise ValueError("invalid database configuration") from None
    params.setdefault("sslmode", "verify-full")
    if not params.get("sslrootcert"):
        params["sslrootcert"] = certifi.where()
    return make_conninfo(**params)


def require_least_privilege():
    value = os.getenv("VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE", "0")
    if value not in ("0", "1"):
        raise ValueError("VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE must be 0 or 1")
    return value == "1"


def async_capacity():
    global_limit = int(os.getenv("VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL", "3"))
    client_limit = int(os.getenv("VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT", "2"))
    if not 1 <= client_limit <= global_limit <= 256:
        raise ValueError("invalid async capacity")
    return global_limit, client_limit


def validate_dsn(dsn, role, *, production):
    if not isinstance(role, str) or not role:
        raise ValueError("explicit runtime role required")
    try:
        params = conninfo_to_dict(dsn)
    except Exception:
        raise ValueError("invalid database configuration") from None
    if params.get("user") != role or not params.get("dbname"):
        raise ValueError("database role/name mismatch")
    host = params.get("host", "")
    if not host or "," in host or any(k in params for k in ("service", "hostaddr", "options")):
        raise ValueError("explicit single database host required")
    if production:
        if (
            host.startswith("/")
            or params.get("sslmode") != "verify-full"
            or not params.get("sslrootcert")
        ):
            raise ValueError("production requires explicit CA and TLS verify-full")
    elif not host.startswith("/"):
        raise ValueError("local checks require a Unix socket")
    return None


def runtime_role(dsn):
    """Derive the explicit identity from the connection string, never a default."""
    try:
        role = conninfo_to_dict(dsn).get("user")
    except Exception:
        raise ValueError("invalid database configuration") from None
    if not role:
        raise ValueError("explicit runtime role required")
    return role


def validate_secret_name(name):
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError("one explicit database secret reference required")
