-- Quotes, approvals and the audit log (ARCHITECTURE §6, decision D-31).
-- Applied once, in order, by deskgraph.api.postgres.apply_migrations.

CREATE TABLE quotes (
    id               uuid PRIMARY KEY,
    idempotency_key  text NOT NULL UNIQUE,
    request_sha256   text NOT NULL,
    status           text NOT NULL
        CHECK (status IN ('pending_approval', 'approved', 'rejected', 'expired')),
    underlying       text NOT NULL,
    notional         double precision NOT NULL CHECK (notional > 0),
    price            double precision NOT NULL,
    request          jsonb NOT NULL,
    result           jsonb NOT NULL,
    lineage          jsonb NOT NULL,
    created_by       text NOT NULL,
    created_role     text NOT NULL,
    created_at       timestamptz NOT NULL,
    expires_at       timestamptz NOT NULL
);

CREATE INDEX quotes_status_idx ON quotes (status);

-- One decision per quote: the unique quote_id enforces it in the database too.
CREATE TABLE approvals (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    quote_id    uuid NOT NULL UNIQUE REFERENCES quotes (id),
    approver    text NOT NULL,
    role        text NOT NULL CHECK (role IN ('trader', 'desk_head')),
    decision    text NOT NULL CHECK (decision IN ('approved', 'rejected')),
    comment     text,
    decided_at  timestamptz NOT NULL
);

CREATE TABLE audit_log (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at          timestamptz NOT NULL,
    actor       text NOT NULL,
    role        text,
    action      text NOT NULL,
    entity      text NOT NULL,
    payload     jsonb NOT NULL,
    request_id  text NOT NULL,
    trace_id    text
);

CREATE INDEX audit_log_entity_idx ON audit_log (entity);

-- The audit log is append-only: updates and deletes raise an error.
CREATE FUNCTION audit_log_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only: % is not allowed', TG_OP;
END;
$$;

CREATE TRIGGER audit_log_no_update_or_delete
    BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_append_only();
