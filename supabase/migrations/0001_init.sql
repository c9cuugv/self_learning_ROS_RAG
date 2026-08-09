-- 0001_init.sql — schema for the self-learning spatial agent
--
-- Requirements: 9.1, 9.4, 9.5
--
-- This migration is written to be idempotent and re-runnable (R9.2, R9.3):
--   * every table uses `create table if not exists`
--   * every index uses `create index if not exists`
-- so applying it to an empty database creates all three tables, and
-- re-applying it over an existing database is a no-op that neither alters
-- existing data nor raises an error.
--
-- NOTE: true "apply against Postgres" verification happens in CI, where a
-- Postgres service container is available (see .github/workflows/ci.yml).
-- The committed unit test (tests/test_migration_schema.py) validates this
-- file *statically* (parses, required tables/columns/constraints, re-runnable
-- by construction) because no live Postgres/Supabase is available locally.

-- ---------------------------------------------------------------------------
-- predictions
-- ---------------------------------------------------------------------------
-- Grounding-provenance columns `branch` and `scene_id` are non-null on insert
-- (R9.4). `scene_id` carries a non-empty default so the NOT NULL constraint
-- holds even for legacy inserts that omit it.
create table if not exists predictions (
    id            bigint generated always as identity primary key,
    question      text        not null,
    predicted     text        not null check (predicted in ('left','right')),
    actual        text        not null check (actual   in ('left','right')),
    correct       boolean     not null,
    score         int         not null check (score in (-1, 1)),
    confidence    real        not null default 0.0 check (confidence between 0 and 1),
    branch        text        not null default 'unknown',   -- A_geometry|B_vision|C_ungrounded
    scene_id      text        not null default 'unknown',
    created_at    timestamptz not null default now()
);
create index if not exists predictions_created_at_idx on predictions (created_at desc);

-- ---------------------------------------------------------------------------
-- performance_snapshots
-- ---------------------------------------------------------------------------
create table if not exists performance_snapshots (
    id                     bigint generated always as identity primary key,
    total_predictions      int         not null,
    correct_predictions    int         not null,
    accuracy               real        not null,
    cumulative_score       int         not null,
    moving_avg_accuracy    real        not null,
    worst_streak_sum       int,
    worst_streak_severity  text,
    needs_retraining       boolean     not null default false,
    created_at             timestamptz not null default now()
);
create index if not exists snapshots_created_at_idx on performance_snapshots (created_at desc);

-- ---------------------------------------------------------------------------
-- training_runs
-- ---------------------------------------------------------------------------
-- `accepted` records the retrainer's accept/reject decision as a boolean, and
-- pre_val_accuracy / post_val_accuracy are numeric values constrained to the
-- inclusive range 0.0 .. 1.0 (R9.5).
create table if not exists training_runs (
    id                   bigint generated always as identity primary key,
    severity             text        not null,
    streak_sum           int         not null,
    streak_length        int         not null,
    misclassified_count  int         not null,
    finetune_samples     int         not null,
    learning_rate        real        not null,
    accepted             boolean     not null default false,  -- was the checkpoint kept?
    pre_val_accuracy     real        check (pre_val_accuracy  is null or (pre_val_accuracy  between 0 and 1)),
    post_val_accuracy    real        check (post_val_accuracy is null or (post_val_accuracy between 0 and 1)),
    metrics              jsonb       not null default '{}'::jsonb,
    created_at           timestamptz not null default now()
);
create index if not exists training_runs_created_at_idx on training_runs (created_at desc);
