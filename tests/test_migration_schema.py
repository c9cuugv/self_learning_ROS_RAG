"""
Static validation of supabase/migrations/0001_init.sql.

Task 9.3. Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.5.

IMPORTANT: There is no live Supabase/Postgres in this environment (and the
``supabase`` package is not installed), so these tests validate the migration
*statically* — that it parses, defines all three tables with the required
columns/constraints, and is re-runnable *by construction* (every DDL statement
is guarded by ``IF NOT EXISTS``). True "apply against Postgres and re-apply"
verification runs in CI against a Postgres service container
(see .github/workflows/ci.yml).
"""

import os
import re

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIGRATION_PATH = os.path.join(REPO_ROOT, "supabase", "migrations", "0001_init.sql")

REQUIRED_TABLES = ("predictions", "performance_snapshots", "training_runs")


@pytest.fixture(scope="module")
def sql() -> str:
    assert os.path.exists(MIGRATION_PATH), (
        f"Missing committed migration at {MIGRATION_PATH} (R9.1)"
    )
    with open(MIGRATION_PATH, "r") as f:
        return f.read()


@pytest.fixture(scope="module")
def sql_lower(sql) -> str:
    return sql.lower()


def _create_table_stmts(sql_lower: str) -> dict[str, str]:
    """Map each table name -> the text of its create-table statement body."""
    stmts = {}
    # Match `create table if not exists <name> ( ... );`
    for m in re.finditer(
        r"create\s+table\s+if\s+not\s+exists\s+(\w+)\s*\((.*?)\);",
        sql_lower,
        re.DOTALL,
    ):
        stmts[m.group(1)] = m.group(2)
    return stmts


class TestMigrationExistsAndParses:
    def test_all_three_tables_present(self, sql_lower):
        stmts = _create_table_stmts(sql_lower)
        for table in REQUIRED_TABLES:
            assert table in stmts, f"Table {table!r} not defined (R9.1)"

    def test_every_table_uses_if_not_exists(self, sql_lower):
        # Re-runnable by construction: each table is created only if absent.
        for table in REQUIRED_TABLES:
            assert re.search(
                rf"create\s+table\s+if\s+not\s+exists\s+{table}\b", sql_lower
            ), f"{table} must use CREATE TABLE IF NOT EXISTS (R9.2, R9.3)"

    def test_indexes_use_if_not_exists(self, sql_lower):
        # Any index created must also be guarded so re-apply does not error.
        create_index_count = len(re.findall(r"create\s+index", sql_lower))
        guarded_count = len(re.findall(r"create\s+index\s+if\s+not\s+exists",
                                       sql_lower))
        assert create_index_count > 0
        assert create_index_count == guarded_count, (
            "all indexes must use CREATE INDEX IF NOT EXISTS (R9.3)"
        )

    def test_no_destructive_statements(self, sql_lower):
        # Re-running must never drop/alter existing data (R9.3).
        for forbidden in ("drop table", "drop index", "truncate", "delete from"):
            assert forbidden not in sql_lower, (
                f"migration must not contain {forbidden!r} (R9.3)"
            )


class TestPredictionsColumns:
    def test_branch_and_scene_id_non_null(self, sql_lower):
        body = _create_table_stmts(sql_lower)["predictions"]
        # R9.4: branch and scene_id present and NOT NULL.
        assert re.search(r"\bbranch\b\s+text\s+not\s+null", body), (
            "predictions.branch must be NOT NULL (R9.4)"
        )
        assert re.search(r"\bscene_id\b\s+text\s+not\s+null", body), (
            "predictions.scene_id must be NOT NULL (R9.4)"
        )


class TestTrainingRunsColumns:
    def test_accepted_is_boolean(self, sql_lower):
        body = _create_table_stmts(sql_lower)["training_runs"]
        assert re.search(r"\baccepted\b\s+boolean", body), (
            "training_runs.accepted must be boolean (R9.5)"
        )

    def test_pre_and_post_val_accuracy_numeric_bounded(self, sql_lower):
        body = _create_table_stmts(sql_lower)["training_runs"]
        # R9.5: numeric pre/post validation accuracy in [0, 1].
        for col in ("pre_val_accuracy", "post_val_accuracy"):
            assert re.search(rf"\b{col}\b\s+real", body), (
                f"training_runs.{col} must be numeric (R9.5)"
            )
            assert re.search(rf"{col}\s+between\s+0\s+and\s+1", body), (
                f"training_runs.{col} must be constrained to [0,1] (R9.5)"
            )
