"""
Tests for Supabase credential validation in api/config.py.

Task 9.2. Validates: Requirements 9.6 (missing/empty), 9.7 (set-but-invalid).

api/__init__.py pulls in FastAPI (an optional extra not installed offline), so
we load api/config.py directly by file path under a synthetic module name.
This exercises the real module without importing the `api` package and without
needing fastapi/supabase/network.
"""

import importlib.util
import os

import pytest

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "api",
    "config.py",
)

VALID_URL = "https://my-project.supabase.co"
VALID_KEY = "a" * 40


def _load_config(monkeypatch, url=VALID_URL, key=VALID_KEY):
    """Load api/config.py standalone with the given env, bypassing the package."""
    monkeypatch.setenv("SUPABASE_URL", url)
    monkeypatch.setenv("SUPABASE_ANON_KEY", key)
    spec = importlib.util.spec_from_file_location("config_under_test", CONFIG_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # runs module-level credential check
    return module


class TestModuleImportBehaviour:
    def test_import_succeeds_with_creds_set(self, monkeypatch):
        cfg = _load_config(monkeypatch)
        assert cfg.SUPABASE_URL == VALID_URL
        assert cfg.SUPABASE_ANON_KEY == VALID_KEY

    def test_import_raises_when_creds_unset(self, monkeypatch):
        # R9.6: preserve historical fail-fast behaviour at import.
        monkeypatch.delenv("SUPABASE_URL", raising=False)
        monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
        spec = importlib.util.spec_from_file_location("config_unset", CONFIG_PATH)
        module = importlib.util.module_from_spec(spec)
        with pytest.raises(RuntimeError):
            spec.loader.exec_module(module)


class TestValidateCredentials:
    def test_valid_credentials_pass(self, monkeypatch):
        cfg = _load_config(monkeypatch)
        cfg.validate_credentials(VALID_URL, VALID_KEY)  # no raise

    def test_missing_url_raises_missing(self, monkeypatch):
        cfg = _load_config(monkeypatch)
        with pytest.raises(cfg.MissingCredentialError):
            cfg.validate_credentials("", VALID_KEY)

    def test_missing_key_raises_missing(self, monkeypatch):
        cfg = _load_config(monkeypatch)
        with pytest.raises(cfg.MissingCredentialError):
            cfg.validate_credentials(VALID_URL, "   ")

    @pytest.mark.parametrize("bad_url", [
        "ftp://my-project.supabase.co",   # wrong scheme
        "http://my-project.supabase.co",  # not https
        "not-a-url",                      # no scheme/host
        "https://",                       # no host
    ])
    def test_malformed_url_raises_invalid(self, monkeypatch, bad_url):
        # R9.7: set-but-invalid URL halts before any connection.
        cfg = _load_config(monkeypatch)
        with pytest.raises(cfg.InvalidCredentialError):
            cfg.validate_credentials(bad_url, VALID_KEY)

    @pytest.mark.parametrize("bad_key", [
        "has whitespace inside key aaaaaaaaaaaaaaaaaaaa",  # whitespace
        "tooshort",                                        # implausibly short
    ])
    def test_malformed_key_raises_invalid(self, monkeypatch, bad_key):
        # R9.7: set-but-invalid key halts before any connection.
        cfg = _load_config(monkeypatch)
        with pytest.raises(cfg.InvalidCredentialError):
            cfg.validate_credentials(VALID_URL, bad_key)
