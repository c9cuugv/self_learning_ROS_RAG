"""
API Configuration.

Loads and validates Supabase credentials from environment variables.

Requirements: 9.6 (missing/empty creds), 9.7 (set-but-invalid creds).

Design notes
------------
* The heavy/optional ``python-dotenv`` dependency is imported lazily and
  degrades to a no-op when it is not installed, so importing this module
  never crashes unrelated imports in environments where the API extras are
  not present (e.g. the Branch A / Python 3.14 offline test environment).
* The validation logic lives in pure, injectable functions
  (:func:`validate_credentials`) that api startup calls explicitly, so it can
  be unit-tested without a live Supabase connection, the ``supabase`` package,
  or any network access.
* Backwards-compatible behaviour is preserved: the module still raises at
  import time when the required credentials are unset/empty.
"""

import os
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# Optional dotenv loading (import-safe)
# ---------------------------------------------------------------------------
try:  # pragma: no cover - trivial import shim
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))
except Exception:  # ImportError, or any load failure — stay import-safe
    def load_dotenv(*_args, **_kwargs):  # type: ignore
        return False


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class CredentialError(RuntimeError):
    """Base class for credential configuration errors."""


class MissingCredentialError(CredentialError):
    """Raised when a required credential is unset or empty (R9.6)."""


class InvalidCredentialError(CredentialError):
    """Raised when a credential is set but malformed/invalid (R9.7)."""


# ---------------------------------------------------------------------------
# Validation (pure, injectable — safe to unit test offline)
# ---------------------------------------------------------------------------
def validate_supabase_url(url: str) -> None:
    """
    Validate that ``url`` is a non-empty, well-formed https Supabase URL.

    Raises:
        MissingCredentialError: if ``url`` is unset/empty.
        InvalidCredentialError: if ``url`` is set but malformed (R9.7).
    """
    if not url or not str(url).strip():
        raise MissingCredentialError(
            "Missing SUPABASE_URL. Set it in .env or as an environment variable."
        )
    parsed = urlparse(str(url).strip())
    if parsed.scheme != "https" or not parsed.netloc:
        raise InvalidCredentialError(
            f"Invalid SUPABASE_URL {url!r}: expected a well-formed https URL "
            "(e.g. https://<project>.supabase.co)."
        )


def validate_supabase_key(key: str) -> None:
    """
    Validate that ``key`` is a non-empty, plausibly-formed Supabase anon key.

    Raises:
        MissingCredentialError: if ``key`` is unset/empty.
        InvalidCredentialError: if ``key`` is set but obviously malformed
            (contains whitespace or is implausibly short) (R9.7).
    """
    if not key or not str(key).strip():
        raise MissingCredentialError(
            "Missing SUPABASE_ANON_KEY. "
            "Set it in .env or as an environment variable."
        )
    stripped = str(key).strip()
    if any(ch.isspace() for ch in stripped) or len(stripped) < 20:
        raise InvalidCredentialError(
            "Invalid SUPABASE_ANON_KEY: the key is malformed "
            "(unexpected whitespace or implausibly short)."
        )


def validate_credentials(url: str, key: str) -> None:
    """
    Validate both Supabase credentials, halting before any connection.

    This is the function api startup calls before establishing a persistence
    connection. It raises an identifying error for the *first* problem found
    (R9.6 for missing/empty, R9.7 for set-but-invalid).
    """
    validate_supabase_url(url)
    validate_supabase_key(key)


# ---------------------------------------------------------------------------
# Module-level credentials
# ---------------------------------------------------------------------------
SUPABASE_URL: str = os.environ.get("SUPABASE_URL", "")
SUPABASE_ANON_KEY: str = os.environ.get("SUPABASE_ANON_KEY", "")

# Preserve historical behaviour: fail fast at import when creds are unset/empty.
# (Set-but-invalid creds are surfaced by validate_credentials(), which api
# startup calls explicitly, so a malformed value is caught before any
# persistence connection is established.)
if not SUPABASE_URL or not SUPABASE_ANON_KEY:
    raise MissingCredentialError(
        "Missing SUPABASE_URL or SUPABASE_ANON_KEY. "
        "Set them in .env or as environment variables."
    )
