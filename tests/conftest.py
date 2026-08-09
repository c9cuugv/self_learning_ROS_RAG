"""
Shared pytest/hypothesis configuration.

Registers hypothesis profiles so property-based tests run >=100 generated
iterations per run (R13.6). CI selects the "ci" profile via the
HYPOTHESIS_PROFILE environment variable; local runs default to "dev" (also
>=100). Per-test @settings(max_examples=...) still override these profiles.
"""

import os

from hypothesis import settings

# Both profiles satisfy the >=100 iterations requirement.
settings.register_profile("dev", max_examples=100, deadline=None)
settings.register_profile("ci", max_examples=200, deadline=None)

settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))
