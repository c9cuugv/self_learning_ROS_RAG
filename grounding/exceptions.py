"""Exceptions for the grounding subsystem."""


class UngroundableSample(Exception):
    """Raised when a sample cannot be grounded and therefore must never enter
    the training feature matrix, held-out evaluation, or be answered at
    inference time.

    Carries the offending sample's identifier and a human-readable reason so
    the caller (and the grounding report) can record why the sample was
    excluded.
    """

    def __init__(self, sample_id: str, reason: str = ""):
        self.sample_id = sample_id
        self.reason = reason
        message = f"Sample {sample_id!r} is ungroundable"
        if reason:
            message += f": {reason}"
        super().__init__(message)
