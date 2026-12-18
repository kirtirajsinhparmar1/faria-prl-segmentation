class PRLError(Exception):
    """Base error for an invalid input, configuration, or research operation."""


class GeometryError(PRLError):
    pass


class SafetyError(PRLError):
    pass


class SplitError(PRLError):
    pass


class CheckpointError(PRLError):
    pass
