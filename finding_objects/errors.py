class ObjectDetectorError(Exception):
    """Base application error."""


class ValidationError(ObjectDetectorError):
    """Raised when user input or file content is invalid."""


class DependencyError(ObjectDetectorError):
    """Raised when a required library is unavailable."""


class InferenceError(ObjectDetectorError):
    """Raised when model loading or inference fails."""
