"""noopgate: keep a change only when repeated runs show it is better than the noise."""
from .gate import Gate, Verdict
from .stats import noise_report, welch_p

__all__ = ["Gate", "Verdict", "noise_report", "welch_p"]
__version__ = "0.1.0"
