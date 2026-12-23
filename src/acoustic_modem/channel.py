
import numpy as np
from scipy.signal import convolve


def create_echo_channel(
    delay: int = 24,
    alpha: float = 0.65
) -> np.ndarray:
    """
    Create a two-path acoustic echo channel.

    h[n] = delta[n] + alpha * delta[n-delay]
    """

    if not isinstance(delay, (int, np.integer)) or delay < 1:
        raise ValueError("Delay must be a positive integer.")

    if not np.isfinite(alpha):
        raise ValueError("Echo gain must be finite.")

    h = np.zeros(delay + 1, dtype=np.float64)

    h[0] = 1.0
    h[delay] = alpha

    return h


def apply_echo_channel(
    signal: np.ndarray,
    delay: int = 24,
    alpha: float = 0.65
) -> np.ndarray:
    """
    Apply the echo channel using full linear convolution.
    """

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError("Signal must be one-dimensional.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains invalid values.")

    h = create_echo_channel(delay, alpha)

    received = convolve(
        signal,
        h,
        mode="full",
        method="auto"
    )

    return received
