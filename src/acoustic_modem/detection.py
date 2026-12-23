
import numpy as np

from .config import ModemConfig


def calculate_symbol_energies(
    waveform: np.ndarray,
    config: ModemConfig
) -> np.ndarray:
    """
    Calculate the DFT-based correlation energies
    for both BFSK frequencies.

    Parameters
    ----------
    waveform : np.ndarray
        Received one-dimensional signal.
    config : ModemConfig
        Modem configuration.

    Returns
    -------
    np.ndarray
        Energy matrix with shape (number_of_symbols, 2).
        Column 0 corresponds to f0.
        Column 1 corresponds to f1.
    """

    waveform = np.asarray(waveform, dtype=np.float64)

    if waveform.ndim != 1:
        raise ValueError("Waveform must be one-dimensional.")

    if not np.all(np.isfinite(waveform)):
        raise ValueError("Waveform contains invalid samples.")

    N = config.samples_per_symbol

    if len(waveform) == 0 or len(waveform) % N != 0:
        raise ValueError(
            "Waveform length must be a positive multiple "
            "of samples per symbol."
        )

    # Divide the received waveform into symbols.
    symbols = waveform.reshape(-1, N)

    # Sample indices within one symbol.
    n = np.arange(N)

    # Frequencies corresponding to bit 0 and bit 1.
    frequencies = np.array([
        config.f0,
        config.f1
    ])

    # Construct complex exponential templates.
    templates = np.exp(
        -1j * 2 * np.pi
        * frequencies[:, None]
        * n[None, :]
        / config.fs
    )

    # Correlation of every symbol with both frequencies.
    correlations = symbols @ templates.T

    # Squared magnitude of each correlation.
    energies = np.abs(correlations) ** 2

    return energies


def detect_bits(
    waveform: np.ndarray,
    config: ModemConfig
):
    """
    Detect transmitted bits using maximum energy detection.

    Returns
    -------
    detected_bits : np.ndarray
        Estimated binary sequence.
    energies : np.ndarray
        Energy measurements for both frequencies.
    """

    energies = calculate_symbol_energies(
        waveform,
        config
    )

    detected_bits = np.argmax(
        energies,
        axis=1
    ).astype(np.uint8)

    return detected_bits, energies
