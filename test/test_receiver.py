
#simply run the following "python -m pytest test/ -v"
import numpy as np

from acoustic_modem.config import ModemConfig
from acoustic_modem.transmitter import build_transmission
from acoustic_modem.detection import (
    calculate_symbol_energies,
    detect_bits
)
from acoustic_modem.receiver import receive_frame


def test_energy_detector():

    config = ModemConfig()

    bits = np.array([0, 1, 1, 0, 0, 1])

    from acoustic_modem.transmitter import modulate_bits

    waveform = modulate_bits(bits, config)

    detected_bits, energies = detect_bits(
        waveform,
        config
    )

    np.testing.assert_array_equal(
        detected_bits,
        bits
    )

    assert energies.shape == (6, 2)


def test_armin_message_recovery():

    config = ModemConfig()

    message = "Armin"

    _, _, waveform = build_transmission(
        message,
        config
    )

    result = receive_frame(
        waveform,
        config
    )

    assert result["text"] == message

    assert result["preamble_errors"] == 0


def test_phase_independent_detection():

    config = ModemConfig()

    bits = np.array([0, 1, 0, 1])

    N = config.samples_per_symbol

    n = np.arange(N)

    phases = [0.4, 1.2, 2.1, 0.8]

    waveform = []

    for bit, phase in zip(bits, phases):

        frequency = config.f1 if bit else config.f0

        symbol = np.cos(
            2 * np.pi * frequency * n / config.fs
            + phase
        )

        waveform.extend(symbol)

    detected_bits, _ = detect_bits(
        np.array(waveform),
        config
    )

    np.testing.assert_array_equal(
        detected_bits,
        bits
    )


def test_symbol_energy():

    config = ModemConfig()

    bits = np.array([0, 1])

    from acoustic_modem.transmitter import modulate_bits

    waveform = modulate_bits(bits, config)

    energies = calculate_symbol_energies(
        waveform,
        config
    )

    assert energies[0, 0] > energies[0, 1]
    assert energies[1, 1] > energies[1, 0]


def test_closely_spaced_tone_detection():

    # Original symbol duration: 20 ms
    config = ModemConfig(
        f0=1000.0,
        f1=1025.0,
        symbol_duration=0.020
    )

    bits = np.array([
        0, 1, 1, 0, 1, 0, 0, 1,
        1, 0, 1, 1, 0, 0, 1, 0
    ])

    from acoustic_modem.transmitter import modulate_bits

    waveform = modulate_bits(bits, config)

    detected_bits, energies = detect_bits(
        waveform,
        config
    )

    np.testing.assert_array_equal(
        detected_bits,
        bits
    )

    assert energies.shape == (len(bits), 2)


def test_closely_spaced_tones_40ms():

    config = ModemConfig(
        f0=1000.0,
        f1=1025.0,
        symbol_duration=0.040
    )

    bits = np.array([0, 1, 1, 0, 1, 0])

    from acoustic_modem.transmitter import modulate_bits

    waveform = modulate_bits(bits, config)

    detected_bits, energies = detect_bits(
        waveform,
        config
    )

    np.testing.assert_array_equal(
        detected_bits,
        bits
    )
