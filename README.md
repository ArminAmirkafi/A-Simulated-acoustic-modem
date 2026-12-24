# A-Simulated-Acoustic-Modem

A Python implementation of a simulated binary frequency-shift keying (BFSK) acoustic communication system. This project was developed as a digital signal processing project at Shahid Beheshti University, with a modular modem implementation, evaluation notebooks, generated measurements, figures, and a final project report.

## Overview

The system transmits ASCII text through a synthetic audio channel:

1. Converts an ASCII payload into binary data.
2. Prepends a 32-bit synchronization preamble.
3. Modulates each bit with one of two carrier frequencies.
4. Optionally passes the signal through a simulated multipath echo channel.
5. Measures frequency-domain symbol energies.
6. Selects the stronger frequency for each symbol.
7. Removes the preamble and reconstructs the original text.

The default configuration uses:

| Parameter | Default |
| --- | --- |
| Sampling rate | 16 kHz |
| Binary 0 frequency | 1 kHz |
| Binary 1 frequency | 2 kHz |
| Symbol duration | 20 ms |
| Symbol rate | 50 symbols/s |
| Samples per symbol | 320 |
| Amplitude | 1.0 |

## Features

- Configurable BFSK modulation and demodulation
- ASCII payload encoding and validation
- Fixed synchronization preamble
- DFT/correlation-based symbol-energy detection
- Maximum-energy bit detection
- Two-path echo channel simulation
- 16-bit WAV file export
- Frame and payload performance metrics
- Unit tests for configuration, encoding, modulation, synchronization, and reception
- Jupyter notebooks covering DSP analysis and final system evaluation

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The core package depends on NumPy, SciPy, Matplotlib, and pandas.

## Quick Start

```python
from acoustic_modem.config import ModemConfig
from acoustic_modem.transmitter import build_transmission, save_wav
from acoustic_modem.receiver import receive_frame

config = ModemConfig()
frame_bits, payload_bits, transmitted = build_transmission(
    "DSP",
    config,
)

received = receive_frame(transmitted, config)

print(received["text"])
print(received["preamble_errors"])

save_wav(transmitted, "outputs/wav/dsp-message.wav", config)
```

To keep the receiver assumptions explicit, the built-in `receive_frame` function expects a known symbol timing, a complete frame, and no partially overlapping payload. The current packet format is:

```text
[32-bit preamble][8 bits per ASCII character]
```

## Echo Channel Example

```python
from acoustic_modem.channel import apply_echo_channel

echoed = apply_echo_channel(
    transmitted,
    delay=24,
    alpha=0.65,
)
```

The echo response is the equivalent of an impulse response containing a direct path and a delayed, scaled reflection. The current receiver does not include automatic channel equalization or timing recovery.

## Running Tests

```bash
pytest
```

The test suite is located in `test/` and covers:

- Default modem configuration
- ASCII bit conversion
- Frame construction
- Phase continuity between symbols
- Synchronization and symbol detection
- Transmitter and receiver behavior

## Project Structure

```text
.
├── notebooks/                 # DSP experiments and final evaluation
├── outputs/
│   ├── csv/                   # Extracted metrics and comparison data
│   ├── figures/               # Generated plots
│   └── wav/                   # Example and generated audio samples
├── src/acoustic_modem/
│   ├── channel.py             # Multipath echo channel
│   ├── config.py              # System parameters and validation
│   ├── detection.py           # DFT-energy symbol detection
│   ├── encoding.py            # ASCII and frame bit conversion
│   ├── receiver.py            # Frame extraction and decoding
│   ├── synchronization.py     # Synchronization utilities
│   └── transmitter.py         # BFSK modulation and WAV export
├── test/                      # Pytest unit tests
├── pyproject.toml             # Package metadata and dependencies
└── Acoustic_Modem_Full_Report_Word.docx
```

## Notebooks

The notebooks document the design and evaluation stages:

- `Acoustic_Modem_Section_1.ipynb`
- `Acoustic_Modem_Section_2.ipynb`
- `Acoustic_Modem_Section_3.ipynb`
- `Acoustic_Modem_Part_4.ipynb`
- `Acoustic_Modem_Part_5_Final_Evaluation.ipynb`

They include filtering, synchronization, carrier analysis, inverse-system experiments, echo-channel evaluation, waveform reconstruction, and final performance measurements.

## Limitations

This is a simulated, educational implementation rather than a production modem. It currently assumes an ASCII-only payload and does not implement automatic timing acquisition, robust forward error correction, automatic gain control, or full channel equalization.
fret not!! I will try to complete it over time!

## License

This project is licensed under the [MIT License](LICENSE).
