
from dataclasses import dataclass
from math import isclose


@dataclass(frozen=True)
class ModemConfig:

    fs: int = 16000

    f0: float = 1000.0
    f1: float = 2000.0

    symbol_duration: float = 0.020

    amplitude: float = 1.0

    preamble_bits: str = (
        "11010011100100010110100001110101"
    )

    def __post_init__(self):

        if self.fs <= 0:
            raise ValueError("Sampling frequency must be positive.")

        if self.symbol_duration <= 0:
            raise ValueError("Symbol duration must be positive.")

        samples = self.fs * self.symbol_duration

        if not isclose(samples, round(samples), abs_tol=1e-9):
            raise ValueError(
                "Sampling frequency × symbol duration "
                "must be an integer."
            )

        if self.f0 == self.f1:
            raise ValueError("BFSK frequencies must be different.")

        if not (0 < self.f0 < self.fs / 2):
            raise ValueError("f0 violates the Nyquist condition.")

        if not (0 < self.f1 < self.fs / 2):
            raise ValueError("f1 violates the Nyquist condition.")

        if self.amplitude <= 0:
            raise ValueError("Amplitude must be positive.")

        if not self.preamble_bits or any(
            bit not in "01" for bit in self.preamble_bits
        ):
            raise ValueError("Invalid preamble.")

    @property
    def samples_per_symbol(self) -> int:
        return round(self.fs * self.symbol_duration)

    @property
    def bit_rate(self) -> float:
        return 1.0 / self.symbol_duration
