from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np


@dataclass(frozen=True, slots=True, eq=False)
class Traces:
    """
    A batch of traces whose activities are integer codes, stored one trace after another.

    Encoding a batch once and handing it to several checkers spares each checker the hashing of
    activity names. Arrays of another integer dtype are stored as int64.

    - codes: [E] The activity of each event, as an index into `alphabet`.
    - offsets: [B + 1] Where each trace starts in `codes`, then where the last one ends, so that
        trace `i` is `codes[offsets[i]:offsets[i + 1]]`.
    - alphabet: The activity name of each code. Names a model does not mention match no
        constraint of it but still count as events.

    Raises:
        ValueError: If the offsets do not split `codes` into traces, or a code lies outside
            the alphabet.

    Example:
        >>> traces = Traces(
        ...     codes=np.array([0, 1, 2, 2]), offsets=np.array([0, 3, 4]), alphabet=('a', 'b', 'c')
        ... )
        >>> len(traces)
        2
        >>> Traces.from_names([['a', 'b'], ['b']]).codes
        array([0, 1, 1])
    """

    codes: np.ndarray
    offsets: np.ndarray
    alphabet: tuple[str, ...]

    def __post_init__(self) -> None:
        codes = np.asarray(self.codes, dtype=np.int64)
        offsets = np.asarray(self.offsets, dtype=np.int64)
        if codes.ndim != 1 or offsets.ndim != 1 or len(offsets) == 0:
            raise ValueError('The codes and the offsets of a batch are one-dimensional.')
        if offsets[0] != 0 or offsets[-1] != len(codes) or (np.diff(offsets) < 0).any():
            raise ValueError('The offsets of a batch rise from 0 to the number of events.')
        if len(codes) and (codes.min() < 0 or codes.max() >= len(self.alphabet)):
            raise ValueError('Every code of a batch indexes its alphabet.')
        object.__setattr__(self, 'codes', codes)
        object.__setattr__(self, 'offsets', offsets)
        object.__setattr__(self, 'alphabet', tuple(self.alphabet))

    def __len__(self) -> int:
        """How many traces the batch holds."""
        return len(self.offsets) - 1

    @classmethod
    def from_names(cls, traces: Iterable[Sequence[str]]) -> Self:
        """
        Encode traces of activity names, each distinct name taking the next code as it first
        occurs.

        Args:
            traces: One sequence of activity names per trace. A `str` is a sequence of
                one-character activity names.
        """
        codes: dict[str, int] = {}
        encoded = [
            np.fromiter(
                (codes.setdefault(name, len(codes)) for name in trace), np.int64, len(trace)
            )
            for trace in traces
        ]
        lengths = np.fromiter(map(len, encoded), np.int64, len(encoded))
        return cls(
            codes=np.concatenate([np.zeros(0, np.int64), *encoded]),
            offsets=np.concatenate([np.zeros(1, np.int64), np.cumsum(lengths)]),
            alphabet=tuple(codes),
        )
