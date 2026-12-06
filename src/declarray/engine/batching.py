from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from typing import Self

import numpy as np

# The most array elements the statistics of one chunk may allocate, which bounds peak memory
MEMORY_BUDGET = 32_000_000


@dataclass(frozen=True, slots=True, eq=False)
class Batch:
    """
    Traces coded by a `Vocabulary`, stored one trace after another.

    - codes: [E] The activity code of each event, the reserved code included.
    - offsets: [B + 1] Where each trace starts in `codes`, then where the last one ends.
    """

    codes: np.ndarray
    offsets: np.ndarray

    def __len__(self) -> int:
        """How many traces the batch holds."""
        return len(self.offsets) - 1

    @property
    def lengths(self) -> np.ndarray:
        """[B] How many events each trace holds."""
        return np.diff(self.offsets)

    def take(self, traces: slice | np.ndarray) -> Self:
        """
        The batch of the chosen traces, in the order chosen.

        Args:
            traces: A slice of the traces, or the [N] index of each trace taken.
        """
        starts, stops = self.offsets[:-1][traces], self.offsets[1:][traces]
        lengths = stops - starts
        # The row of each taken event: its trace's start, plus its position within the trace
        rows = np.repeat(starts - np.cumsum(lengths) + lengths, lengths) + np.arange(lengths.sum())
        return type(self)(
            codes=self.codes[rows],
            offsets=np.concatenate([np.zeros(1, np.int64), np.cumsum(lengths)]),
        )

    def distinct(self) -> tuple[Self, np.ndarray]:
        """
        The distinct traces of the batch, in order of first occurrence, and the [B] index of
        each trace among them.
        """
        index: dict[bytes, int] = {}
        # A trace seen for the first time takes the next index, a repeated one its earlier index
        inverse = np.fromiter(
            (
                index.setdefault(self.codes[start:stop].tobytes(), len(index))
                for start, stop in pairwise(self.offsets.tolist())
            ),
            np.int64,
            len(self),
        )
        # Indices are handed out in order of first occurrence, so sorting keeps that order
        _, first = np.unique(inverse, return_index=True)
        return self.take(first), inverse

    def chunks(self, n_codes: int, per_trace: int = 0) -> Iterator[slice]:
        """
        Split the batch into consecutive slices whose statistics stay within `MEMORY_BUDGET`.

        A trace costs its [A, A] pair statistics, its [length + 1, A] cumulative counts, and
        whatever the caller allocates per trace on top. A slice always holds at least one trace,
        however large, so a single trace above the budget still gets checked.

        Args:
            n_codes: How many activity codes the traces use, the reserved code included.
            per_trace: How many further elements the caller allocates per trace, such as one row
                of a [T, K] result.
        """
        costs = n_codes * n_codes + (self.lengths + 1) * n_codes + per_trace
        start, used = 0, 0
        for index, cost in enumerate(costs.tolist()):
            # Close the current slice when the next trace would overflow it
            if index > start and used + cost > MEMORY_BUDGET:
                yield slice(start, index)
                start, used = index, 0
            used += cost
        if start < len(self):
            yield slice(start, len(self))
