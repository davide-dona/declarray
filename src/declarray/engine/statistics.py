from functools import cached_property

import numpy as np

from declarray.engine.batching import Batch


class TraceStatistics:
    """Per-trace statistics of a batch of encoded traces."""

    def __init__(self, traces: Batch, n_codes: int) -> None:
        """
        Args:
            traces: The traces of the batch, coded in `[0, n_codes)`.
            n_codes: How many activity codes the traces use, the reserved code included.
        """
        self.n_traces = len(traces)
        self.n_codes = n_codes
        # The code of every event, one trace after another
        self._codes = traces.codes
        # The length of each trace
        self._lengths = traces.lengths
        # The index in the event array of the first event of each trace
        self._starts = traces.offsets[:-1]
        # The trace each event belongs to
        self._trace = np.repeat(np.arange(self.n_traces), self._lengths)
        # The position of each event inside its trace, counting from 0
        self._position = np.arange(len(self._codes)) - self._starts[self._trace]

    @cached_property
    def count(self) -> np.ndarray:
        """[T, A] How many times each activity occurs."""
        counts = np.bincount(self._keys, minlength=self.n_traces * self.n_codes)
        return counts.reshape(self.n_traces, self.n_codes)

    @cached_property
    def present(self) -> np.ndarray:
        """[T, A] Whether each activity occurs."""
        return self.count > 0

    @cached_property
    def init(self) -> np.ndarray:
        """[T] The first activity, or -1 for an empty trace."""
        return self._activity_at(self._starts)

    @cached_property
    def end(self) -> np.ndarray:
        """[T] The last activity, or -1 for an empty trace."""
        return self._activity_at(self._starts + self._lengths - 1)

    @cached_property
    def first(self) -> np.ndarray:
        """[T, A] The position of the first occurrence of each activity, or -1 if absent."""
        return self._position_of(self._group_starts)

    @cached_property
    def last(self) -> np.ndarray:
        """[T, A] The position of the last occurrence of each activity, or -1 if absent."""
        return self._position_of(self._group_ends)

    @cached_property
    def bigram(self) -> np.ndarray:
        """[T, A, A] How many times activity `a` is immediately followed by activity `b`."""
        # Two consecutive events form a bigram only if they belong to the same trace
        adjacent = self._trace[1:] == self._trace[:-1]
        keys = (self._trace[:-1] * self.n_codes + self._codes[:-1]) * self.n_codes
        keys = (keys + self._codes[1:])[adjacent]
        counts = np.bincount(keys, minlength=self.n_traces * self.n_codes * self.n_codes)
        return counts.reshape(self.n_traces, self.n_codes, self.n_codes)

    def alternate_response_fails(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        [T, K] Whether some `a[k]` has no `b[k]` after it before the next `a[k]` or the trace
        end.

        Args:
            a: [K] The code of each constraint's first activity.
            b: [K] The code of each constraint's second activity.
        """
        # Each `a` is checked up to the next `a` of its trace, or up to the end of the trace
        trace_ends = self._starts[self._trace] + self._lengths[self._trace]
        following = np.where(self._same_as_next, np.roll(self._order, -1), trace_ends[self._order])
        return self._some_gap_lacks(
            occurring=a, lacking=b, gap_starts=self._order, gap_stops=following
        )

    def alternate_precedence_fails(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        [T, K] Whether some `b[k]` has no `a[k]` before it since the previous `b[k]` or the
        trace start.

        Args:
            a: [K] The code of each constraint's first activity.
            b: [K] The code of each constraint's second activity.
        """
        # Each `b` is checked back to the previous `b` of its trace, or to the start of the trace
        before_starts = self._starts[self._trace] - 1
        preceding = np.where(
            self._same_as_previous, np.roll(self._order, 1), before_starts[self._order]
        )
        return self._some_gap_lacks(
            occurring=b, lacking=a, gap_starts=preceding, gap_stops=self._order
        )

    @cached_property
    def _keys(self) -> np.ndarray:
        """[E] The (trace, activity) group of each event, as `trace * A + activity`."""
        return self._trace * self.n_codes + self._codes

    @cached_property
    def _order(self) -> np.ndarray:
        """[E] The events sorted by group, each group in event order thanks to a stable sort."""
        return np.argsort(self._keys, kind='stable')

    @cached_property
    def _same_as_next(self) -> np.ndarray:
        """[E] Whether each sorted event shares its group with the next sorted event."""
        keys = self._keys[self._order]
        same = np.zeros(len(keys), bool)
        same[:-1] = keys[1:] == keys[:-1]
        return same

    @cached_property
    def _same_as_previous(self) -> np.ndarray:
        """[E] Whether each sorted event shares its group with the previous sorted event."""
        # The last sorted event never shares a group with a next one, so the roll brings False
        return np.roll(self._same_as_next, 1)

    @cached_property
    def _group_starts(self) -> np.ndarray:
        """[G] The index in `_order` of the first event of each (trace, activity) group."""
        return np.flatnonzero(~self._same_as_previous)

    @cached_property
    def _group_ends(self) -> np.ndarray:
        """[G] The index in `_order` of the last event of each (trace, activity) group."""
        return np.flatnonzero(~self._same_as_next)

    def _some_gap_lacks(
        self,
        occurring: np.ndarray,
        lacking: np.ndarray,
        gap_starts: np.ndarray,
        gap_stops: np.ndarray,
    ) -> np.ndarray:
        """
        [T, K] Whether some gap at an occurrence of `occurring[k]` holds no `lacking[k]`.

        Args:
            occurring: [K] The activity whose occurrences each open or close a gap.
            lacking: [K] The activity each gap must hold.
            gap_starts: [E] For each sorted event, the event index just before its gap.
            gap_stops: [E] For each sorted event, the event index just after its gap.
        """
        # Count only the activities some gap must hold, one column each
        columns, column_of = np.unique(lacking, return_inverse=True)
        counts = self._cumulative(columns)
        # A gap lacks an activity when its count is the same at both ends: [E, C]
        lacks = counts[gap_stops] == counts[gap_starts + 1]
        return self._any_per_group(lacks)[:, occurring, column_of]

    def _cumulative(self, columns: np.ndarray) -> np.ndarray:
        """
        [E + 1, C] How many times each activity of `columns` occurs among the first `i` events.

        The counts are int32, which halves the memory they move: no chunk holds 2^31 events.
        """
        column = np.full(self.n_codes, -1, np.int64)
        column[columns] = np.arange(len(columns))
        events = np.flatnonzero(column[self._codes] >= 0)
        cumulative = np.zeros((len(self._codes) + 1, len(columns)), np.int32)
        cumulative[events + 1, column[self._codes[events]]] = 1
        return np.cumsum(cumulative, axis=0, out=cumulative)

    def _activity_at(self, events: np.ndarray) -> np.ndarray:
        """[T] The activity of one event per trace, or -1 for an empty trace."""
        activities = np.full(self.n_traces, -1, np.int64)
        nonempty = self._lengths > 0
        activities[nonempty] = self._codes[events[nonempty]]
        return activities

    def _position_of(self, sorted_events: np.ndarray) -> np.ndarray:
        """[T, A] The position of one sorted event per group, or -1 for an absent activity."""
        positions = np.full(self.n_traces * self.n_codes, -1, np.int64)
        events = self._order[sorted_events]
        positions[self._keys[events]] = self._position[events]
        return positions.reshape(self.n_traces, self.n_codes)

    def _any_per_group(self, flags: np.ndarray) -> np.ndarray:
        """
        [T, A, C] Whether any sorted event of each (trace, activity) group raises each of the
        [E, C] flags.
        """
        grouped = np.zeros((self.n_traces * self.n_codes, flags.shape[1]), bool)
        if len(flags):
            starts = self._group_starts
            grouped[self._keys[self._order[starts]]] = np.logical_or.reduceat(flags, starts)
        return grouped.reshape(self.n_traces, self.n_codes, flags.shape[1])
