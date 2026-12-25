"""Turn memory (25 Dec. 2026): the car remembers the order of the turns it took, and from the second lap
on knows which turn comes next.

It learns from its own wheel, not from a map of a known board: a "turn" is a stretch of more than
`min_s` seconds with the wheel more than `wheel_off` % off centre - its side (left or right) and how
long it lasted. The turns of the run so far are kept in order. Once the last `match` turns taken
repeat an earlier stretch of the list (same sides, hard or not alike), the car is going round again,
and the turn that followed that earlier stretch is the one coming next.

Used for one thing: a hard turn (one that lasted at least `hard_s` - a U-turn) coming next means
slowing down for it from the end of the turn before - in time, where the camera alone sees it only
when it is already there (25 Dec. 23:24, Yair: the second U-turn, after the two left bends, came too
close to the edge).
"""
from __future__ import annotations


class TurnMemory:
    def __init__(self, wheel_off: float = 35.0, min_s: float = 0.4, hard_s: float = 1.4, match: int = 2):
        self.wheel_off, self.min_s, self.hard_s, self.match = wheel_off, min_s, hard_s, match
        self.turns: list[tuple[int, float]] = []     # (side: +1 right / -1 left, seconds)
        self.gaps: list[float] = []                   # seconds from the turn before to each turn's start
        self._side = 0
        self._t = 0.0
        self._since = 0.0                             # seconds since the last turn ended
        self.next_turn = None                         # (side, seconds) expected next, or None
        self.next_gap = None                          # ...and how long after the turn before it began
        self._gap_before = 0.0
        self.lead = 1.0                               # slow for it this long before it is expected

    def _alike(self, a, b) -> bool:
        # the same side, and both hard or both not: the length of an ordinary bend varies from lap to lap
        return a[0] == b[0] and (a[1] >= self.hard_s) == (b[1] >= self.hard_s)

    def _predict(self):
        k, n = self.match, len(self.turns)
        self.next_turn = None
        if n < k + 1:
            return
        last = self.turns[-k:]
        for start in range(n - k - 1, -1, -1):       # the latest earlier stretch alike
            if all(self._alike(self.turns[start + j], last[j]) for j in range(k)):
                self.next_turn = self.turns[start + k]
                self.next_gap = self.gaps[start + k]
                return

    def update(self, wheel: float, dt: float):
        side = 1 if wheel > 50.0 + self.wheel_off else (-1 if wheel < 50.0 - self.wheel_off else 0)
        if side == self._side:
            self._t += dt
            if side == 0:
                self._since += dt
            return
        if self._side != 0:
            if self._t >= self.min_s:
                self.gaps.append(self._gap_before)
                self.turns.append((self._side, self._t))
                self._predict()
                self._since = 0.0
            else:
                self._since += self._t                # a flick of the wheel: still the straight
        else:
            self._gap_before = self._since
        self._side, self._t = side, dt

    @property
    def in_turn(self) -> bool:
        return self._side != 0 and self._t >= self.min_s

    @property
    def hard_next(self) -> bool:
        """A hard turn (a U-turn) is the next one, and the car is not in a turn now."""
        return (self.next_turn is not None and self.next_turn[1] >= self.hard_s and not self.in_turn
                and self._since >= (self.next_gap or 0.0) - self.lead)
