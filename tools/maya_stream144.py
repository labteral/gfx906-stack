"""Optional, content-free timing for a serial Maya client. No I/O or clock substitution."""
import math
import os


def begin():
    """Create one observer per request only when explicitly enabled."""
    return StreamTiming() if os.environ.get("MAYA_STREAM144") == "1" else None


def _time(value, lower):
    if type(value) not in (int, float) or not math.isfinite(value) or value < lower:
        raise ValueError("expected ordered, finite elapsed seconds")
    return value


def _difference(end, start):
    return None if start is None or end is None else end - start


class StreamTiming:
    """Supply elapsed seconds from one request start. Only numeric summaries leave this object."""

    def __init__(self):
        self._previous = 0.0
        self._first = self._visible = self._content = self._payload = None
        self._finish = self._hits_at_finish = self._terminal = self._done = None
        self._hits = self._finishes = 0

    def choice(self, at_s, *, content=False, reasoning=False, tool=False, finish=False):
        """One observation per parsed choice, including choices containing several signals."""
        if self._terminal is not None:
            raise ValueError("choice after stream termination")
        if not all(type(v) is bool for v in (content, reasoning, tool, finish)):
            raise TypeError("supply presence flags only")
        self._previous = _time(at_s, self._previous)
        if content:
            self._content = at_s
        if (content or tool) and self._visible is None:
            self._visible = at_s
        if content or reasoning or tool:
            self._hits += 1
            if self._first is None:
                self._first = at_s
            self._payload = at_s
        if finish:
            self._finishes += 1
            self._finish = at_s
            self._hits_at_finish = self._hits

    def terminal(self, at_s, *, done):
        """Mark [DONE] (True) or clean iterator exhaustion (False) inside the response context."""
        if type(done) is not bool:
            raise TypeError("expected a marker flag")
        if self._terminal is not None:
            raise ValueError("duplicate stream termination")
        self._terminal = _time(at_s, self._previous)
        self._done = int(done)

    def row(self, close_s, *, pause_end_s=None, next_start_s=None):
        """Use the original total duration. Optional later marks share the same request origin."""
        if self._terminal is None:
            raise ValueError("missing stream termination")
        _time(close_s, self._terminal)
        if pause_end_s is not None:
            _time(pause_end_s, close_s)
        if next_start_s is not None:
            _time(next_start_s, close_s if pause_end_s is None else pause_end_s)
        # A later payload can share a timestamp with a preceding finish.
        unique_final = self._finishes == 1 and self._hits_at_finish == self._hits
        finish = self._finish if unique_final else None
        return dict(
            payload_choices=self._hits, finish_choices=self._finishes, done=self._done,
            first_payload_s=self._first, first_text_or_tool_s=self._visible,
            last_content_s=self._content, last_payload_s=self._payload, last_finish_s=self._finish,
            terminal_s=self._terminal, close_s=close_s,
            last_content_to_finish_s=_difference(finish, self._content),
            last_payload_to_finish_s=_difference(finish, self._payload),
            finish_to_terminal_s=_difference(self._terminal, finish),
            terminal_to_close_s=close_s - self._terminal,
            finish_to_close_s=_difference(close_s, finish),
            last_payload_to_close_s=_difference(close_s, self._payload),
            gap_s=_difference(next_start_s, close_s),
            pause_s=_difference(pause_end_s, close_s),
            after_pause_to_next_s=_difference(next_start_s, pause_end_s),
        )
