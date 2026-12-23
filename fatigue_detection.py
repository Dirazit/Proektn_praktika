"""Егор. Таймер по меткам кадров. Этот модуль не требует OpenCV и PyTorch."""

import math
from dataclasses import dataclass


@dataclass
class Event:
    event: str
    start_s: float
    end_s: float
    duration_s: float
    alert_s: float | None = None


class Monitor:
    def __init__(self, blink=0.5, alarm=1.5, max_gap=0.6):
        if not (0 < blink < alarm and max_gap > 0 and math.isfinite(alarm + max_gap)):
            raise ValueError("Нужно 0 < blink < alarm и max_gap > 0.")
        self.blink, self.alarm, self.max_gap = blink, alarm, max_gap
        self.state = None
        self.begin = self.last = 0.0
        self.alert = None
        self.events = []
        self.finished = False

    def _end(self, t, next_state):
        """Событие заканчивается при смене состояния или в конце записи."""
        duration = round(t - self.begin, 6)
        name = None
        if self.state == "missing":
            name = "unavailable"
        elif self.state == "closed":
            if self.alert is not None:
                name = "prolonged_closure"
            elif next_state != "open":
                name = "interrupted"
            else:
                name = "blink" if duration < self.blink else "closure"
        if name and duration > 0:
            self.events.append(Event(name, self.begin, t, duration, self.alert))
        self.begin, self.state, self.alert = t, next_state, None

    def update(self, t, closed):
        """closed: True — закрыты оба, False — хотя бы один открыт, None — нет данных."""
        t = round(float(t), 6)
        if self.finished or not math.isfinite(t) or t < self.last:
            raise ValueError("Некорректная последовательность времени.")
        # При потере потока не продолжаем считать последнее состояние.
        if t - self.last > self.max_gap + 1e-8 and self.state != "missing":
            self._end(self.last, "missing")
        new = "missing" if closed is None else ("closed" if closed else "open")
        sound = False
        # До первого кадра с новым состоянием действует предыдущая оценка.
        if (
            self.state == "closed"
            and new != "missing"
            and self.alert is None
            and round(t - self.begin, 6) >= self.alarm
        ):
            self.alert = t
            sound = True
        if new != self.state:
            self._end(t, new)
        self.last = t
        return sound

    @property
    def elapsed(self):
        return self.last - self.begin if self.state == "closed" else 0.0

    def finish(self, end=None):
        if self.finished:
            return
        t = self.last if end is None else round(float(end), 6)
        if t < self.last or not math.isfinite(t):
            raise ValueError("Некорректная длительность.")
        if t - self.last > self.max_gap and self.state != "missing":
            self._end(self.last, "missing")
        self._end(t, None)
        self.last, self.finished = t, True

    def summary(self):
        if not self.finished:
            raise RuntimeError("Сначала завершите сеанс.")
        missing = sum(e.duration_s for e in self.events if e.event == "unavailable")
        closed = sum(e.duration_s for e in self.events if e.event != "unavailable")
        visible = round(self.last - missing, 6)
        blinks = sum(e.event == "blink" for e in self.events)
        return {
            "duration_s": self.last,
            "visible_s": visible,
            "closed_s": round(closed, 6),
            "unavailable_s": round(missing, 6),
            "blinks": blinks,
            "blinks_per_min": round(60 * blinks / visible, 3) if visible else None,
            "prolonged_closures": sum(e.alert_s is not None for e in self.events),
            "closed_time_pct": round(100 * closed / visible, 3) if visible else None,
            "coverage_pct": round(100 * visible / self.last, 3) if self.last else None,
            "blink_s": self.blink,
            "alarm_s": self.alarm,
            "max_gap_s": self.max_gap,
        }
