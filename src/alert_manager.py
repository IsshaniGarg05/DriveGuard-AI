"""Audio warning, TTS announcement, cooldown, and alert history manager."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None  # type: ignore

from config import DriveGuardSettings
from src.risk_engine import RiskAssessment


ALERT_MESSAGES: Dict[str, str] = {
    "drowsiness": "Warning! Your eyes appear to be closed. Please stay alert.",
    "distraction": "Please focus on the road.",
    "phone": "Phone usage detected. Please avoid using your phone while driving.",
    "critical": "High driving risk detected. Please stop safely and take a break.",
}


@dataclass
class AlertRecord:
    """Single logged warning event."""

    timestamp_iso: str
    category: str
    severity: str
    risk_score: float
    message: str
    reasons: str
    audible: bool


class AlertManager:
    """Manages audio alerts, voice announcements, cooldowns, and mute state."""

    def __init__(self, settings: DriveGuardSettings, enable_audio_thread: bool = True) -> None:
        self.settings = settings
        self.muted: bool = not settings.sound_enabled
        self.history: List[AlertRecord] = []
        self._last_alert_time: float = 0.0
        self._last_category_time: Dict[str, float] = {}
        self._audio_queue: queue.Queue = queue.Queue(maxsize=4)
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        if enable_audio_thread:
            self._worker = threading.Thread(target=self._audio_loop, daemon=True)
            self._worker.start()

    def update_settings(self, settings: DriveGuardSettings) -> None:
        self.settings = settings
        self.muted = not settings.sound_enabled

    def set_muted(self, muted: bool) -> None:
        self.muted = muted

    def _audio_loop(self) -> None:
        tts_engine = None
        try:
            import pyttsx3

            tts_engine = pyttsx3.init()
            tts_engine.setProperty("rate", 170)
        except Exception:
            tts_engine = None

        while not self._stop_event.is_set():
            try:
                category, message = self._audio_queue.get(timeout=0.3)
            except queue.Empty:
                continue

            if self.muted:
                continue

            # Distinct warning tone patterns by severity
            if winsound is not None:
                try:
                    if category == "critical":
                        for freq in (1200, 900, 1200):
                            winsound.Beep(freq, 180)
                    elif category == "phone":
                        winsound.Beep(1000, 220)
                        winsound.Beep(1000, 220)
                    elif category == "drowsiness":
                        winsound.Beep(880, 320)
                    else:
                        winsound.Beep(720, 200)
                except Exception:
                    pass

            if self.settings.voice_enabled and tts_engine is not None:
                try:
                    tts_engine.say(message)
                    tts_engine.runAndWait()
                except Exception:
                    pass

    def maybe_trigger(
        self,
        assessment: RiskAssessment,
        now_ts: Optional[float] = None,
    ) -> Optional[AlertRecord]:
        """Evaluate whether to trigger an alert respecting cooldown rules."""
        category = assessment.alert_category
        if category == "none" or assessment.risk_level == "LOW":
            return None

        now = time.monotonic() if now_ts is None else now_ts
        cooldown = max(1.0, float(self.settings.alert_cooldown_sec))

        # Critical bypasses non-critical cooldown only if >= half cooldown elapsed
        min_global = cooldown * 0.5 if category == "critical" else cooldown
        if (now - self._last_alert_time) < min_global:
            return None
        if (now - self._last_category_time.get(category, -1e9)) < cooldown:
            return None

        self._last_alert_time = now
        self._last_category_time[category] = now

        msg = ALERT_MESSAGES.get(category, ALERT_MESSAGES["distraction"])
        record = AlertRecord(
            timestamp_iso=datetime.now().isoformat(timespec="seconds"),
            category=category,
            severity=assessment.risk_level,
            risk_score=assessment.risk_score,
            message=msg,
            reasons="; ".join(assessment.reasons),
            audible=not self.muted,
        )
        self.history.append(record)

        if not self.muted and self._worker is not None:
            try:
                self._audio_queue.put_nowait((category, msg))
            except queue.Full:
                pass

        return record

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)
