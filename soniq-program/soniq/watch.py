"""What's going on in Cyberwave right now: is the simulation running, and which speaker is switched on?

This is what lets Soniq start by itself. It only reads, except for `play`, which switches the scene's speakers
when you pick a sound in the app. It never starts or stops a simulation.
"""
from __future__ import annotations

from typing import Optional

SWITCH = "/sensors/0/parameters/enable_speaker"


class SimWatch:
    def __init__(self, cw, environment: str, speakers: dict[str, str], log=print):
        """speakers: test sound name -> speaker twin slug."""
        self.cw, self.environment, self.log = cw, environment, log
        self.speakers = speakers
        self._ids: dict[str, str] = {}
        self._env: Optional[str] = None

    def _twin(self, sound: str) -> str:
        if sound not in self._ids:
            self._ids[sound] = str(self.cw.twin(twin_id=self.speakers[sound], environment_id=self.environment).uuid)
        return self._ids[sound]

    def _environment(self) -> str:
        if self._env is None:
            self._env = str(self.cw.environments.get(self.environment).uuid)
        return self._env

    def sim(self) -> tuple[Optional[str], str]:
        """(simulation id, "running" | "loading" | "off")"""
        s = self.cw.environments.simulations.get_active(self._environment())
        return (None, "off") if s is None else (str(s.simulation_id), str(s.status))

    def playing(self) -> list[str]:
        """Which test sounds have their speaker switched on."""
        on = []
        for sound in self.speakers:
            r = self.cw.twins.get_universal_schema_at_path(self._twin(sound), SWITCH)
            v = r.get("value") if isinstance(r, dict) else getattr(r, "value", None)
            if str(v).lower() == "true":
                on.append(sound)
        return on

    def play(self, sound: str) -> None:
        """Switch this sound's speaker on and the others off."""
        on = self.playing()
        for s in self.speakers:
            if (s in on) != (s == sound):
                self.cw.twins.patch_universal_schema(self._twin(s), SWITCH, s == sound)
                self.log(f"speaker {s.replace('_', ' ')}: {'on' if s == sound else 'off'}")
