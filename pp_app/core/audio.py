"""Audio output for the place-preference experiment (pygame mixer).

Two engines:

* ``ToneEngine``  - the stimulus of the original script: a 440 Hz carrier,
  amplitude-modulated with a per-zone modulation frequency / depth, streamed in
  small chunks. Silence outside all zones; optional white-noise burst when new
  stimuli are deployed.
* ``FileEngine``  - plays a user-chosen audio file (wav/ogg/mp3/flac) while the
  animal is inside the matching zone, silence otherwise.
"""

from __future__ import annotations

import threading
import time

import numpy as np

CHUNK_SIZE = 1024


def _init_mixer(sample_rate=44100, channels=1):
    try:
        import pygame
    except ImportError as exc:
        raise RuntimeError("Sound output needs the package pygame, which is not installed.\n"
                           "Install it with:  python -m pip install pygame") from exc
    if pygame.mixer.get_init() is None:
        pygame.mixer.init(frequency=sample_rate, size=-16, channels=channels, buffer=1024)
    return pygame.mixer.get_init()  # (frequency, format, channels) actually obtained


def generate_tone_chunk(start_sample, mod_freq, mod_depth, n, sample_rate, carrier_freq, volume=1.0):
    """AM tone exactly as in the original script (scaled by ``volume``)."""
    t = (np.arange(n) + start_sample) / sample_rate
    carrier = np.sin(2 * np.pi * carrier_freq * t)
    # Oscillates between (1 - depth) and 1.0; depth 1.0 = full AM.
    modulator = (1.0 - mod_depth) + mod_depth * 0.5 * (1.0 + np.sin(2 * np.pi * mod_freq * t))
    return (carrier * modulator * 32767 * volume).astype(np.int16)


def generate_white_noise(n, volume=1.0):
    return (np.random.uniform(-1, 1, n) * 12000 * volume).astype(np.int16)


class ToneEngine:
    def __init__(self, carrier_freq=440.0, volume=1.0, sample_rate=44100):
        self.carrier_freq = carrier_freq
        self.volume = volume
        self.sample_rate = sample_rate
        self.zone_parameters = [(2.0, 0.5)] * 8   # (mod_freq, depth) for zone 0..7
        self.current_zone = 0
        self.noise_burst_remaining = 0
        self._stop = threading.Event()
        self._thread = None
        self.error = None

    def set_zone(self, zone: int) -> None:
        self.current_zone = zone

    def trigger_noise_burst(self, seconds: float) -> None:
        self.noise_burst_remaining = int(seconds * self.sample_rate)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="audio", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        try:
            import pygame
            pygame.mixer.quit()
        except Exception:
            pass

    def _run(self):
        try:
            import pygame
            freq, _, channels = _init_mixer(self.sample_rate, 1)
            self.sample_rate = freq
            channel = pygame.mixer.Channel(0)
            clock = 0
            while not self._stop.is_set():
                zone = self.current_zone
                m_freq, m_depth = self.zone_parameters[zone]
                if zone == 0 and self.noise_burst_remaining <= 0:
                    chunk = np.zeros(CHUNK_SIZE, dtype=np.int16)
                else:
                    chunk = generate_tone_chunk(clock, m_freq, m_depth, CHUNK_SIZE, freq,
                                                self.carrier_freq, self.volume)
                    if self.noise_burst_remaining > 0:
                        noise = generate_white_noise(CHUNK_SIZE, self.volume)
                        chunk = np.clip(chunk.astype(np.int32) + noise, -32768, 32767).astype(np.int16)
                        self.noise_burst_remaining -= CHUNK_SIZE
                if channels > 1:  # some systems refuse mono output
                    chunk = np.ascontiguousarray(np.repeat(chunk[:, None], channels, axis=1))
                sound = pygame.sndarray.make_sound(chunk)
                while channel.get_queue() and not self._stop.is_set():
                    time.sleep(0.002)
                channel.queue(sound)
                clock += CHUNK_SIZE
        except Exception as exc:  # reported by the session
            self.error = exc


class FileEngine:
    def __init__(self, files: dict[int, str], loop=True, volume=1.0):
        self.files = {int(k): v for k, v in files.items() if v}
        self.loop = loop
        self.volume = volume
        self.current_zone = 0
        self._sounds = {}
        self._channel = None

    def start(self) -> None:
        import pygame
        _init_mixer(44100, 2)
        for zone, path in self.files.items():
            try:
                snd = pygame.mixer.Sound(path)
            except Exception as exc:
                raise RuntimeError(f"Cannot load audio file for zone {zone}: {path}\n{exc}") from exc
            snd.set_volume(self.volume)
            self._sounds[zone] = snd
        self._channel = pygame.mixer.Channel(0)

    def set_zone(self, zone: int) -> None:
        if zone == self.current_zone:
            return
        self.current_zone = zone
        self._channel.stop()
        snd = self._sounds.get(zone)
        if snd is not None:
            self._channel.play(snd, loops=-1 if self.loop else 0)

    def stop(self) -> None:
        try:
            import pygame
            if self._channel:
                self._channel.stop()
            pygame.mixer.quit()
        except Exception:
            pass
