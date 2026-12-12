import numpy as np
import pytest
import soundfile as sf

from sabha.audio import Audio, AudioError, load_audio


def tone(seconds: float, sr: int, channels: int = 1, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    mono = (amp * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.stack([mono] * channels, axis=1) if channels > 1 else mono


def test_stereo_44k_wav_becomes_16k_mono(tmp_path):
    path = tmp_path / "meeting.wav"
    sf.write(path, tone(2.0, 44100, channels=2), 44100)
    audio = load_audio(path)
    assert isinstance(audio, Audio)
    assert audio.sample_rate == 16000
    assert audio.samples.ndim == 1
    assert audio.samples.dtype == np.float32
    assert abs(audio.duration - 2.0) < 0.05


def test_mp3_is_decoded(tmp_path):
    path = tmp_path / "meeting.mp3"
    sf.write(path, tone(1.5, 16000), 16000, format="MP3")
    assert abs(load_audio(path).duration - 1.5) < 0.15


def test_unsupported_extension_is_rejected(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not audio")
    with pytest.raises(AudioError, match="Unsupported"):
        load_audio(path)


def test_corrupt_file_is_rejected(tmp_path):
    path = tmp_path / "broken.wav"
    path.write_bytes(b"RIFF\x00\x00garbage-not-a-wave-file" * 10)
    with pytest.raises(AudioError, match="Could not read"):
        load_audio(path)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    with pytest.raises(AudioError):
        load_audio(path)


def test_silent_recording_reports_no_speech(tmp_path):
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(16000 * 3, dtype=np.float32), 16000)
    with pytest.raises(AudioError, match="No speech found"):
        load_audio(path)


def test_recording_over_limit_is_rejected(tmp_path):
    path = tmp_path / "long.wav"
    sf.write(path, tone(3.0, 16000), 16000)
    with pytest.raises(AudioError, match="longer than"):
        load_audio(path, max_seconds=2)


def test_m4a_without_pyav_gives_clear_message(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def block_av(name, *args, **kwargs):
        if name == "av":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_av)
    path = tmp_path / "phone.m4a"
    path.write_bytes(b"\x00" * 100)
    with pytest.raises(AudioError, match="PyAV"):
        load_audio(path)


def test_over_limit_file_is_rejected_before_decoding(tmp_path, monkeypatch):
    path = tmp_path / "very_long.wav"
    sf.write(path, tone(3.0, 16000), 16000)

    def no_full_read(*a, **k):
        raise AssertionError("whole file decoded before the length check")

    monkeypatch.setattr("sabha.audio.sf.read", no_full_read)
    with pytest.raises(AudioError, match="longer than"):
        load_audio(path, max_seconds=2)
