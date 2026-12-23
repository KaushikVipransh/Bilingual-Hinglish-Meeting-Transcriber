import numpy as np

from sabha.audio import Audio
from sabha.gpu import MAX_GPU_SECONDS, ZEROGPU_DURATION_FACTOR, GPUTranscriber, gpu_seconds


def seconds_of_audio(seconds: float) -> Audio:
    return Audio(samples=np.zeros(int(seconds * 16000), dtype=np.float32))


class Echo:
    def transcribe(self, audio):
        return ["segments", audio.duration]


def test_gpu_time_asked_for_grows_with_the_recording_and_fits_a_free_daily_quota():
    short, long = gpu_seconds(seconds_of_audio(10)), gpu_seconds(seconds_of_audio(600))
    assert 0 < short < long
    longest_upload = gpu_seconds(seconds_of_audio(1800))  # the app refuses longer recordings
    assert longest_upload <= MAX_GPU_SECONDS <= 300  # free accounts get 5 GPU minutes a day


def test_longest_upload_is_not_refused_after_zerogpu_scales_the_request():
    # ZeroGPU multiplies the time asked for by its duration factor (1.5 on our Space, 23 Dec 2026)
    # and refuses a free account's task above 300 s: a 29:50 upload asked 288 s, became 432 s, refused.
    assert ZEROGPU_DURATION_FACTOR >= 1.5
    assert gpu_seconds(seconds_of_audio(1800)) * ZEROGPU_DURATION_FACTOR <= 300


def test_without_zerogpu_the_transcriber_is_called_directly():
    assert GPUTranscriber(Echo(), gpu=None).transcribe(seconds_of_audio(2)) == ["segments", 2.0]


def test_on_zerogpu_transcription_runs_inside_the_gpu_decorator_with_its_time_estimate():
    calls = []

    def fake_gpu(duration):
        def wrap(fn):
            def run(audio):
                calls.append(duration(audio))
                return fn(audio)

            return run

        return wrap

    result = GPUTranscriber(Echo(), gpu=fake_gpu).transcribe(seconds_of_audio(60))
    assert result == ["segments", 60.0]
    assert calls == [gpu_seconds(seconds_of_audio(60))]


def test_each_transcription_logs_audio_length_gpu_time_used_and_time_asked_for(caplog):
    import logging

    caplog.set_level(logging.INFO, logger="sabha.gpu")
    GPUTranscriber(Echo(), gpu=None).transcribe(seconds_of_audio(60))
    message = caplog.records[-1].getMessage()
    assert "60 s of audio" in message and "asked for" in message and f"{gpu_seconds(seconds_of_audio(60))} s" in message


def test_time_asked_for_leaves_a_margin_over_the_time_measured_on_the_space():
    # 23 Dec 2026: a 10-minute Hinglish recording took 78.4 s on the ZeroGPU Space.
    assert gpu_seconds(seconds_of_audio(600)) >= 1.3 * 78.4
