import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("deploy_space", ROOT / "scripts" / "deploy_space.py")
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


def test_space_gets_the_app_and_its_package_but_nothing_else():
    files = deploy.space_files(ROOT)
    assert files["app.py"] == ROOT / "app.py"
    assert files["README.md"] == ROOT / "space" / "README.md"
    assert files["requirements.txt"] == ROOT / "space" / "requirements.txt"
    assert "sabha/asr.py" in files and "sabha/gpu.py" in files
    assert all(name in ("app.py", "README.md", "requirements.txt") or name.startswith("sabha/") for name in files)
    assert not any(name.endswith((".pyc", ".pdf")) or "__pycache__" in name for name in files)


def test_space_card_runs_app_py_with_gradio_and_names_the_model():
    card = (ROOT / "space" / "README.md").read_text(encoding="utf-8")
    header = card.split("---")[1]
    assert "sdk: gradio" in header and "app_file: app.py" in header
    assert "Vipranshkaushik/whisper-large-v3-turbo-hinglish" in header


def test_space_requirements_pin_a_zerogpu_torch_and_the_tested_transformers():
    lines = (ROOT / "space" / "requirements.txt").read_text(encoding="utf-8").split()
    assert "torch==2.13.0" in lines  # newest version the ZeroGPU docs list
    assert any(line.startswith("transformers==") for line in lines)
    assert "spaces" in lines


def test_space_installs_the_speaker_model_library():
    lines = (ROOT / "space" / "requirements.txt").read_text(encoding="utf-8").split()
    assert "pyannote.audio==4.2.0" in lines
