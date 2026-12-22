"""Publish the app to its Hugging Face Space (ZeroGPU).

    python scripts/deploy_space.py [--repo USER/NAME]

Needs a Hugging Face login with write access (`hf auth login`). Copies only the app, the `sabha`
package and the Space's own README and requirements; sets GROQ_API_KEY as a Space secret if it
is in the environment (the value is never printed).
"""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "Vipranshkaushik/sabha"


def space_files(root: Path = ROOT) -> dict[str, Path]:
    files = {"app.py": root / "app.py", "README.md": root / "space" / "README.md",
             "requirements.txt": root / "space" / "requirements.txt"}
    for path in sorted((root / "sabha").rglob("*.py")):
        if "__pycache__" not in path.parts:
            files[path.relative_to(root).as_posix()] = path
    return files


def main() -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=REPO)
    repo = parser.parse_args().repo
    api = HfApi()
    api.create_repo(repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)
    if os.environ.get("GROQ_API_KEY"):
        api.add_space_secret(repo, "GROQ_API_KEY", os.environ["GROQ_API_KEY"])
        print("GROQ_API_KEY secret set")
    else:
        print("GROQ_API_KEY is not in the environment: add it in the Space settings")
    operations = [CommitOperationAdd(name, str(path)) for name, path in space_files().items()]
    api.create_commit(repo, operations, commit_message="Deploy app", repo_type="space")
    print(f"https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    main()
