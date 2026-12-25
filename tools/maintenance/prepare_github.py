from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "01_Fundamentals").is_dir() and (p / "README.md").is_file())

gitignore = ROOT / ".gitignore"

patterns = [
    "__pycache__/",
    "*.pyc",
    ".idea/",
    ".vscode/",
    ".venv/",
    "venv/",
    ".env",
    ".env.*",
    "!.env.example",
    "results/",
    "results_*/",
    "validation_reports/",
    "checkpoints/",
    "runs/",
    "wandb/",
    "*.log",
    "*.tmp",
    ".DS_Store",
    "Thumbs.db",
]

content = (
    gitignore.read_text(encoding="utf-8-sig")
    if gitignore.exists()
    else ""
)

existing = {
    line.strip()
    for line in content.splitlines()
}

missing = [
    pattern
    for pattern in patterns
    if pattern not in existing
]

if missing:
    with gitignore.open("a", encoding="utf-8") as f:
        f.write("\n\n# Project ignore rules\n")

        for pattern in missing:
            f.write(pattern + "\n")
            print(f"[ADDED] {pattern}")
else:
    print("[PASS] All ignore rules exist.")

print("[PASS] .gitignore checked.")

if not (ROOT / "LICENSE").exists():
    print("[WARN] Choose a project license before release.")
else:
    print("[PASS] LICENSE exists.")

print("\nGitHub preparation completed.")