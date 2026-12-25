
"""
Quadruped Locomotion Lab
Project Validation Tool

检查内容：
1. 工程目录结构
2. Python 语法
3. Python 第三方依赖
4. Windows 绝对路径
5. MuJoCo XML 文件
6. MuJoCo 模型加载
7. GitHub 必要文件
8. 生成 CSV、JSON、Markdown 检测报告

本程序不会执行学习章节中的控制代码。
"""

from pathlib import Path
from datetime import datetime
import ast
import csv
import importlib.util
import json
import re
import sys
import tokenize
import xml.etree.ElementTree as ET


# ==================================================
# 1. Configuration
# ==================================================

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "01_Fundamentals").is_dir() and (p / "README.md").is_file())

REPORT_DIR = ROOT / "validation_reports"

EXPECTED_SCRIPTS = 35

CHECK_MUJOCO_LOADING = True

IGNORE_DIRS = {
    ".git",
    ".idea",
    ".vscode",
    "__pycache__",
    ".venv",
    "venv",
    "third_party",
    "results",
    "validation_reports",
    "checkpoints",
    "runs",
    "wandb",
}

REQUIRED_FILES = [
    "README.md",
    "ROADMAP.md",
    "requirements.txt",
    ".gitignore",
]

REQUIRED_DIRS = [
    "01_Fundamentals",
    "02_Simulation_Basics/MuJoCo",
    "03_Robot_Platforms/Unitree_Go2/01_Model_Analysis",
    "03_Robot_Platforms/Unitree_Go2/02_Fixed_Base_Control",
    "03_Robot_Platforms/Unitree_Go2/03_Standing_Control",
    "03_Robot_Platforms/Unitree_Go2/04_Gait_Control",
    "03_Robot_Platforms/Unitree_Go2/05_Centroidal_Dynamics",
]

MODEL_FILES = [
    "02_Simulation_Basics/MuJoCo/single_joint.xml",
    "third_party/mujoco_menagerie/unitree_go2/scene.xml",
]

RESULTS = []

SCRIPT_PATHS = []


# ==================================================
# 2. Utilities
# ==================================================

def relative_path(path):
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def record(category, target, status, message=""):
    item = {
        "category": category,
        "target": str(target),
        "status": status,
        "message": str(message),
    }

    RESULTS.append(item)

    print(
        f"[{status:4}] "
        f"{category:18} | "
        f"{target} | "
        f"{message}"
    )


def section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def should_ignore(path):
    parts = path.relative_to(ROOT).parts

    return any(
        part in IGNORE_DIRS
        or part.startswith("results_")
        for part in parts
    )


def read_python(path):
    with tokenize.open(str(path)) as file:
        return file.read()


# ==================================================
# 3. Project structure
# ==================================================

def check_project_structure():
    section("01. PROJECT STRUCTURE")

    for name in REQUIRED_DIRS:
        path = ROOT / name

        record(
            "Directory",
            name,
            "PASS" if path.is_dir() else "FAIL",
            "Directory exists"
            if path.is_dir()
            else "Directory missing",
        )


# ==================================================
# 4. GitHub files
# ==================================================

def check_github_files():
    section("02. GITHUB FILES")

    for name in REQUIRED_FILES:
        path = ROOT / name

        if not path.is_file():
            record(
                "GitHub",
                name,
                "FAIL",
                "File missing",
            )
        elif path.stat().st_size == 0:
            record(
                "GitHub",
                name,
                "WARN",
                "File is empty",
            )
        else:
            record(
                "GitHub",
                name,
                "PASS",
                "File exists",
            )

    license_files = list(ROOT.glob("LICENSE*"))

    record(
        "GitHub",
        "LICENSE",
        "PASS" if license_files else "WARN",
        "License file found"
        if license_files
        else "Choose a license before public release",
    )

    gitignore = ROOT / ".gitignore"

    if gitignore.is_file():
        content = gitignore.read_text(
            encoding="utf-8",
            errors="replace",
        )

        for pattern in [
            "__pycache__",
            ".idea",
            ".env",
            "results",
            "validation_reports",
        ]:
            record(
                "Gitignore",
                pattern,
                "PASS" if pattern in content else "WARN",
                "Ignore pattern found"
                if pattern in content
                else "Recommended ignore pattern missing",
            )


# ==================================================
# 5. Discover learning scripts
# ==================================================

def discover_scripts():
    section("03. PYTHON FILE DISCOVERY")

    SCRIPT_PATHS.clear()

    learning_dirs = [
        ROOT / "01_Fundamentals",
        ROOT / "02_Simulation_Basics",
        ROOT / "03_Robot_Platforms",
    ]

    for directory in learning_dirs:
        if not directory.is_dir():
            continue

        for path in directory.rglob("*.py"):
            if not should_ignore(path):
                SCRIPT_PATHS.append(path)

    SCRIPT_PATHS.sort()

    count = len(SCRIPT_PATHS)

    record(
        "Python Count",
        "Learning scripts",
        "PASS" if count >= EXPECTED_SCRIPTS else "FAIL",
        f"Found {count}, expected at least "
        f"{EXPECTED_SCRIPTS}",
    )

    for path in SCRIPT_PATHS:
        print(f"  {relative_path(path)}")


# ==================================================
# 6. Python syntax
# ==================================================

def check_python_syntax():
    section("04. PYTHON SYNTAX")

    for path in SCRIPT_PATHS:
        try:
            source = read_python(path)

            compile(
                source,
                str(path),
                "exec",
            )

            record(
                "Syntax",
                relative_path(path),
                "PASS",
                "Compilation successful",
            )

        except Exception as error:
            record(
                "Syntax",
                relative_path(path),
                "FAIL",
                error,
            )


# ==================================================
# 7. Python dependencies
# ==================================================

def collect_imports():
    modules = set()

    for path in SCRIPT_PATHS:
        try:
            tree = ast.parse(read_python(path))

            for node in ast.walk(tree):

                if isinstance(node, ast.Import):
                    for alias in node.names:
                        modules.add(
                            alias.name.split(".")[0]
                        )

                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        modules.add(
                            node.module.split(".")[0]
                        )

        except Exception:
            continue

    return modules


def check_dependencies():
    section("05. PYTHON DEPENDENCIES")

    modules = collect_imports()

    standard_modules = getattr(
        sys,
        "stdlib_module_names",
        set(),
    )

    local_modules = {
        path.stem
        for path in SCRIPT_PATHS
    }

    third_party_modules = (
        modules
        - standard_modules
        - local_modules
        - set(sys.builtin_module_names)
    )

    for module in sorted(third_party_modules):
        try:
            available = (
                importlib.util.find_spec(module)
                is not None
            )

            record(
                "Dependency",
                module,
                "PASS" if available else "WARN",
                "Module discoverable"
                if available
                else "Module not found; may be optional",
            )

        except Exception as error:
            record(
                "Dependency",
                module,
                "WARN",
                error,
            )

    for module in ["numpy", "matplotlib", "mujoco"]:
        try:
            available = (
                importlib.util.find_spec(module)
                is not None
            )
        except Exception:
            available = False

        record(
            "Core Dependency",
            module,
            "PASS" if available else "FAIL",
            "Available"
            if available
            else "Required module missing",
        )


# ==================================================
# 8. Absolute path detection
# ==================================================

def check_absolute_paths():
    section("06. PORTABILITY CHECK")

    windows_pattern = re.compile(
        r"[A-Za-z]:[\\/]"
    )

    linux_pattern = re.compile(
        r"^/(home|Users|mnt|opt)/"
    )

    for path in SCRIPT_PATHS:

        try:
            source = read_python(path)
            tree = ast.parse(source)

            findings = set()

            for node in ast.walk(tree):

                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                ):
                    value = node.value

                    if (
                        windows_pattern.search(value)
                        or linux_pattern.search(value)
                    ):
                        findings.add(
                            (
                                node.lineno,
                                value[:200],
                            )
                        )

            if not findings:
                record(
                    "Portability",
                    relative_path(path),
                    "PASS",
                    "No obvious hardcoded absolute paths",
                )

            else:
                for line, value in sorted(findings):
                    record(
                        "Portability",
                        relative_path(path),
                        "WARN",
                        f"Line {line}: {value}",
                    )

        except Exception as error:
            record(
                "Portability",
                relative_path(path),
                "WARN",
                error,
            )


# ==================================================
# 9. XML model validation
# ==================================================

def check_xml_models():
    section("07. XML MODEL VALIDATION")

    for name in MODEL_FILES:

        path = ROOT / name

        if not path.is_file():
            record(
                "XML",
                name,
                "FAIL",
                "Model file missing",
            )
            continue

        try:
            tree = ET.parse(path)

            root = tree.getroot()

            if root.tag != "mujoco":
                record(
                    "XML",
                    name,
                    "WARN",
                    f"Unexpected root tag: {root.tag}",
                )
            else:
                record(
                    "XML",
                    name,
                    "PASS",
                    "Valid MuJoCo XML syntax",
                )

        except Exception as error:
            record(
                "XML",
                name,
                "FAIL",
                error,
            )


# ==================================================
# 10. MuJoCo model loading
# ==================================================

def check_mujoco_loading():
    section("08. MUJOCO MODEL LOADING")

    if not CHECK_MUJOCO_LOADING:
        record(
            "MuJoCo",
            "Model loading",
            "SKIP",
            "Disabled in configuration",
        )
        return

    try:
        import mujoco

        record(
            "MuJoCo",
            "Version",
            "PASS",
            mujoco.__version__,
        )

    except Exception as error:
        record(
            "MuJoCo",
            "Import",
            "FAIL",
            error,
        )
        return

    for name in MODEL_FILES:

        path = ROOT / name

        if not path.is_file():
            record(
                "Model Loading",
                name,
                "FAIL",
                "Model missing",
            )
            continue

        try:
            model = mujoco.MjModel.from_xml_path(
                str(path)
            )

            data = mujoco.MjData(model)

            # Initialize model state without running
            # a simulation loop.
            mujoco.mj_forward(model, data)

            message = (
                f"nq={model.nq}, "
                f"nv={model.nv}, "
                f"nu={model.nu}, "
                f"dt={model.opt.timestep:.6f}"
            )

            record(
                "Model Loading",
                name,
                "PASS",
                message,
            )

            if "unitree_go2" in name:
                expected = (19, 18, 12)

                actual = (
                    model.nq,
                    model.nv,
                    model.nu,
                )

                record(
                    "Go2 Dimensions",
                    name,
                    "PASS"
                    if actual == expected
                    else "WARN",
                    f"Expected={expected}, "
                    f"actual={actual}",
                )

        except Exception as error:
            record(
                "Model Loading",
                name,
                "FAIL",
                error,
            )


# ==================================================
# 11. Static model path inspection
# ==================================================

def check_model_path_references():
    section("09. SCRIPT MODEL PATH REFERENCES")

    go2_root = (
        ROOT
        / "03_Robot_Platforms"
        / "Unitree_Go2"
    )

    expected_scene = (
        ROOT
        / "third_party"
        / "mujoco_menagerie"
        / "unitree_go2"
        / "scene.xml"
    )

    for path in SCRIPT_PATHS:

        if go2_root not in path.parents:
            continue

        try:
            source = read_python(path)

            if "scene.xml" not in source:
                record(
                    "Model Reference",
                    relative_path(path),
                    "WARN",
                    "No direct scene.xml reference; "
                    "manual inspection may be required",
                )
                continue

            if not expected_scene.is_file():
                record(
                    "Model Reference",
                    relative_path(path),
                    "FAIL",
                    "Expected Go2 scene does not exist",
                )
                continue

            if (
                "third_party" in source
                and "mujoco_menagerie" in source
            ):
                record(
                    "Model Reference",
                    relative_path(path),
                    "PASS",
                    "Expected model directory referenced "
                    "(static check only)",
                )

            else:
                record(
                    "Model Reference",
                    relative_path(path),
                    "WARN",
                    "Possible legacy model path; "
                    "inspect before execution",
                )

        except Exception as error:
            record(
                "Model Reference",
                relative_path(path),
                "WARN",
                error,
            )


# ==================================================
# 12. Report generation
# ==================================================

def generate_reports():
    section("10. VALIDATION REPORT")

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output = REPORT_DIR / timestamp

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    counts = {
        status: sum(
            item["status"] == status
            for item in RESULTS
        )
        for status in [
            "PASS",
            "WARN",
            "FAIL",
            "SKIP",
        ]
    }

    summary = {
        "timestamp": timestamp,
        "project": str(ROOT),
        "python": sys.version,
        "interpreter": sys.executable,
        "scripts": len(SCRIPT_PATHS),
        "total_checks": len(RESULTS),
        **counts,
    }

    # CSV report
    csv_path = output / "validation_results.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "target",
                "status",
                "message",
            ],
        )

        writer.writeheader()
        writer.writerows(RESULTS)

    # JSON report
    json_path = output / "validation_summary.json"

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Markdown report
    md_path = output / "VALIDATION_REPORT.md"

    lines = [
        "# Project Validation Report",
        "",
        f"- Date: {timestamp}",
        f"- Python scripts: {len(SCRIPT_PATHS)}",
        f"- Total checks: {len(RESULTS)}",
        "",
        "## Summary",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]

    for status, count in counts.items():
        lines.append(
            f"| {status} | {count} |"
        )

    lines.extend([
        "",
        "## Warnings and Failures",
        "",
    ])

    issues = [
        item
        for item in RESULTS
        if item["status"] in {"WARN", "FAIL"}
    ]

    if not issues:
        lines.append("No warnings or failures.")

    for item in issues:
        lines.append(
            f"- **{item['status']}** "
            f"{item['category']} — "
            f"`{item['target']}`: "
            f"{item['message']}"
        )

    lines.extend([
        "",
        "## Validation Scope",
        "",
        "Static source checks and model initialization.",
        "Control scripts were not executed.",
        "Controller performance and runtime path "
        "expressions require separate testing.",
    ])

    md_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    print(f"Project       : {ROOT}")
    print(f"Python scripts: {len(SCRIPT_PATHS)}")
    print(f"Total checks  : {len(RESULTS)}")
    print(f"PASS          : {counts['PASS']}")
    print(f"WARN          : {counts['WARN']}")
    print(f"FAIL          : {counts['FAIL']}")
    print(f"SKIP          : {counts['SKIP']}")

    if counts["FAIL"] > 0:
        print("\nRESULT: VALIDATION FAILED")

    elif counts["WARN"] > 0:
        print("\nRESULT: PASSED WITH WARNINGS")

    else:
        print("\nRESULT: ALL CHECKS PASSED")

    print(f"\nReports saved to:\n{output}")

    return counts["FAIL"]


# ==================================================
# 13. Main
# ==================================================

def main():

    print("=" * 80)
    print("QUADRUPED LOCOMOTION LAB")
    print("PROJECT VALIDATION TOOL")
    print("=" * 80)

    print(f"Project: {ROOT}")
    print(f"Python : {sys.version.split()[0]}")
    print(f"Env    : {sys.executable}")

    check_project_structure()

    check_github_files()

    discover_scripts()

    check_python_syntax()

    check_dependencies()

    check_absolute_paths()

    check_xml_models()

    check_mujoco_loading()

    check_model_path_references()

    failures = generate_reports()

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
