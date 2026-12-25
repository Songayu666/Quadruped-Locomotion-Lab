"""Organize local repository; preview by default. No Git staging or push."""
from pathlib import Path
from datetime import datetime
import re
import shutil
import subprocess
import sys

APPLY = True
ROOT = next((p for p in Path(__file__).resolve().parents if (p/'01_Fundamentals').is_dir() and (p/'README.md').is_file()), None)
MOVES = {
    'enhance_github.py': 'tools/documentation/archive/enhance_github.py',
    'enhance_github_v2.py': 'tools/documentation/archive/enhance_github_v2.py',
    'enhance_github_v3.py': 'tools/documentation/enhance_github_v3.py',
    'prepare_github.py': 'tools/maintenance/prepare_github.py',
    'publish_github.py': 'tools/maintenance/archive/publish_github.py',
    'validate_project.py': 'tools/maintenance/validate_project.py',
    'organize_repository.py': 'tools/maintenance/organize_repository.py',
}
ROOT_EXPR = 'next(p for p in Path(__file__).resolve().parents if (p / "01_Fundamentals").is_dir() and (p / "README.md").is_file())'
CI = '''name: Engineering validation
on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:
permissions:
  contents: read
jobs:
  validate:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    env:
      MUJOCO_GL: egl
      MPLBACKEND: Agg
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: sudo apt-get update && sudo apt-get install -y libgl1 libegl1 libglfw3
      - run: python -m pip install -r requirements.txt
      - run: python tools/maintenance/validate_project.py
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: validation-report
          path: validation_reports/
          if-no-files-found: ignore
'''
NEW = {
'.github/workflows/validation.yml': CI,
'CONTRIBUTING.md': '''# Contributing\n\nUse a separate branch and describe the change, reproduction steps and test results in your pull request. Run `python tools/maintenance/validate_project.py` before submitting. Do not commit credentials, private research, generated experiment logs or unlicensed assets. Preserve third-party notices. Static validation does not establish controller performance or hardware safety.\n''',
'SECURITY.md': '''# Security and safety\n\nDo not publish credentials or exploitable private details in public issues. Use GitHub private vulnerability reporting if enabled; otherwise request a private contact channel without disclosing sensitive details. This project is experimental simulation software, not a certified hardware controller. Review actuator limits and safety procedures before any hardware use.\n''',
'CITATION.cff': '''cff-version: 1.2.0\nmessage: "If you use this software, please cite the repository."\ntitle: "Quadruped Locomotion Lab"\ntype: software\nauthors:\n  - name: Songayu666\nrepository-code: "https://github.com/Songayu666/Quadruped-Locomotion-Lab"\nlicense: MIT\n''',
'docs/README.md': '# Documentation\n\nAlgorithm notes and reproducible experiment descriptions will be added here. See the [roadmap](../ROADMAP.md).\n',
'assets/demos/README.md': '# Simulation demos\n\nReserved for genuine simulation recordings. No demonstration results are claimed yet.\n',
 'tools/README.md': '# Maintenance tools\n\nRun `python tools/maintenance/validate_project.py` from the repository root. Use `tools/documentation/enhance_github_v3.py` for documentation synchronization. Archived scripts are historical and should not be used for routine updates.\n',
}

def read(p):
    return p.read_text(encoding='utf-8-sig')

def main():
    if ROOT is None: raise SystemExit('Place this script in the project root.')
    print('Project:', ROOT, '| APPLY:', APPLY)
    if not (ROOT/'LICENSE').is_file(): raise SystemExit('Missing LICENSE; review manually.')
    moves, writes = {}, {}
    for old, new in MOVES.items():
        src, dst = ROOT/old, ROOT/new
        if not src.exists():
            if dst.is_file(): print('ALREADY MOVED', new); continue
            raise SystemExit('Missing source: '+old)
        if dst.exists(): raise SystemExit('Destination already exists: '+new)
        s = read(src)
        if old != 'organize_repository.py':
            s, n = re.subn(r'Path\(__file__\)\.resolve\(\)\.parent\b', ROOT_EXPR, s)
            if not n and '__file__' in s:
                raise SystemExit('Unrecognized root expression; inspect '+old)
            if old == 'enhance_github_v3.py':
                s = s.replace('python validate_project.py', 'python tools/maintenance/validate_project.py')
            if '/archive/' in new:
                # Prevent accidental execution of obsolete publication or docs tools.
                s = s.replace("if __name__ == '__main__':", "if __name__ == '__main__':\n    raise SystemExit('Archived tool: do not run for routine updates.')", 1) if "if __name__ == '__main__':" in s else s.replace('if __name__ == "__main__":', 'if __name__ == "__main__":\n    raise SystemExit("Archived tool: do not run for routine updates.")', 1)
        compile(s, new, 'exec')
        moves[src] = dst
        writes[dst] = s
        print('MOVE', old, '->', new)
    for name, content in NEW.items():
        p = ROOT/name
        if not p.exists(): writes[p] = content; print('CREATE', name)
        else: print('KEEP', name)
    for name in ('README.md','README_CN.md','ROADMAP.md'):
        p = ROOT/name
        s = read(p)
        updated = s.replace('python validate_project.py', 'python tools/maintenance/validate_project.py')
        if updated != s: writes[p] = updated; print('UPDATE', name)
    req = ROOT/'requirements.txt'
    if not req.exists() or not read(req).strip():
        writes[req] = 'numpy\nscipy\nmatplotlib\nmujoco\n'; print('UPDATE requirements.txt (observed core dependencies)')
    ignore = ROOT/'.gitignore'
    if 'validation_reports/' not in read(ignore).splitlines():
        writes[ignore] = read(ignore).rstrip()+'\nvalidation_reports/\n'; print('UPDATE .gitignore')
    print('Planned moves:', len(moves), '| planned writes:', len(writes))
    if not APPLY: print('PREVIEW ONLY. Set APPLY = True to apply.'); return
    backup = ROOT/'validation_reports'/('repository_backup_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    for p in set(moves) | set(writes):
        if p.is_file():
            target = backup/p.relative_to(ROOT); target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,target)
    # Write destinations first; only remove sources after all writes succeed.
    for p,s in writes.items():
        p.parent.mkdir(parents=True,exist_ok=True); p.write_text(s,encoding='utf-8')
    for src in moves: src.unlink()
    print('Backup:', backup)
    print('Done. Review changes and run moved validator. No commit or push.')
    if shutil.which('git'): subprocess.run(['git','status','--short'],cwd=ROOT)

if __name__ == '__main__':
    main()
