from pathlib import Path
import subprocess
import shutil
import sys
import json
import webbrowser

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "01_Fundamentals").is_dir() and (p / "README.md").is_file())
APPLY = True
OWNER = 'Songayu666'
NAME = 'Quadruped-Locomotion-Lab'
REPO = f'{OWNER}/{NAME}'
URL = f'https://github.com/{REPO}'
DESCRIPTION = ('A systematic learning and research framework for quadruped robot '
               'locomotion, from classical control to reinforcement learning and cross-platform deployment.')
TOPICS = 'robotics quadruped-robot locomotion unitree-go2 mujoco python motion-control robot-dynamics whole-body-control mpc reinforcement-learning sim2real'.split()
VERSION = 'v0.1.0'
RULES = ['migration_manifest.csv', 'validation_reports/', 'results/', 'results_*/', '__pycache__/', '.idea/', '.vscode/', '.env', '.env.*', '!.env.example', '*.pt', '*.pth', '*.ckpt', '*.onnx', '*.pem', '*.key', '*.pfx', '*.p12', 'credentials.json', 'secrets.json', 'id_rsa', 'id_ed25519', '.venv/', 'venv/', 'runs/', 'wandb/', 'checkpoints/']

def run(*args, capture=False, check=True):
    p = subprocess.run(args, cwd=ROOT, capture_output=capture, text=True, encoding='utf-8', errors='replace')
    if check and p.returncode:
        raise RuntimeError(f'Command failed: {args[0]} {args[1]}\n{p.stderr or ""}')
    return p.stdout.strip() if capture and check else p

def main():
    for tool in ('git', 'gh'):
        if not shutil.which(tool):
            raise RuntimeError(f'{tool} not found. Restart PyCharm after installation.')
    run('gh', 'auth', 'status')
    owner = run('gh', 'api', 'user', '--jq', '.login', capture=True)
    if owner.lower() != OWNER.lower():
        raise RuntimeError(f'Unexpected account: {owner}')
    for name in ('README.md', 'README_CN.md', 'ROADMAP.md', 'CHANGELOG.md', 'requirements.txt', '.gitignore', '03_Robot_Platforms/Unitree_Go2', 'third_party/mujoco_menagerie/unitree_go2/scene.xml'):
        if not (ROOT / name).exists():
            raise RuntimeError(f'Missing: {name}')
        print('[PASS]', name)
    print(f'Project: {ROOT}\nRepository: {URL}\nVisibility: PUBLIC\nBranch: main\nTag: {VERSION}')
    if not (ROOT / 'LICENSE').exists():
        print('[WARN] No project license. Public does not mean open-source licensed.')
    if not APPLY:
        print('PREVIEW ONLY. No files changed or uploaded. Set APPLY = True to proceed.')
        return
    if not (ROOT / '.git').exists():
        run('git', 'init', '-b', 'main')
    if Path(run('git', 'rev-parse', '--show-toplevel', capture=True)).resolve() != ROOT:
        raise RuntimeError('Unexpected Git root')
    if run('git', 'branch', '--show-current', capture=True) != 'main':
        raise RuntimeError('Expected main branch; review existing repository manually.')
    if run('git', 'rev-parse', '--verify', 'HEAD', capture=True, check=False).returncode == 0:
        print('[WARN] Existing commit history will also be public. Review all history before proceeding.')
        if input('Type REVIEWED after reviewing history: ').strip() != 'REVIEWED':
            return
    for key in ('user.name', 'user.email'):
        p = run('git', 'config', '--get', key, capture=True, check=False)
        if p.returncode or not p.stdout.strip():
            value = input(f'Enter {key} (use GitHub noreply email for email): ').strip()
            if not value or (key == 'user.email' and '@' not in value):
                raise RuntimeError('Invalid Git identity')
            run('git', 'config', '--local', key, value)
    email = run('git', 'config', '--get', 'user.email', capture=True)
    if not email.endswith('@users.noreply.github.com'):
        print('[WARN] Commit email may be publicly visible.')
    ignore = ROOT / '.gitignore'
    existing = ignore.read_text(encoding='utf-8-sig').splitlines()
    missing = [r for r in RULES if r not in existing]
    if missing:
        with ignore.open('a', encoding='utf-8') as f:
            f.write('\n# Public publishing exclusions\n' + '\n'.join(missing) + '\n')
    # Nested repositories can silently become gitlinks instead of model files.
    for p in ROOT.rglob('.git'):
        if p != ROOT / '.git':
            raise RuntimeError(f'Nested Git repository: {p.relative_to(ROOT)}. Review vendor setup manually.')
    files = run('git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z', capture=True).split('\0')
    blocked = []
    for name in sorted(set(filter(None, files))):
        p = ROOT / name
        if p.is_symlink() or not p.is_file():
            blocked.append(name)
            continue
        n = p.name.lower()
        if (n in {'migration_manifest.csv','credentials.json','secrets.json','id_rsa','id_ed25519','.env'} or
            (n.startswith('.env.') and n != '.env.example') or p.suffix.lower() in {'.pem','.key','.pfx','.p12','.pt','.pth','.ckpt','.onnx'} or
            p.stat().st_size >= 100 * 1024**2 or any(x == 'validation_reports' or x == 'results' or x.startswith('results_') for x in p.relative_to(ROOT).parts[:-1])):
            blocked.append(name)
        print(f'{p.stat().st_size / 1024:10.1f} KB | {name}')
    if blocked:
        raise RuntimeError('Blocked files (review tracked files and ignore rules):\n' + '\n'.join(blocked))
    remotes = run('git', 'remote', capture=True).splitlines()
    if 'origin' in remotes:
        origin = run('git', 'remote', 'get-url', 'origin', capture=True)
        if origin not in (URL, URL+'.git', f'git@github.com:{REPO}.git'):
            raise RuntimeError('Unexpected origin; no push performed.')
        push_url = run('git', 'remote', 'get-url', '--push', 'origin', capture=True)
        if push_url not in (URL, URL+'.git', f'git@github.com:{REPO}.git'):
            raise RuntimeError('Unexpected push URL')
    print('Review all files, secrets, unpublished research, commit history and third-party redistribution rights. Filename screening is not a comprehensive security audit.')
    if input('Type PUBLISH to upload publicly: ').strip() != 'PUBLISH':
        print('Cancelled. No upload performed.')
        return
    run('git', 'add', '--all')
    run('git', 'diff', '--cached', '--stat')
    if run('git', 'diff', '--cached', '--quiet', check=False).returncode == 1:
        run('git', 'commit', '-m', 'Initial quadruped locomotion learning framework')
    p = run('gh', 'repo', 'view', REPO, '--json', 'visibility', capture=True, check=False)
    if p.returncode == 0:
        if json.loads(p.stdout)['visibility'] != 'PUBLIC':
            raise RuntimeError('Existing repository is not public. Review visibility manually.')
    else:
        run('gh', 'repo', 'create', REPO, '--public', '--description', DESCRIPTION)
    if 'origin' not in remotes:
        run('git', 'remote', 'add', 'origin', URL+'.git')
    run('git', 'push', '-u', 'origin', 'main')
    args = ['gh', 'repo', 'edit', REPO, '--description', DESCRIPTION, '--default-branch', 'main']
    for topic in TOPICS:
        args += ['--add-topic', topic]
    run(*args)
    if not run('git', 'tag', '--list', VERSION, capture=True):
        run('git', 'tag', '-a', VERSION, '-m', 'Initial project version')
    else:
        if run('git', 'rev-list', '-n', '1', VERSION, capture=True) != run('git', 'rev-parse', 'HEAD', capture=True):
            raise RuntimeError('Existing version tag points to another commit; review manually.')
    run('git', 'push', 'origin', VERSION)
    run('gh', 'repo', 'view', REPO, '--json', 'url,visibility,description,defaultBranchRef,repositoryTopics')
    print('PUBLIC REPOSITORY READY:', URL)
    webbrowser.open(URL)

if __name__ == '__main__':
    raise SystemExit('Archived tool: do not run for routine updates.')
    try:
        main()
    except Exception as e:
        print('[ERROR]', e)
        sys.exit(1)
