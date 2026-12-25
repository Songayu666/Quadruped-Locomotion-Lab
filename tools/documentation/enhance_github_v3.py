from pathlib import Path
from datetime import datetime
import ast, re, shutil, sys, difflib

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "01_Fundamentals").is_dir() and (p / "README.md").is_file())
APPLY = True
BASE = '03_Robot_Platforms/Unitree_Go2'
IMAGES = ['branding/banner.svg','branding/logo.svg','diagrams/roadmap.svg','diagrams/system_architecture.svg','diagrams/control_pipeline.svg','diagrams/platform_overview.svg']

def read(p):
    return p.read_text(encoding='utf-8-sig')

def report():
    for p in sorted((ROOT/'validation_reports').glob('*/VALIDATION_REPORT.md'), reverse=True):
        s=read(p)
        vals={k:int(v) for k,v in re.findall(r'\|\s*(PASS|WARN|FAIL|SKIP)\s*\|\s*(\d+)\s*\|',s)}
        n=re.search(r'Python scripts:\s*(\d+)',s)
        total=re.search(r'Total checks:\s*(\d+)',s)
        if len(vals)==4 and n and total and sum(vals.values())==int(total[1]):
            return p.parent.name, int(n[1]), int(total[1]), vals
    # Verified user-provided console report, not a fresh test.
    return '20261225_172756',35,130,dict(PASS=130,WARN=0,FAIL=0,SKIP=0)

def main():
    for name in ['LICENSE','README.md','README_CN.md','ROADMAP.md','CHANGELOG.md','THIRD_PARTY_NOTICES.md','third_party/mujoco_menagerie/LICENSE','third_party/mujoco_menagerie/unitree_go2/LICENSE']+['assets/'+x for x in IMAGES]:
        if not (ROOT/name).is_file(): raise SystemExit('Missing: '+name)
    if 'Permission is hereby granted' not in read(ROOT/'LICENSE'): raise SystemExit('Review existing license manually.')
    scripts=sorted(p for d in ['01_Fundamentals','02_Simulation_Basics','03_Robot_Platforms'] for p in (ROOT/d).rglob('*.py'))
    date,n,total,v=report()
    if not scripts: raise SystemExit('No learning scripts found')
    status=f'{total} checks: {v["PASS"]} PASS, {v["WARN"]} WARN, {v["FAIL"]} FAIL, {v["SKIP"]} SKIP'
    cnstatus=f'{total} 项检查：{v["PASS"]} 项通过、{v["WARN"]} 项警告、{v["FAIL"]} 项失败、{v["SKIP"]} 项跳过'
    packages=set()
    for p in scripts:
        for node in ast.walk(ast.parse(read(p))):
            if isinstance(node,ast.Import): packages.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node,ast.ImportFrom) and node.level==0 and node.module: packages.add(node.module.split('.')[0])
    known={'numpy':'numpy','scipy':'scipy','matplotlib':'matplotlib','mujoco':'mujoco','pandas':'pandas','PIL':'Pillow','cv2':'opencv-python','yaml':'PyYAML','imageio':'imageio','torch':'torch'}
    local={p.stem for p in scripts}|{p.parent.name for p in scripts}
    unknown=packages-set(known)-set(sys.stdlib_module_names)-local
    if unknown: raise SystemExit('Review unknown imports: '+', '.join(sorted(unknown)))
    req=ROOT/'requirements.txt'
    existing=read(req).strip() if req.exists() else ''
    deps=sorted(known[x] for x in packages if x in known)
    requirements=existing+'\n' if existing else '\n'.join(deps)+'\n'
    if existing: print('Existing requirements preserved; review against imports:',', '.join(deps))
    files={}
    for cn,name in [(False,'README.md'),(True,'README_CN.md')]:
        lines=['![Quadruped Locomotion Lab](assets/branding/banner.svg)','', '# '+('四足机器人运动控制实验室' if cn else 'Quadruped Locomotion Lab'),'','[English](README.md) | [简体中文](README_CN.md) | [Roadmap](ROADMAP.md) | [Changelog](CHANGELOG.md) | [MIT License](LICENSE)','','![License](https://img.shields.io/badge/License-MIT-blue) ![Python](https://img.shields.io/badge/Python-3.11-blue) ![MuJoCo](https://img.shields.io/badge/MuJoCo-4.2.0-teal)','','## '+('项目概览' if cn else 'Overview'),'',('从经典控制到优化控制、强化学习及跨平台部署。当前平台为 Unitree Go2，当前学习阶段为 SRBM 质心动力学。' if cn else 'A learning and research framework from classical control to optimization, reinforcement learning and cross-platform deployment. Current platform: Unitree Go2; current learning stage: SRBM centroidal dynamics.'),'',f'**{len(scripts)}** '+('个学习脚本（文件统计）' if cn else 'learning scripts (file count)'),'','## '+('技术路线' if cn else 'Roadmap'),'','![Roadmap](assets/diagrams/roadmap.svg)','','![Architecture](assets/diagrams/system_architecture.svg)','','![Control pipeline](assets/diagrams/control_pipeline.svg)','','![Platform plan](assets/diagrams/platform_overview.svg)','','## '+('工程目录' if cn else 'Learning modules'),'']
        for d in ['01_Fundamentals','02_Simulation_Basics']+[BASE+'/'+x for x in ['01_Model_Analysis','02_Fixed_Base_Control','03_Standing_Control','04_Gait_Control','05_Centroidal_Dynamics']]:
            if (ROOT/d).is_dir(): lines.append(f'- [{Path(d).name}]({d}/) — {len(list((ROOT/d).rglob("*.py")))} scripts')
        lines+=['','## '+('快速开始' if cn else 'Quick start'),'','```bash','python -m pip install -r requirements.txt','python tools/maintenance/validate_project.py','python 01_Fundamentals/v01_single_joint_pd.py','```','','## '+('工程验证' if cn else 'Engineering validation'),'',f'**{date}** — '+(cnstatus if cn else status), '', (f'该报告覆盖 {n} 个学习脚本。已知复检环境为 Python 3.11.18、MuJoCo 4.2.0；Go2 模型维度 nq=19, nv=18, nu=12。检查不代表控制性能或实机部署验收。' if cn else f'The report covers {n} learning scripts. Known retest environment: Python 3.11.18, MuJoCo 4.2.0; Go2 dimensions nq=19, nv=18, nu=12. These checks do not certify controller performance or hardware deployment.'),'','## '+('下一阶段' if cn else 'Next steps'),'',('期望机身合力与力矩、接触力分配、摩擦约束、动态 Trot；随后进入 QP-WBC、MPC、强化学习和跨平台适配。其他平台及实机部署尚未验证。' if cn else 'Desired body wrench, contact force distribution, friction constraints and dynamic trot; then QP-WBC, MPC, reinforcement learning and platform adapters. Other platforms and hardware deployment remain unverified.'),'','## '+('许可证' if cn else 'License'),'',('[MIT License](LICENSE) 适用于有权授权的项目原创内容。第三方模型保留原始许可，详见[第三方声明](THIRD_PARTY_NOTICES.md)。' if cn else 'Project-owned material authorized for release is under the [MIT License](LICENSE). Third-party models retain their original licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).')]
        files[name]='\n'.join(lines)+'\n'
    roadmap=read(ROOT/'ROADMAP.md')
    marker='<!-- V3 STATUS -->'
    block=f'{marker}\n\n## 最新工程状态 / Latest validation\n\n- {date}: {status}; {n} scripts covered.\n- Public repository; MIT license for authorized project-owned material.\n- Current learning stage: SRBM; runtime performance remains separately evaluated.\n\n<!-- END V3 STATUS -->\n'
    roadmap=re.sub(r'<!-- V3 STATUS -->.*?<!-- END V3 STATUS -->\n?', '',roadmap,flags=re.S)
    files['ROADMAP.md']=roadmap.rstrip()+'\n\n'+block
    old=read(ROOT/'CHANGELOG.md')
    # Preserve historical text in backup; replace obsolete proposed-release claims.
    files['CHANGELOG.md']=f'''# Changelog

## [Unreleased]
- Synchronize bilingual documentation and dependency list.
- Validation {date}: {status}; {n} scripts covered.

## 2026-12-25 — Documentation updates
- `8122921`: README branding and six technical diagrams.
- `fb60c35`: revised diagrams, MIT license and third-party notices.

## [v0.1.0] — 2026-12-25
- Initial public repository with 35 learning scripts and Unitree Go2 models.
- Initial validation: 128 PASS, 2 WARN, 0 FAIL out of 130 checks.
- Runtime controller benchmarks and hardware deployment remain pending.
'''
    files['THIRD_PARTY_NOTICES.md']='''# Third-party notices

The root MIT license covers authorized project-owned material only. Bundled MuJoCo Menagerie assets retain their original license and attribution.

- Upstream: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- [Menagerie license](third_party/mujoco_menagerie/LICENSE)
- [Unitree Go2 model license](third_party/mujoco_menagerie/unitree_go2/LICENSE)
- [Unitree Go2 model documentation](third_party/mujoco_menagerie/unitree_go2/README.md)

Python dependencies are separately licensed by their respective authors. This notice does not replace upstream license texts.
'''
    files['requirements.txt']=requirements
    for name,s in files.items():
        if name.endswith('.md'):
            for target in re.findall(r'\]\(([^)]+)\)',s):
                if '://' in target or target.startswith('#'): continue
                path=target.split('#')[0]
                if path and not (ROOT/path).exists(): print('REVIEW LINK:',name,target)
        print('UPDATE',name)
    if not APPLY: print('PREVIEW ONLY. Set APPLY = True to apply.'); return
    backup=ROOT/'validation_reports'/('docs_v3_backup_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    backup.mkdir(parents=True)
    for name in files:
        p=ROOT/name
        if p.exists(): shutil.copy2(p,backup/name)
    for name,s in files.items(): (ROOT/name).write_text(s,encoding='utf-8')
    print('DONE. Backup:',backup,'\nNo Git commit or push performed.')

if __name__=='__main__': main()
