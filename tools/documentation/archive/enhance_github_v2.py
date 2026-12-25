from pathlib import Path
from datetime import datetime
import html, shutil, subprocess

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "01_Fundamentals").is_dir() and (p / "README.md").is_file())
APPLY = True
CONFIRM_MIT_RIGHTS = True  # Set True only if you own or can license the project code.
COPYRIGHT = '2026 Songayu666'  # True writes local files; never pushes automatically
NAVY='#0b1729'; CYAN='#55d6ed'; WHITE='#edf6ff'; MUTED='#a5bdd1'
def txt(x,y,s,size=20,color=WHITE,weight='normal',anchor='start'):
    return f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{html.escape(s)}</text>'
def svg(w,h,body):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><defs><linearGradient id="bg" x2="1" y2="1"><stop stop-color="#101d2d"/><stop offset="1" stop-color="#203e50"/></linearGradient><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#577d8c"/></marker></defs><rect width="100%" height="100%" rx="12" fill="#f5f7f8"/>{body}</svg>'
def robot():
    b='<g stroke-linecap="round" stroke-linejoin="round">'
    for x,y,k in [(925,143,1),(1080,118,1),(850,187,0),(1005,163,0)]:
        a=x-25; c=y+68; d=x+12; e=y+130
        b+=f'<path d="M{x} {y}L{a} {c}L{d} {e}" fill="none" stroke="#142331" stroke-width="24"/><path d="M{x} {y}L{a} {c}" stroke="#a8bac3" stroke-width="17"/><path d="M{a} {c}L{d} {e}" stroke="#617c8b" stroke-width="10"/><circle cx="{a}" cy="{c}" r="10" fill="#203747" stroke="#65d7c5" stroke-width="2"/><ellipse cx="{d}" cy="{e+3}" rx="13" ry="5" fill="#65d7c5"/>'
    return b+'<path d="M821 126L1002 79L1110 121L930 171Z" fill="#c3d0d5" stroke="#edf6ff" stroke-width="2"/><path d="M821 126V161L930 207V171Z" fill="#728b99"/><path d="M930 171L1110 121V157L930 207Z" fill="#405b6b"/><path d="M847 129L1000 90L1080 121L928 160Z" fill="#253e4d"/><path d="M1100 130l24 -6v20l-24 7Z" fill="#172c3b"/><circle cx="1115" cy="134" r="4" fill="#65d7c5"/></g>'
def banner():
    b='<rect width="1200" height="360" rx="12" fill="url(#bg)"/><path d="M720 320L1110 210M760 350L1150 240M830 350L1190 250" stroke="#416174" stroke-width="1"/><ellipse cx="990" cy="302" rx="190" ry="29" fill="#0c1924" opacity=".5"/>'
    b+=txt(54,55,'FIELD NOTES   /   ROBOTICS ENGINEERING',16,'#79d9c8','bold')+txt(50,126,'Quadruped',66,WHITE,'bold')+txt(50,194,'Locomotion Lab',66,WHITE,'bold')+txt(54,241,'Dynamics, control and learning — from first principles.',22,'#c0d2dc')+txt(54,310,'01  /  UNITREE GO2     ·     MUJOCO     ·     PYTHON',17,'#79d9c8','bold')+robot()
    return svg(1200,360,b)
def diagram(title,subtitle,nodes,cols=3):
    # Editorial layout: numbered stages, clear hierarchy and status rail.
    rows=(len(nodes)+cols-1)//cols; h=145+rows*140
    b=txt(40,49,title,34,'#142d40','bold')+txt(40,80,subtitle,17,'#526a79')+'<path d="M40 101H1160" stroke="#c4d1d7"/>'
    bw=(1120-(cols-1)*32)/cols
    for i,(name,desc,status) in enumerate(nodes):
        r,c=divmod(i,cols); x=40+c*(bw+32); y=120+r*140
        color={'IMPLEMENTED':'#137b69','CURRENT':'#a65a13','PLANNED':'#637687'}[status]
        b+=f'<rect x="{x}" y="{y}" width="{bw}" height="112" rx="8" fill="white" stroke="#d6e0e5"/><rect x="{x}" y="{y}" width="5" height="112" rx="2" fill="{color}"/>'
        b+=txt(x+18,y+27,f'{i+1:02d}',19,color,'bold')+txt(x+bw-13,y+25,status,11,color,'bold','end')+txt(x+18,y+59,name,21,'#142d40','bold')+txt(x+18,y+86,desc,15,'#526a79')
        if c<cols-1 and i+1<len(nodes): b+=f'<path d="M{x+bw+4} {y+56}h23" stroke="#577d8c" stroke-width="1.5" marker-end="url(#arrow)"/>'
    return svg(1200,h,b)
I='IMPLEMENTED'; C='CURRENT'; P='PLANNED'
road=[('Fundamentals','PD / tracking / disturbance',I),('Simulation','MuJoCo model and dynamics',I),('Standing control','Pose / robustness / filtering',I),('Gait control','Walk / diagonal trot',I),('Centroidal dynamics','SRBM validation',C),('QP-WBC','Contact forces / constraints',P),('MPC','Predictive locomotion',P),('RL / AMP','Policy training',P),('Perception','Terrain-aware locomotion',P),('Sim2Real','Hardware validation',P),('Cross-platform','Robot-specific adapters',P)]
arch=[('State feedback','Joint and body observations',I),('Gait scheduler','Contact phases / swing targets',I),('SRBM','Model validation only',C),('Desired wrench','Body force and moment',P),('Force allocation','Friction and contact constraints',P),('QP-WBC','Whole-body torque optimization',P)]
control=[('Reference','Body pose and foot targets',I),('Trajectory','Swing and stance scheduling',I),('Inverse kinematics','Joint position references',I),('Joint PD','Tracking and compensation',I),('MuJoCo','Robot dynamics and contacts',I),('Feedback','State for next control step',I)]
platform=[('Unitree Go2','Current simulation platform',C),('Unitree Go1 / A1','Future model adaptation',P),('D1 EDU','Future SDK and deployment',P),('ANYmal','Future simulation adaptation',P),('Spot','Subject to interface access',P),('Other quadrupeds','Model and SDK dependent',P)]
assets={'assets/branding/banner.svg':banner(),'assets/branding/logo.svg':svg(240,240,txt(120,105,'QL',72,CYAN,'bold','middle')+txt(120,145,'LOCOMOTION',19,WHITE,'bold','middle')+txt(120,172,'LAB',20,MUTED,'bold','middle')),'assets/diagrams/roadmap.svg':diagram('Research roadmap','Implemented = scripts available, not full experimental validation',road),'assets/diagrams/system_architecture.svg':diagram('Target control architecture','Conceptual development sequence; planned modules are not yet implemented',arch),'assets/diagrams/control_pipeline.svg':diagram('Current control pipeline','Conceptual IK + PD loop; feedback returns to the next control step',control),'assets/diagrams/platform_overview.svg':diagram('Platform development plan','Future support depends on models, SDKs and control access',platform)}
assets['assets/branding/logo.svg']=svg(240,240,'<rect width="240" height="240" rx="28" fill="#142d40"/><path d="M42 74H198L180 118H60Z M70 118L48 163L72 192 M170 118L192 163L168 192" fill="none" stroke="#79d9c8" stroke-width="12" stroke-linejoin="round"/>'+txt(120,105,'QLL',30,WHITE,'bold','middle'))
START='<!-- QLL-VISUALS-START -->'; END='<!-- QLL-VISUALS-END -->'
def readme(old,cn):
    if START in old:
        if END not in old: raise ValueError('Unclosed visual section')
        old=old.split(START,1)[0]+old.split(END,1)[1]
    heading='项目概览' if cn else 'Project overview'
    block=f'''{START}
<p align="center"><img src="assets/branding/banner.svg" alt="Quadruped Locomotion Lab" width="100%"></p>
<p align="center"><a href="README.md">English</a> · <a href="README_CN.md">简体中文</a> · <a href="ROADMAP.md">Roadmap</a> · <a href="CHANGELOG.md">Changelog</a></p>
<p align="center"><img alt="Python" src="https://img.shields.io/badge/Python-3.x-3776AB"> <img alt="MuJoCo" src="https://img.shields.io/badge/Simulation-MuJoCo-167C9B"> <img alt="Platform" src="https://img.shields.io/badge/Platform-Go2-146B8C"> <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-137b69"></a></p>

## {heading}

'''
    block+=('当前平台：Unitree Go2；当前阶段：SRBM 质心动力学验证。以下路线图区分已有程序和未来规划，不代表全部实验已经验证。' if cn else 'Current platform: Unitree Go2. Current stage: SRBM validation. Implemented labels indicate available scripts, not validated performance.')+'\n\n'
    for file,en,zh in [('roadmap','Research roadmap','技术路线'),('system_architecture','Target architecture','目标控制架构'),('control_pipeline','Current control pipeline','当前控制流程'),('platform_overview','Platform plan','平台规划')]:
        block+=f'### {zh if cn else en}\n\n![{en}](assets/diagrams/{file}.svg)\n\n'
    return block+END+'\n\n'+old.lstrip()
MIT = "MIT License\n\nCopyright (c) " + COPYRIGHT + "\n\n" + 'Permission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files (the "Software"), to deal\nin the Software without restriction, including without limitation the rights\nto use, copy, modify, merge, publish, distribute, sublicense, and/or sell\ncopies of the Software, and to permit persons to whom the Software is\nfurnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all\ncopies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\nSOFTWARE.' + "\n"

def main():
    for name in ['README.md','README_CN.md','ROADMAP.md']:
        if not (ROOT/name).is_file(): raise SystemExit(f'Missing {name}; place script in project root.')
    files=dict(assets)
    license_path=ROOT/'LICENSE'
    if license_path.exists() and license_path.read_text(encoding='utf-8-sig').strip()!=MIT.strip():
        raise SystemExit('Existing different LICENSE: review manually; no changes made.')
    files['LICENSE']=MIT
    files['THIRD_PARTY_NOTICES.md']='Third-party assets retain their original licenses. See [MuJoCo Menagerie](third_party/mujoco_menagerie/LICENSE) and [Unitree Go2](third_party/mujoco_menagerie/unitree_go2/LICENSE). The root MIT license applies only to project-owned material.\n'

    for name in ['README.md','README_CN.md']:
        files[name]=readme((ROOT/name).read_text(encoding='utf-8-sig'),name=='README_CN.md')
    for name in files: print(('UPDATE' if (ROOT/name).exists() else 'CREATE'),name)
    if not APPLY:
        print('PREVIEW ONLY. Set APPLY = True to write files. No GitHub upload.'); return
    if not CONFIRM_MIT_RIGHTS: raise SystemExit('Confirm licensing rights by setting CONFIRM_MIT_RIGHTS = True before applying.')
    backup=ROOT/'validation_reports'/('readme_backup_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    for name,content in files.items():
        p=ROOT/name
        if p.exists():
            dest=backup/name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
        p.parent.mkdir(parents=True,exist_ok=True); p.write_text(content,encoding='utf-8')
    (ROOT/'assets/demos').mkdir(parents=True,exist_ok=True)
    print('Local update complete. Backup:',backup)
    print('Review README in PyCharm. No commits or pushes performed.')
    if shutil.which('git'): subprocess.run(['git','status','--short'],cwd=ROOT)
if __name__=='__main__': main()
