from pathlib import Path
from datetime import datetime
import html, shutil, subprocess

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "01_Fundamentals").is_dir() and (p / "README.md").is_file())
APPLY = True # True writes local files; never pushes automatically
NAVY='#0b1729'; CYAN='#55d6ed'; WHITE='#edf6ff'; MUTED='#a5bdd1'
def txt(x,y,s,size=20,color=WHITE,weight='normal',anchor='start'):
    return f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{html.escape(s)}</text>'
def svg(w,h,body):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><defs><pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M32 0H0V32" fill="none" stroke="#243b50" stroke-width="0.6"/></pattern><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#55d6ed"/></marker></defs><rect width="100%" height="100%" rx="16" fill="{NAVY}"/><rect width="100%" height="100%" rx="16" fill="url(#grid)"/>{body}</svg>'
def robot():
    b='<g stroke-linejoin="round" stroke-linecap="round">'
    for x,y,dx in [(845,146,-35),(1040,112,35),(785,190,-35),(980,166,35)]:
        b+=f'<path d="M{x} {y}l{dx} 58l{-dx+12} 64" fill="none" stroke="#7895ad" stroke-width="17"/><circle cx="{x+dx}" cy="{y+58}" r="11" fill="#18374e" stroke="{CYAN}" stroke-width="2"/><circle cx="{x+12}" cy="{y+122}" r="7" fill="{CYAN}"/>'
    return b+'<path d="M765 127L961 82L1080 130L884 178Z" fill="#54768e" stroke="#55d6ed" stroke-width="2"/><path d="M765 127V165L884 217V178Z" fill="#29465e"/><path d="M884 178L1080 130V169L884 217Z" fill="#18374e" stroke="#55d6ed" stroke-width="2"/><path d="M1080 139l28 -7v25l-28 8Z" fill="#54768e"/><path d="M1090 142l10 -3v9l-10 3Z" fill="#55d6ed"/></g>'
def banner():
    b=txt(55,55,'ROBOTICS / CONTROL / LEARNING',18,CYAN,'bold')+txt(55,115,'QUADRUPED',54,WHITE,'bold')+txt(55,174,'LOCOMOTION LAB',54,WHITE,'bold')+txt(58,220,'From classical control to embodied intelligence',23,MUTED)+txt(58,283,'PYTHON  /  MUJOCO  /  UNITREE GO2',18,CYAN)+robot()
    return svg(1200,340,b)
def diagram(title,subtitle,nodes,cols=3):
    w=1200; rows=(len(nodes)+cols-1)//cols; h=145+rows*130
    b=txt(40,50,title,32,WHITE,'bold')+txt(40,82,subtitle,18,MUTED)
    bw=(1120-(cols-1)*30)/cols
    for i,(name,desc,status) in enumerate(nodes):
        r,c=divmod(i,cols); c=c if r%2==0 else cols-1-c
        x=40+c*(bw+30); y=110+r*130
        color={'IMPLEMENTED':'#70d9b1','CURRENT':CYAN,'PLANNED':'#91a5bb'}[status]
        b+=f'<rect x="{x}" y="{y}" width="{bw}" height="100" rx="10" fill="#14283d" stroke="{color}" stroke-width="1.5"/>'+txt(x+15,y+24,f'{i+1:02d} / {status}',13,color,'bold')+txt(x+15,y+52,name,21,WHITE,'bold')+txt(x+15,y+78,desc,15,MUTED)
        if i+1<len(nodes):
            nr,nc=divmod(i+1,cols); nc=nc if nr%2==0 else cols-1-nc
            if nr==r:
                a=x+bw if nc>c else x; z=a+25 if nc>c else a-25
                b+=f'<path d="M{a} {y+50}H{z}" stroke="{CYAN}" stroke-width="2" marker-end="url(#arrow)"/>'
            else: b+=f'<path d="M{x+bw/2} {y+100}v25" stroke="{CYAN}" stroke-width="2" marker-end="url(#arrow)"/>'
    return svg(w,h,b)
I='IMPLEMENTED'; C='CURRENT'; P='PLANNED'
road=[('Fundamentals','PD / tracking / disturbance',I),('Simulation','MuJoCo model and dynamics',I),('Standing control','Pose / robustness / filtering',I),('Gait control','Walk / diagonal trot',I),('Centroidal dynamics','SRBM validation',C),('QP-WBC','Contact forces / constraints',P),('MPC','Predictive locomotion',P),('RL / AMP','Policy training',P),('Perception','Terrain-aware locomotion',P),('Sim2Real','Hardware validation',P),('Cross-platform','Robot-specific adapters',P)]
arch=[('State feedback','Joint and body observations',I),('Gait scheduler','Contact phases / swing targets',I),('SRBM','Model validation only',C),('Desired wrench','Body force and moment',P),('Force allocation','Friction and contact constraints',P),('QP-WBC','Whole-body torque optimization',P)]
control=[('Reference','Body pose and foot targets',I),('Trajectory','Swing and stance scheduling',I),('Inverse kinematics','Joint position references',I),('Joint PD','Tracking and compensation',I),('MuJoCo','Robot dynamics and contacts',I),('Feedback','State for next control step',I)]
platform=[('Unitree Go2','Current simulation platform',C),('Unitree Go1 / A1','Future model adaptation',P),('D1 EDU','Future SDK and deployment',P),('ANYmal','Future simulation adaptation',P),('Spot','Subject to interface access',P),('Other quadrupeds','Model and SDK dependent',P)]
assets={'assets/branding/banner.svg':banner(),'assets/branding/logo.svg':svg(240,240,txt(120,105,'QL',72,CYAN,'bold','middle')+txt(120,145,'LOCOMOTION',19,WHITE,'bold','middle')+txt(120,172,'LAB',20,MUTED,'bold','middle')),'assets/diagrams/roadmap.svg':diagram('Research roadmap','Implemented = scripts available, not full experimental validation',road),'assets/diagrams/system_architecture.svg':diagram('Target control architecture','Conceptual development sequence; planned modules are not yet implemented',arch),'assets/diagrams/control_pipeline.svg':diagram('Current control pipeline','Conceptual IK + PD loop; feedback returns to the next control step',control),'assets/diagrams/platform_overview.svg':diagram('Platform development plan','Future support depends on models, SDKs and control access',platform)}
START='<!-- QLL-VISUALS-START -->'; END='<!-- QLL-VISUALS-END -->'
def readme(old,cn):
    if START in old:
        if END not in old: raise ValueError('Unclosed visual section')
        old=old.split(START,1)[0]+old.split(END,1)[1]
    heading='项目概览' if cn else 'Project overview'
    block=f'''{START}
<p align="center"><img src="assets/branding/banner.svg" alt="Quadruped Locomotion Lab" width="100%"></p>
<p align="center"><a href="README.md">English</a> · <a href="README_CN.md">简体中文</a> · <a href="ROADMAP.md">Roadmap</a> · <a href="CHANGELOG.md">Changelog</a></p>
<p align="center"><img alt="Python" src="https://img.shields.io/badge/Python-3.x-3776AB"> <img alt="MuJoCo" src="https://img.shields.io/badge/Simulation-MuJoCo-167C9B"> <img alt="Platform" src="https://img.shields.io/badge/Platform-Go2-146B8C"></p>

## {heading}

'''
    block+=('当前平台：Unitree Go2；当前阶段：SRBM 质心动力学验证。以下路线图区分已有程序和未来规划，不代表全部实验已经验证。' if cn else 'Current platform: Unitree Go2. Current stage: SRBM validation. Implemented labels indicate available scripts, not validated performance.')+'\n\n'
    for file,en,zh in [('roadmap','Research roadmap','技术路线'),('system_architecture','Target architecture','目标控制架构'),('control_pipeline','Current control pipeline','当前控制流程'),('platform_overview','Platform plan','平台规划')]:
        block+=f'### {zh if cn else en}\n\n![{en}](assets/diagrams/{file}.svg)\n\n'
    return block+END+'\n\n'+old.lstrip()
def main():
    for name in ['README.md','README_CN.md','ROADMAP.md']:
        if not (ROOT/name).is_file(): raise SystemExit(f'Missing {name}; place script in project root.')
    files=dict(assets)
    for name in ['README.md','README_CN.md']:
        files[name]=readme((ROOT/name).read_text(encoding='utf-8-sig'),name=='README_CN.md')
    for name in files: print(('UPDATE' if (ROOT/name).exists() else 'CREATE'),name)
    if not APPLY:
        print('PREVIEW ONLY. Set APPLY = True to write files. No GitHub upload.'); return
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
