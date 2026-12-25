# -*- coding: utf-8 -*-
"""V6.4.2.4 - Go2 quasi-static forward Walk. Simulation only."""
import csv
import time
from pathlib import Path
from datetime import datetime
from contextlib import nullcontext

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import mujoco
except ImportError:
    mujoco = None

# ==================== 1. PyCharm settings ====================
HERE = Path(__file__).resolve().parent
MODEL_PATH = Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie" / "unitree_go2" / "scene.xml"
OUTPUT_DIR = HERE / "results_v6_4_2_4_forward_walk"
GROUPS = {"A": 0.0, "B": 20.0, "C": 40.0, "D": 60.0}
RUN_GROUPS = ("A", "B", "C", "D")
VIEWER_GROUPS = ("C",)  # () = all headless
VIEWER_SPEED = 1.0
CYCLES = 3
DT, BODY_DT = .001, .01
N = round(BODY_DT / DT)
SHIFT_S, SWING_S, LIFT = 1.5, 1.2, .040
CROUCH, STAND = .18, .27
KP, KD, RATE = 200., 5., 300.
ALPHA = -np.expm1(-2*np.pi*40*DT)
BODY_KP = np.array([.6,.8,.8,.35,.35])
BODY_KI = np.array([1.,1.2,1.2,.5,.5])
ILIM = np.array([.03,.15,.15,.025,.025])
CLIM = np.array([.05,.20,.20,.025,.025])
LEGS = ("FL","FR","RL","RR")
ORDER = (0,3,1,2)
JOINTS = [f"{l}_{j}_joint" for l in LEGS for j in ("hip","thigh","calf")]
ACTIVE = ("shift","verify","unload","swing","landing")
CONTACT_N = 1.
UNLOAD_FRAC, UNLOAD_RAMP, UNLOAD_MAX, UNLOAD_TIMEOUT = .20,.4,.018,2.
CLEARANCE = .055

# ==================== 2. Math and trajectory ====================
def smooth(u):
    u = np.clip(u,0.,1.)
    return u**3*(10-15*u+6*u*u)

def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi

def limit(v,cap):
    return v*min(1.,cap/max(np.linalg.norm(v),1e-12))

def euler(q):
    w,x,y,z=q
    return np.array([np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x),-1,1)),
                     np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))])

def quat(r,p,y):
    cr,cp,cy=np.cos(np.array([r,p,y])/2)
    sr,sp,sy=np.sin(np.array([r,p,y])/2)
    return np.array([cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,
                     cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy])

def hull(points):
    pts=sorted(set(map(tuple,points)))
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lo,hi=[],[]
    for p in pts:
        while len(lo)>=2 and cross(lo[-2],lo[-1],p)<=0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi)>=2 and cross(hi[-2],hi[-1],p)<=0: hi.pop()
        hi.append(p)
    return np.asarray(lo[:-1]+hi[:-1]) if len(pts)>=3 else np.asarray(pts)

def halfplanes(points):
    p=hull(points)
    if len(p)<3: raise ValueError("Degenerate support polygon")
    edge=np.roll(p,-1,axis=0)-p
    length=np.linalg.norm(edge,axis=1)
    n=np.column_stack((-edge[:,1],edge[:,0]))/length[:,None]
    return p,n,np.sum(n*p,axis=1)

def margin(point,points):
    try:
        _,n,b=halfplanes(points)
        return float(np.min(n@point-b))
    except ValueError:
        return float("nan")

def safe_com(point,triangle,clearance):
    p,n,b=halfplanes(triangle)
    lengths=np.linalg.norm(np.roll(p,-1,axis=0)-np.roll(p,1,axis=0),axis=1)
    center=np.average(p,axis=0,weights=lengths)
    b=b+min(clearance,.95*np.min(n@center-b))
    candidates=[point,center]
    candidates += [point+(b[i]-n[i]@point)*n[i] for i in range(3)]
    for i in range(3):
        for j in range(i+1,3):
            a=n[[i,j]]
            if abs(np.linalg.det(a))>1e-10:
                candidates.append(np.linalg.solve(a,b[[i,j]]))
    return min((v for v in candidates if np.all(n@v>=b-1e-9)),
               key=lambda v: np.linalg.norm(v-point)).copy()

def swing(start,end,u):
    u=float(np.clip(u,0.,1.))
    p=start+(end-start)*smooth(u)
    apex=max(start[2],end[2]+LIFT)
    p[2]=(start[2]+(apex-start[2])*smooth(2*u) if u<=.5
          else apex+(end[2]-apex)*smooth(2*u-1))
    return p

def foothold(initial,leg,step,length,forward):
    p=initial[leg].copy()
    p[:2]+=(step//4+1)*length*forward
    return p

def mean(values):
    return float(np.mean(values)) if len(values) else float("nan")

def write_csv(path,rows,fields=("time",)):
    keys=list(dict.fromkeys(k for row in rows for k in row)) or list(fields)
    tmp=path.with_suffix(".csv.tmp")
    with tmp.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def save_fig(fig,folder,name):
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{name}.{ext}",dpi=160,bbox_inches="tight")
    plt.close(fig)

# ==================== 3. Standalone Go2 interface ====================
class Go2:
    def __init__(self):
        self.m=m=mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        m.opt.timestep=DT
        m.opt.gravity[:]=[0,0,-9.81]
        self.d,self.ik=mujoco.MjData(m),mujoco.MjData(m)
        d=self.d
        def obj(kind,name):
            i=mujoco.mj_name2id(m,kind,name)
            if i<0: raise RuntimeError(f"Missing model object: {name}")
            return i
        j=np.array([obj(mujoco.mjtObj.mjOBJ_JOINT,n) for n in JOINTS])
        self.qi,self.vi=m.jnt_qposadr[j],m.jnt_dofadr[j]
        acts=[]
        for jid in j:
            a=np.flatnonzero((m.actuator_trntype==mujoco.mjtTrn.mjTRN_JOINT)
                             &(m.actuator_trnid[:,0]==jid))
            if len(a)!=1: raise RuntimeError("One torque motor per joint required")
            acts.append(a[0])
        self.ai=a=np.array(acts)
        if not (np.allclose(m.actuator_gear[a,0],1)
                and np.allclose(m.actuator_gainprm[a,0],1)
                and np.all(m.actuator_gaintype[a]==mujoco.mjtGain.mjGAIN_FIXED)
                and np.all(m.actuator_biastype[a]==mujoco.mjtBias.mjBIAS_NONE)
                and np.all(m.actuator_dyntype[a]==mujoco.mjtDyn.mjDYN_NONE)):
            raise RuntimeError("Direct torque actuators required")
        free=np.flatnonzero(m.jnt_type==mujoco.mjtJoint.mjJNT_FREE)
        if len(free)!=1: raise RuntimeError("One floating base required")
        self.b=int(m.jnt_qposadr[free[0]])
        self.body=int(m.jnt_bodyid[free[0]])
        self.fi=np.array([obj(mujoco.mjtObj.mjOBJ_GEOM,n) for n in LEGS])
        self.fb=m.geom_bodyid[self.fi]
        self.floor=obj(mujoco.mjtObj.mjOBJ_GEOM,"floor")
        self.lookup={int(g):i for i,g in enumerate(self.fi)}
        self.ql=np.where(m.jnt_limited[j],m.jnt_range[j,0],-np.inf)
        self.qu=np.where(m.jnt_limited[j],m.jnt_range[j,1],np.inf)
        self.tl=np.maximum(np.where(m.actuator_ctrllimited[a],m.actuator_ctrlrange[a,0],-np.inf),
                           np.where(m.actuator_forcelimited[a],m.actuator_forcerange[a,0],-np.inf))
        self.tu=np.minimum(np.where(m.actuator_ctrllimited[a],m.actuator_ctrlrange[a,1],np.inf),
                           np.where(m.actuator_forcelimited[a],m.actuator_forcerange[a,1],np.inf))
        key=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_KEY,"home")
        if key>=0: mujoco.mj_resetDataKeyframe(m,d,key)
        else:
            mujoco.mj_resetData(m,d)
            d.qpos[self.b:self.b+7]=[0,0,STAND,1,0,0,0]
            d.qpos[self.qi]=np.tile([0,.9,-1.8],4)
        d.qvel[:]=0
        d.ctrl[:]=0
        mujoco.mj_forward(m,d)
        self.home=d.qpos.copy()
        self.xy=self.base()[:2]
        self.yaw=self.angles()[2]
        self.anchors=self.feet()
        self.weight=m.body_subtreemass[self.body]*9.81

    def base(self):
        return self.d.qpos[self.b:self.b+3].copy()

    def angles(self):
        return euler(self.d.qpos[self.b+3:self.b+7])

    def feet(self):
        return self.d.geom_xpos[self.fi].copy()

    def solve_ik(self,h,roll,pitch,yaw,xy,target,q):
        m,d=self.m,self.ik
        d.qpos[:]=self.home
        d.qvel[:]=0
        d.qpos[self.b:self.b+3]=[*xy,h]
        d.qpos[self.b+3:self.b+7]=quat(roll,pitch,yaw)
        q=np.clip(q.copy(),self.ql,self.qu)
        jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
        for it in range(51):
            d.qpos[self.qi]=q
            mujoco.mj_kinematics(m,d)
            mujoco.mj_comPos(m,d)
            feet=d.geom_xpos[self.fi]
            err=target-feet
            residual=float(np.max(np.linalg.norm(err,axis=1)))
            if residual<=.0001: return q,True,residual,it
            if it==50: break
            J=np.zeros((12,12))
            for i in range(4):
                mujoco.mj_jac(m,d,jp,jr,feet[i],int(self.fb[i]))
                J[3*i:3*i+3]=jp[:,self.vi]
            dq=J.T@np.linalg.solve(J@J.T+.015**2*np.eye(12),err.ravel())
            q=np.clip(q+np.clip(dq,-.15,.15),self.ql,self.qu)
        return q,False,residual,50

    def crouch(self):
        q,ok,err,_=self.solve_ik(CROUCH,0,0,self.yaw,self.xy,self.anchors,self.home[self.qi])
        if not ok: raise RuntimeError(f"Crouch IK failed: {1000*err:.3f} mm")
        mujoco.mj_resetData(self.m,self.d)
        self.d.qpos[:]=self.home
        self.d.qpos[self.b+2]=CROUCH
        self.d.qpos[self.qi]=q
        mujoco.mj_forward(self.m,self.d)
        return q

    def contacts(self):
        grf=np.zeros((4,3))
        wrench=np.zeros(6)
        other=False
        for i in range(self.d.ncon):
            c=self.d.contact[i]
            if c.efc_address<0: continue
            a,b=int(c.geom1),int(c.geom2)
            if a==self.floor and b in self.lookup: j,sign=self.lookup[b],1
            elif b==self.floor and a in self.lookup: j,sign=self.lookup[a],-1
            else:
                other |= a==self.floor or b==self.floor
                continue
            mujoco.mj_contactForce(self.m,self.d,i,wrench)
            grf[j]+=sign*np.asarray(c.frame).reshape(3,3).T@wrench[:3]
        return grf,other

# ==================== 4. FSM and controller ====================
def run(group,folder):
    folder.mkdir(parents=True,exist_ok=True)
    length=GROUPS[group]/1000
    r=Go2()
    m,d=r.m,r.d
    qprev=r.crouch()
    qstart,qend=qprev.copy(),qprev.copy()
    qf,vf=d.qpos[r.qi].copy(),d.qvel[r.vi].copy()
    anchors=r.anchors.copy()
    xy=r.xy.copy()
    xystart,xygoal=xy.copy(),xy.copy()
    origin=com0=fixed=None
    yaw0=r.yaw
    direction=np.array([np.cos(yaw0),np.sin(yaw0)])
    lateral=np.array([-direction[1],direction[0]])
    bias=np.zeros(2)
    comp=np.zeros((4,2))
    planned=np.zeros(2)
    integral,prev_tau=np.zeros(5),np.zeros(12)
    jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
    old_feet=r.feet()
    foot_vel=np.zeros((4,3))
    prev_contact=np.zeros(4,dtype=bool)
    stance_origin=old_feet.copy()
    slip_path,slip_peak=np.zeros(4),np.zeros(4)
    phase,entered,index="initialize",0.,0
    total=4*CYCLES
    reason=""
    rows,steps,cycles,attempts=[],[],[],[]
    gate=air=lift=lost=impact=err_sq=err_n=0.
    min_sm=overall_sm=np.inf
    start=swing_start=landing=nominal=None
    unload_z=unload_time=0.
    pre_grf=unload_force=float("nan")
    failures=consecutive=low_support=other_touch=0
    counts=np.zeros(5,dtype=int)
    peak_rate=0.
    cycle_sum,cycle_n=np.zeros(2),0
    threshold=UNLOAD_FRAC*r.weight/4
    t=0.
    walk_end=None
    sm=float("nan")
    grf=np.zeros((4,3))
    contact=np.zeros(4,dtype=bool)
    attempt_open=False

    def enter(name):
        nonlocal phase,entered,gate
        phase,entered,gate=name,t,0.
        print(f"{t:7.3f}s {name:11s} step={index+1}",flush=True)

    def prepare(body,com,feet):
        nonlocal xystart,xygoal,planned,nominal,landing,start
        nonlocal gate,air,lift,lost,impact,err_sq,err_n,min_sm
        nonlocal unload_z,unload_time,pre_grf,unload_force,attempt_open
        leg=ORDER[index%4]
        support=np.arange(4)!=leg
        triangle=feet[support,:2]
        progress=(index+.5)/4*length
        desired=.8*triangle.mean(axis=0)+.2*(com0+progress*direction)+bias
        planned=safe_com(desired,triangle,CLEARANCE)
        xystart=xy.copy()
        xygoal=body[:2]+planned-com
        nominal=foothold(fixed,leg,index,length,direction)
        landing=nominal.copy()
        landing[:2]-=comp[leg]
        gate=air=lift=lost=impact=err_sq=err_n=0.
        min_sm=np.inf
        unload_z=unload_time=0.
        pre_grf=unload_force=float("nan")
        start=None
        attempt_open=True
        enter("shift")

    def attempt(status):
        leg=ORDER[index%4]
        return dict(step=index+1,cycle=index//4+1,leg=LEGS[leg],
                    phase=phase,status=status,time=t,reason=reason,
                    actual_lift_mm=1000*lift,airborne_s=air,
                    margin_mm=1000*sm,force_N=grf[leg,2],
                    unload_force_N=unload_force,unload_time_s=unload_time,
                    unload_z_mm=1000*unload_z,
                    support_contacts=int(contact[np.arange(4)!=leg].sum()))

    if group in VIEWER_GROUPS:
        from mujoco import viewer
        context=viewer.launch_passive(m,d)
    else: context=nullcontext(None)

    try:
        with context as vis:
            if vis is not None:
                with vis.lock():
                    vis.cam.type=mujoco.mjtCamera.mjCAMERA_TRACKING
                    vis.cam.trackbodyid=r.body
                    vis.cam.distance,vis.cam.azimuth,vis.cam.elevation=1.6,135,-20
                vis.sync()
            wall=time.perf_counter()
            for k in range(int((16+total*(SHIFT_S+SWING_S+7))/DT)):
                t=k*DT
                if vis is not None and not vis.is_running():
                    reason="Viewer closed by user"; break
                body,angles,feet=r.base(),r.angles(),r.feet()
                com=d.subtree_com[r.body,:2].copy()
                grf,other=r.contacts()
                contact=grf[:,2]>CONTACT_N
                leg=ORDER[index%4]
                support=np.arange(4)!=leg
                sm=margin(com,feet[support,:2])
                elapsed=t-entered
                h=CROUCH+(STAND-CROUCH)*smooth((t-3)/4)
                target=anchors.copy()
                delta_foot=feet-old_feet
                foot_vel+=.17*(delta_foot/DT-foot_vel)
                if (not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel))
                    or body[2]<.10 or max(abs(angles[:2]))>np.deg2rad(45)):
                    reason="Fall or invalid state"; break

                if phase in ACTIVE:
                    counts[int(contact.sum())]+=1
                    low_support+=int(contact.sum()<3)
                    other_touch+=int(other)
                    cycle_sum+=com
                    cycle_n+=1
                    mask=contact.copy()
                    if phase in ("unload","swing","landing"): mask[leg]=False
                    new=contact&~prev_contact
                    stance_origin[new]=feet[new]
                    continuous=mask&prev_contact
                    slip_path[continuous]+=np.linalg.norm(delta_foot[continuous,:2],axis=1)
                    disp=np.linalg.norm(feet[:,:2]-stance_origin[:,:2],axis=1)
                    slip_peak[mask]=np.maximum(slip_peak[mask],disp[mask])
                old_feet,prev_contact=feet.copy(),contact.copy()

                if phase=="initialize" and t>=9:
                    if not np.all(contact): reason="Initial contact failed"; break
                    origin,com0,fixed=body.copy(),com.copy(),feet.copy()
                    anchors,stance_origin=fixed.copy(),fixed.copy()
                    yaw0=angles[2]
                    direction=np.array([np.cos(yaw0),np.sin(yaw0)])
                    lateral=np.array([-direction[1],direction[0]])
                    target=anchors.copy()
                    prepare(body,com,feet)

                elif phase=="shift":
                    xy=xystart+(xygoal-xystart)*smooth(elapsed/SHIFT_S)
                    if elapsed>=SHIFT_S: enter("verify")

                elif phase=="verify":
                    gate=gate+DT if np.all(contact) and sm>=.008 else 0.
                    if gate>=.2:
                        start=feet[leg].copy()
                        target[leg]=start
                        pre_grf=float(grf[leg,2])
                        enter("unload")
                    elif elapsed>2: reason="Pre-lift support gate failed"; break

                elif phase=="unload":
                    support_ok=np.all(contact[support]) and sm>=.012
                    unload_z=max(unload_z,.012*smooth(elapsed/UNLOAD_RAMP))
                    excess=max(0.,grf[leg,2]-threshold)
                    if elapsed>=UNLOAD_RAMP and support_ok and excess>0:
                        unload_z=min(UNLOAD_MAX,unload_z+min(.020,.002+.002*excess)*DT)
                    target[leg]=start.copy()
                    target[leg,2]+=unload_z
                    air+=DT if not contact[leg] else 0.
                    lift=max(lift,float(feet[leg,2]-start[2]))
                    gate=gate+DT if support_ok and grf[leg,2]<=threshold else 0.
                    lost=lost+DT if not np.all(contact[support]) or not sm>=0 else 0.
                    if lost>.05:
                        unload_time,unload_force=elapsed,float(grf[leg,2])
                        reason="Unloading support lost"; break
                    if elapsed>=UNLOAD_RAMP and gate>=.05:
                        unload_time,unload_force=elapsed,float(grf[leg,2])
                        swing_start=target[leg].copy()
                        enter("swing")
                    elif elapsed>UNLOAD_TIMEOUT:
                        unload_time,unload_force=elapsed,float(grf[leg,2])
                        reason="Adaptive unloading timeout"; break

                elif phase=="swing":
                    target[leg]=swing(swing_start,landing,elapsed/SWING_S)
                    air+=DT if not contact[leg] else 0.
                    lift=max(lift,float(feet[leg,2]-start[2]))
                    err_sq+=float(np.sum((feet[leg]-target[leg])**2))
                    err_n+=1
                    min_sm=min(min_sm,sm) if np.isfinite(sm) else -np.inf
                    overall_sm=min(overall_sm,min_sm)
                    lost=lost+DT if not np.all(contact[support]) or not sm>=0 else 0.
                    if lost>.05: reason="Swing support lost"; break
                    if elapsed>=SWING_S: enter("landing")

                elif phase=="landing":
                    target[leg]=landing
                    impact=max(impact,float(grf[leg,2]))
                    gate=gate+DT if np.all(contact) else 0.
                    if gate>=.25:
                        if air<.1 or lift<.01: reason="Insufficient actual lift"; break
                        error=feet[leg,:2]-nominal[:2]
                        landing_error=feet[leg,:2]-landing[:2]
                        displacement=feet[leg,:2]-start[:2]
                        steps.append(dict(step=index+1,cycle=index//4+1,leg=LEGS[leg],
                            target_step_mm=1000*length,actual_foot_forward_mm=1000*(displacement@direction),
                            actual_foot_lateral_mm=1000*(displacement@lateral),
                            nominal_error_mm=1000*np.linalg.norm(error),
                            landing_error_mm=1000*np.linalg.norm(landing_error),
                            lift_mm=1000*lift,airborne_s=air,
                            rmse_mm=1000*np.sqrt(err_sq/max(1,err_n)),
                            min_margin_mm=1000*min_sm,prelift_grf_N=pre_grf,
                            unload_force_N=unload_force,unload_time_s=unload_time,
                            unload_z_mm=1000*unload_z,landing_peak_N=impact))
                        attempts.append(attempt("completed"))
                        attempt_open=False
                        comp[leg]=limit(comp[leg]+.35*error,.008)
                        anchors[leg]=landing
                        target=anchors.copy()
                        stance_origin[leg]=feet[leg]
                        index+=1
                        if index%4==0:
                            cycle=index//4
                            expected=cycle*length
                            actual=body[:2]-origin[:2]
                            avg=cycle_sum/max(cycle_n,1)
                            # Only compensate undesired lateral drift; do not cancel forward motion.
                            bias=lateral*np.clip(-.6*((avg-com0)@lateral),-.020,.020)
                            nominal_end=fixed[:,:2]+expected*direction
                            cycles.append(dict(cycle=cycle,time=t,
                                expected_forward_mm=1000*expected,
                                actual_forward_mm=1000*(actual@direction),
                                lateral_mm=1000*(actual@lateral),
                                forward_error_mm=1000*(actual@direction-expected),
                                foot_nominal_error_mm=1000*np.max(np.linalg.norm(feet[:,:2]-nominal_end,axis=1)),
                                yaw_deg=np.degrees(wrap(angles[2]-yaw0))))
                            cycle_sum,cycle_n=np.zeros(2),0
                            write_csv(folder/"steps.csv",steps)
                            write_csv(folder/"cycles.csv",cycles)
                            write_csv(folder/"attempts.csv",attempts)
                        if index==total:
                            walk_end=t
                            xystart=xy.copy()
                            desired=origin[:2]+CYCLES*length*direction
                            xygoal=desired if margin(com+desired-body[:2],feet[:,:2])>=.020 else body[:2]+feet[:,:2].mean(axis=0)-com
                            enter("final")
                        else: prepare(body,com,feet)
                    elif elapsed>2: reason="Landing timeout"; break

                elif phase=="final":
                    xy=xystart+(xygoal-xystart)*smooth(elapsed/3)
                    gate=gate+DT if elapsed>=3 and np.all(contact) else 0.
                    if elapsed>=5:
                        if gate<.25: reason="Final contact failed"
                        break

                # Outer-loop body PI and damped IK, 100 Hz.
                residual,iterations=float("nan"),-1
                if k%N==0:
                    correction_xy=limit(.45*(planned-com),.012) if phase in ("verify","unload","swing","landing") else np.zeros(2)
                    yaw_target=yaw0+np.clip(.65*wrap(yaw0-angles[2]),-.08,.08)
                    xyref=xy+correction_xy
                    error=np.r_[h-body[2],-angles[:2],xyref-body[:2]]
                    integral=np.clip(integral+error*BODY_DT,-ILIM,ILIM)
                    corr=np.clip(BODY_KP*error+BODY_KI*integral,-CLIM,CLIM)
                    qnew,ok,residual,iterations=r.solve_ik(
                        np.clip(h+corr[0],.14,.34),corr[1],corr[2],yaw_target,xyref+corr[3:],target,qprev)
                    if not ok:
                        failures+=1
                        consecutive+=1
                        qnew=qprev.copy()
                    else: consecutive=0
                    if consecutive>=20: reason="Repeated IK failure"; break
                    qstart,qend,qprev=qprev.copy(),qnew.copy(),qnew.copy()

                # Joint PD, filtered feedback, 1000 Hz.
                qd=qstart+(k%N)/N*(qend-qstart)
                vd=(qend-qstart)/BODY_DT
                qf+=ALPHA*(d.qpos[r.qi]-qf)
                vf+=ALPHA*(d.qvel[r.vi]-vf)
                raw=KP*(qd-qf)+KD*(vd-vf)
                if phase=="swing":
                    u=np.clip((t-entered)/SWING_S,0,1)
                    blend=smooth(u/.15)*smooth((1-u)/.15)
                    sl=slice(3*leg,3*leg+3)
                    raw[sl]+=blend*d.qfrc_bias[r.vi[sl]]
                    mujoco.mj_jac(m,d,jp,jr,feet[leg],int(r.fb[leg]))
                    force=np.clip(1000*(target[leg]-feet[leg]),-15,15)
                    before,after=max(0,u-DT/SWING_S),min(1,u+DT/SWING_S)
                    vel=(swing(swing_start,landing,after)-swing(swing_start,landing,before))/max(DT,(after-before)*SWING_S)
                    force[:2]=limit(1600*(target[leg,:2]-feet[leg,:2])+35*(vel[:2]-foot_vel[leg,:2]),20.)
                    raw[sl]+=blend*np.clip(jp[:,r.vi[sl]].T@force,-5.,5.)

                if phase in ACTIVE:
                    for i in range(4):
                        if not contact[i] or (i==leg and phase in ("unload","swing","landing")): continue
                        sl=slice(3*i,3*i+3)
                        mujoco.mj_jac(m,d,jp,jr,feet[i],int(r.fb[i]))
                        force=limit(450*(target[i,:2]-feet[i,:2])-12*foot_vel[i,:2],
                                    min(8.,.25*max(0.,grf[i,2])))
                        raw[sl]+=np.clip(jp[:2,r.vi[sl]].T@force,-2.,2.)

                tau=prev_tau+np.clip(np.clip(raw,r.tl,r.tu)-prev_tau,-RATE*DT,RATE*DT)
                rate=np.max(abs(tau-prev_tau))/DT
                peak_rate=max(peak_rate,float(rate))
                prev_tau=tau.copy()
                d.ctrl[:]=0
                d.ctrl[r.ai]=tau

                if k%N==0:
                    rel=body[:2]-origin[:2] if origin is not None else np.full(2,np.nan)
                    row=dict(time=t,phase=phase,step=min(index+1,total),height=body[2],height_ref=h,
                        forward_mm=1000*(rel@direction),lateral_mm=1000*(rel@lateral),
                        body_ref_forward_mm=1000*((xy-origin[:2])@direction) if origin is not None else np.nan,
                        roll_deg=np.degrees(angles[0]),pitch_deg=np.degrees(angles[1]),
                        yaw_deg=np.degrees(wrap(angles[2]-yaw0)),com_x=com[0],com_y=com[1],
                        contacts=int(contact.sum()),support_margin_mm=1000*margin(com,feet[contact,:2]),
                        triangle_margin_mm=1000*sm,peak_rate=rate,ik_residual_mm=1000*residual,
                        ik_iterations=iterations,nonfoot_contact=int(other),swing_leg=LEGS[leg],
                        swing_grf_N=grf[leg,2],unload_threshold_N=threshold,unload_z_mm=1000*unload_z)
                    for i,n in enumerate(LEGS):
                        row.update({f"z_{n}":feet[i,2],f"zref_{n}":target[i,2],f"contact_{n}":int(contact[i]),
                            f"grf_{n}":grf[i,2],f"grfx_{n}":grf[i,0],f"grfy_{n}":grf[i,1],
                            f"x_{n}":feet[i,0],f"y_{n}":feet[i,1],f"xref_{n}":target[i,0],f"yref_{n}":target[i,1],
                            f"slip_{n}_mm":1000*slip_path[i],f"slip_peak_{n}_mm":1000*slip_peak[i]})
                    for j,n in enumerate(JOINTS):
                        row.update({f"q_{n}":d.qpos[r.qi[j]],f"qd_{n}":qd[j],f"dq_{n}":d.qvel[r.vi[j]],
                                    f"vd_{n}":vd[j],f"tau_{n}":tau[j]})
                    for i,n in enumerate(("h","roll","pitch","x","y")): row[f"pi_{n}"]=integral[i]
                    rows.append(row)
                mujoco.mj_step(m,d)
                mujoco.mj_forward(m,d)
                if vis is not None and k%20==0:
                    vis.sync()
                    delay=wall+(k+1)*DT/VIEWER_SPEED-time.perf_counter()
                    if delay>0: time.sleep(delay)
            else: reason="Experiment timeout"
    except KeyboardInterrupt: reason="Interrupted by user"

    # Save failed attempts as well as successful steps.
    if attempt_open and reason:
        attempts.append(attempt("interrupted" if reason in ("Interrupted by user","Viewer closed by user") else "failed"))
    completed=not reason and index==total
    rel=r.base()[:2]-origin[:2] if origin is not None else np.full(2,np.nan)
    active=[x for x in rows if x["phase"] in ACTIVE]
    final_forward=1000*(rel@direction)
    final_lateral=1000*(rel@lateral)
    final_yaw=np.degrees(wrap(r.angles()[2]-yaw0))
    expected_mm=CYCLES*GROUPS[group]
    walk_s=walk_end-9 if walk_end is not None else np.nan
    final_err=(1000*np.max(np.linalg.norm(r.feet()[:,:2]-(fixed[:,:2]+CYCLES*length*direction),axis=1))
               if completed else np.nan)
    min_margin=1000*overall_sm if overall_sm!=np.inf else np.nan
    avg=lambda key: mean([x[key] for x in steps])
    summary=dict(group=group,step_length_mm=GROUPS[group],success=bool(completed),reason=reason,
        failed_phase=phase if reason else "",steps_completed=index,cycles_completed=index//4,
        requested_cycles=CYCLES,expected_forward_mm=expected_mm,actual_forward_mm=final_forward,
        forward_error_mm=final_forward-expected_mm,actual_lateral_mm=final_lateral,
        final_yaw_deg=final_yaw,final_foot_nominal_error_mm=final_err,
        mean_lift_mm=avg("lift_mm"),mean_foot_rmse_mm=avg("rmse_mm"),
        mean_landing_error_mm=avg("landing_error_mm"),mean_unload_time_s=avg("unload_time_s"),
        mean_actual_foot_forward_mm=avg("actual_foot_forward_mm"),
        min_swing_margin_mm=min_margin,ik_failures=failures,peak_rate_Nm_s=peak_rate,
        support_below3_s=low_support*DT,nonfoot_contact_s=other_touch*DT,
        height_rmse_mm=np.sqrt(mean([(1000*(x["height"]-x["height_ref"]))**2 for x in active])),
        peak_roll_pitch_deg=max((max(abs(x["roll_deg"]),abs(x["pitch_deg"])) for x in active),default=np.nan),
        four_contact_pct=100*counts[4]/max(1,counts.sum()),three_contact_pct=100*counts[3]/max(1,counts.sum()),
        walk_duration_s=walk_s,sim_time_s=t,
        average_forward_speed_mm_s=final_forward/(t-9) if completed and t>9 else np.nan)
    summary.update({f"slip_path_{n}_mm":1000*slip_path[i] for i,n in enumerate(LEGS)})
    for name,data in (("summary",[summary]),("steps",steps),("cycles",cycles),("attempts",attempts),("history",rows)):
        write_csv(folder/f"{name}.csv",data)
    print(summary,flush=True)
    plots(folder,rows,cycles)
    return summary

# ==================== 5. PDF + PNG figures ====================
def plots(folder,rows,cycles):
    if not rows: return
    t=[r["time"] for r in rows]
    series=[
        ("01_Height",["height","height_ref"],"m"),
        ("02_Foot_Z",[f"z_{n}" for n in LEGS]+[f"zref_{n}" for n in LEGS],"m"),
        ("03_Contact",[f"contact_{n}" for n in LEGS],"contact"),
        ("04_Support_Margin",["support_margin_mm","triangle_margin_mm"],"mm"),
        ("05_GRF",[f"grf_{n}" for n in LEGS],"N"),
        ("06_Body_Angles",["roll_deg","pitch_deg","yaw_deg"],"deg"),
        ("07_Torque_Rate",["peak_rate"],"Nm/s"),
        ("08_Forward",["forward_mm","body_ref_forward_mm","lateral_mm"],"mm"),
        ("10_IK_Residual",["ik_residual_mm"],"mm"),
        ("13_Stance_Travel",[f"slip_{n}_mm" for n in LEGS],"mm"),
        ("14_Stance_Peak",[f"slip_peak_{n}_mm" for n in LEGS],"mm"),
        ("15_Unload_Force",["swing_grf_N","unload_threshold_N"],"N"),
        ("16_Horizontal_GRF",[f"grfx_{n}" for n in LEGS]+[f"grfy_{n}" for n in LEGS],"N"),
        ("20_Unload_Height",["unload_z_mm"],"mm"),
        ("21_Body_PI",[f"pi_{n}" for n in ("h","roll","pitch","x","y")],"integral")]
    for name,keys,unit in series:
        fig,ax=plt.subplots(figsize=(11,4))
        for key in keys: ax.plot(t,[r[key] for r in rows],label=key)
        ax.set(xlabel="Time (s)",ylabel=unit)
        ax.grid(alpha=.25)
        ax.legend(loc="upper right",ncol=2)
        save_fig(fig,folder,name)
    fig,ax=plt.subplots()
    ax.plot([r["com_x"] for r in rows],[r["com_y"] for r in rows])
    ax.set(xlabel="World X (m)",ylabel="World Y (m)",aspect="equal")
    save_fig(fig,folder,"09_CoM_XY")
    if cycles:
        fig,ax=plt.subplots()
        for key in ("expected_forward_mm","actual_forward_mm","lateral_mm"):
            ax.plot([r["cycle"] for r in cycles],[r[key] for r in cycles],"o-",label=key)
        ax.set(xlabel="Cycle",ylabel="mm")
        ax.legend(loc="upper left")
        save_fig(fig,folder,"11_Cycle_Progress")
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,n in zip(axes.ravel(),LEGS):
        ax.plot([r[f"x_{n}"] for r in rows],[r[f"y_{n}"] for r in rows],label="Actual")
        ax.plot([r[f"xref_{n}"] for r in rows],[r[f"yref_{n}"] for r in rows],"--",label="Reference")
        ax.set(title=n,xlabel="X (m)",ylabel="Y (m)",aspect="equal")
        ax.legend(loc="upper right")
    save_fig(fig,folder,"12_Foot_XY")
    for name,a,b,unit in (("17_Joint_Position","q_","qd_","rad"),
                          ("18_Joint_Velocity","dq_","vd_","rad/s"),
                          ("19_Joint_Torque","tau_",None,"Nm")):
        fig,axes=plt.subplots(4,3,figsize=(13,9),sharex=True)
        for ax,n in zip(axes.ravel(),JOINTS):
            ax.plot(t,[r[a+n] for r in rows],label="Actual" if b else "Command")
            if b: ax.plot(t,[r[b+n] for r in rows],"--",label="Reference")
            ax.set(title=n,ylabel=unit)
            ax.grid(alpha=.2)
        axes.ravel()[0].legend(loc="upper right")
        save_fig(fig,folder,name)

def comparison_plot(root,rows):
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    labels=[r["group"] for r in rows]
    for ax,key,unit in zip(axes.ravel(),
        ("actual_forward_mm","actual_lateral_mm","min_swing_margin_mm","steps_completed"),
        ("Forward (mm)","Lateral (mm)","Margin (mm)","Completed steps")):
        ax.bar(labels,[r[key] for r in rows],color=["#2574a9" if r["success"] else "#b0b0b0" for r in rows])
        ax.set_ylabel(unit)
        ax.grid(axis="y",alpha=.2)
    save_fig(fig,root,"comparison")

# ==================== 6. Self-test and entry point ====================
def self_test():
    a=np.array([0.,0.,.03])
    b=np.array([.04,0.,.02])
    assert np.allclose(swing(a,b,0),a)
    assert np.allclose(swing(a,b,1),b)
    assert np.isclose(swing(a,b,.5)[2],.06)
    tri=np.array([[0.,0.],[.4,0.],[0.,.3]])
    assert margin(safe_com(np.array([-.1,-.1]),tri,.03),tri)>=.03-1e-9
    assert np.allclose(euler(quat(.1,-.2,.3)),[.1,-.2,.3])
    for index in range(12):
        p=foothold(np.zeros((4,3)),ORDER[index%4],index,.04,np.array([1.,0.]))
        assert np.isclose(p[0],.04*(index//4+1))
    print("Math and foothold tests passed (not physics validation).")

def main():
    self_test()
    if mujoco is None: raise ImportError("Install mujoco in robot_rl")
    if not MODEL_PATH.is_file(): raise FileNotFoundError(f"Set MODEL_PATH: {MODEL_PATH}")
    if CYCLES<1 or VIEWER_SPEED<=0 or not set(RUN_GROUPS)<=set(GROUPS): raise ValueError("Invalid settings")
    root=OUTPUT_DIR/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    summaries=[]
    for group in RUN_GROUPS:
        print(f"\n===== Group {group}: {GROUPS[group]} mm =====",flush=True)
        summaries.append(run(group,root/group))
        write_csv(root/"comparison.csv",summaries)
        if summaries[-1]["reason"]=="Interrupted by user": break
    if summaries: comparison_plot(root,summaries)
    print("All results:",root,flush=True)

if __name__=="__main__":
    main()