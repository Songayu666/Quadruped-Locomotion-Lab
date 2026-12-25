# -*- coding: utf-8 -*-
"""V6.4.3.1: Go2 SRBM and centroidal dynamics validation, simulation only."""
from pathlib import Path
from datetime import datetime
from contextlib import nullcontext
import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import mujoco
except ImportError:
    mujoco = None

# 1. PyCharm settings
HERE = Path(__file__).resolve().parent
MODEL_PATH = Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie" / "unitree_go2" / "scene.xml"
OUTPUT_DIR = HERE / "results_v6_4_3_1_srbm"
# stride_mm, shift_s, swing_s, unloading ramp_s
GROUPS = {"S": (0., .6, .65, .35),
          "A": (0., .6, .65, .35),
          "B": (20., .6, .65, .35),
          "C": (40., .6, .65, .35),
          "D": (40., .3, .40, .25)}
RUN_GROUPS = ("S", "A", "D")
VIEWER_GROUPS = ("D",)
VIEWER_SPEED = 1.
CYCLES = 3
DT, BODY_DT = .001, .01
N = round(BODY_DT / DT)
KP, KD, RATE = 200., 5., 300.
ALPHA = -np.expm1(-2*np.pi*40*DT)
CROUCH, STAND, LIFT = .18, .27, .040
BODY_KP = np.array([.6,.8,.8,.35,.35])
BODY_KI = np.array([1.,1.2,1.2,.5,.5])
ILIM = np.array([.03,.15,.15,.025,.025])
CLIM = np.array([.05,.20,.20,.025,.025])
LEGS = ("FL","FR","RL","RR")
JOINTS = [f"{l}_{j}_joint" for l in LEGS for j in ("hip","thigh","calf")]
PAIRS = (np.array([0,3]), np.array([1,2]))
ACTIVE = ("shift","verify","unload","swing","landing")
CONTACT_N = 1.
UNLOAD_FRAC = .25
UNLOAD_Z_MAX = .025
UNLOAD_TIMEOUT = 2.5
STAND_HOLD_S = 5.
SUPPORT_LOSS_MAX = .060
# Optional single-factor experiments, disabled by default.
NOISE_STD_Q = 0.
NOISE_STD_DQ = 0.
PUSH_N = 0.
PUSH_DURATION = .15
ENABLE_SWING_FEEDBACK = True
ENABLE_STANCE_FEEDBACK = True
ENABLE_LINE_FEEDBACK = True
SEED = 2026

# 2. Math, reference trajectories, and evaluation geometry
def smooth(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10 - 15*u + 6*u*u)

def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def euler(q):
    w, x, y, z = q
    return np.array([np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x), -1, 1)),
                     np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))])

def quat(r, p, y):
    cr, cp, cy = np.cos(np.array([r,p,y])/2)
    sr, sp, sy = np.sin(np.array([r,p,y])/2)
    return np.array([cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                     cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy])

def limit(v,cap):
    return v*min(1.,cap/max(np.linalg.norm(v),1e-12))

def segment_projection(p,a,b,edge=.05):
    v=b-a
    u=np.clip((p-a)@v/max(v@v,1e-12),edge,1-edge)
    return a+u*v

def line_metrics(p,a,b):
    v=b-a
    length=np.linalg.norm(v)
    if length<1e-8: return np.nan,np.nan
    u=(p-a)@v/(length**2)
    perpendicular=(v[0]*(p-a)[1]-v[1]*(p-a)[0])/length
    return float(perpendicular),float(u)

def swing(start,end,u):
    u=float(np.clip(u,0.,1.))
    p=start+(end-start)*smooth(u)
    apex=max(start[2],end[2]+LIFT)
    p[2]=(start[2]+(apex-start[2])*smooth(2*u) if u<=.5
          else apex+(end[2]-apex)*smooth(2*u-1))
    return p

def foothold(initial,pair,index,length,direction):
    p=initial[pair].copy()
    p[:,:2]+=(index//2+1)*length*direction
    return p

def mean(x):
    return float(np.mean(x)) if len(x) else np.nan

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row)) or ["time"]
    tmp=path.with_suffix(".csv.tmp")
    with tmp.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def save_fig(fig,folder,name):
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{name}.{ext}",dpi=160)
    plt.close(fig)

# 3. Model interface (standalone)
class Go2:
    def __init__(self):
        self.m = m = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        m.opt.timestep = DT
        m.opt.gravity[:] = [0, 0, -9.81]
        self.d, self.ik = mujoco.MjData(m), mujoco.MjData(m)
        d = self.d
        def obj(kind, name):
            i = mujoco.mj_name2id(m, kind, name)
            if i < 0:
                raise RuntimeError(f"Model object missing: {name}")
            return i
        joints = np.array([obj(mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS])
        self.qi, self.vi = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        acts = []
        for j in joints:
            a = np.flatnonzero((m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                               & (m.actuator_trnid[:,0] == j))
            if len(a) != 1:
                raise RuntimeError("Expected one torque motor per joint")
            acts.append(a[0])
        self.ai = a = np.array(acts)
        if not (np.allclose(m.actuator_gear[a,0], 1)
                and np.allclose(m.actuator_gainprm[a,0], 1)
                and np.all(m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED)
                and np.all(m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE)
                and np.all(m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE)):
            raise RuntimeError("Model must use direct torque motors")
        free = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free) != 1:
            raise RuntimeError("Expected one floating base")
        self.b = int(m.jnt_qposadr[free[0]])
        self.body = int(m.jnt_bodyid[free[0]])
        self.fi = np.array([obj(mujoco.mjtObj.mjOBJ_GEOM, n) for n in LEGS])
        self.fb = m.geom_bodyid[self.fi]
        self.floor = obj(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.lookup = {int(g): i for i,g in enumerate(self.fi)}
        self.ql = np.where(m.jnt_limited[joints], m.jnt_range[joints,0], -np.inf)
        self.qu = np.where(m.jnt_limited[joints], m.jnt_range[joints,1], np.inf)
        self.tl = np.maximum(np.where(m.actuator_ctrllimited[a], m.actuator_ctrlrange[a,0], -np.inf),
                             np.where(m.actuator_forcelimited[a], m.actuator_forcerange[a,0], -np.inf))
        self.tu = np.minimum(np.where(m.actuator_ctrllimited[a], m.actuator_ctrlrange[a,1], np.inf),
                             np.where(m.actuator_forcelimited[a], m.actuator_forcerange[a,1], np.inf))
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key >= 0:
            mujoco.mj_resetDataKeyframe(m, d, key)
        else:
            mujoco.mj_resetData(m, d)
            d.qpos[self.b:self.b+7] = [0,0,STAND,1,0,0,0]
            d.qpos[self.qi] = np.tile([0,.9,-1.8], 4)
        d.qvel[:] = 0
        d.ctrl[:] = 0
        mujoco.mj_forward(m, d)
        self.home = d.qpos.copy()
        self.xy = self.base()[:2]
        self.yaw = self.angles()[2]
        self.anchors = self.feet()
        self.weight = m.body_subtreemass[self.body] * 9.81

    def base(self):
        return self.d.qpos[self.b:self.b+3].copy()

    def angles(self):
        return euler(self.d.qpos[self.b+3:self.b+7])

    def feet(self):
        return self.d.geom_xpos[self.fi].copy()

    def solve_ik(self, h, roll, pitch, yaw, xy, target, q):
        m, d = self.m, self.ik
        d.qpos[:] = self.home
        d.qvel[:] = 0
        d.qpos[self.b:self.b+3] = [*xy, h]
        d.qpos[self.b+3:self.b+7] = quat(roll, pitch, yaw)
        q = np.clip(q.copy(), self.ql, self.qu)
        jp, jr = np.zeros((3,m.nv)), np.zeros((3,m.nv))
        for it in range(51):
            d.qpos[self.qi] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            feet = d.geom_xpos[self.fi]
            err = target-feet
            residual = float(np.max(np.linalg.norm(err, axis=1)))
            if residual <= 0.0001:
                return q, True, residual, it
            if it == 50:
                break
            J = np.zeros((12,12))
            for i in range(4):
                mujoco.mj_jac(m,d,jp,jr,feet[i],int(self.fb[i]))
                J[3*i:3*i+3] = jp[:,self.vi]
            dq = J.T @ np.linalg.solve(J@J.T + 0.015**2*np.eye(12), err.ravel())
            q = np.clip(q+np.clip(dq,-.15,.15), self.ql,self.qu)
        return q, False, residual, 50

    def crouch(self):
        q, ok, error, _ = self.solve_ik(CROUCH,0,0,self.yaw,self.xy,
                                        self.anchors,self.home[self.qi])
        if not ok:
            raise RuntimeError(f"Crouch IK failed: {1000*error:.3f} mm")
        mujoco.mj_resetData(self.m,self.d)
        self.d.qpos[:] = self.home
        self.d.qpos[self.b+2] = CROUCH
        self.d.qpos[self.qi] = q
        mujoco.mj_forward(self.m,self.d)
        return q

    def contacts(self):
        grf = np.zeros((4,3))
        wrench = np.zeros(6)
        other = False
        friction = np.full(4, np.nan)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.efc_address < 0:
                continue
            a,b = int(c.geom1),int(c.geom2)
            if a == self.floor and b in self.lookup:
                j,sign = self.lookup[b],1
            elif b == self.floor and a in self.lookup:
                j,sign = self.lookup[a],-1
            else:
                other |= a == self.floor or b == self.floor
                continue
            mujoco.mj_contactForce(self.m,self.d,i,wrench)
            grf[j] += sign*np.asarray(c.frame).reshape(3,3).T@wrench[:3]
            if wrench[0]>CONTACT_N and c.friction[0]>0 and c.friction[1]>0:
                ratio=np.linalg.norm(wrench[1:3]/(wrench[0]*c.friction[:2]))
                friction[j]=np.nanmax([friction[j],ratio])
        return grf, other, friction

# ============================================================
# NEW: SRBM and centroidal dynamics observer (no control input)
# ============================================================
AXES = ("x","y","z")
INERTIA_KEYS = ("xx","xy","xz","yy","yz","zz")

def parallel_axis(mass, offset):
    return mass*((offset@offset)*np.eye(3)-np.outer(offset,offset))

def rigid_alpha(inertia, omega, moment):
    return np.linalg.solve(inertia, moment-np.cross(omega,inertia@omega))

def vector_fields(name,value):
    return {f"{name}_{axis}":float(value[i]) for i,axis in enumerate(AXES)}

def tensor_fields(name,value):
    ij=((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))
    return {f"{name}_{key}":float(value[i,j]) for key,(i,j) in zip(INERTIA_KEYS,ij)}

class SRBM:
    """World-frame centroidal wrench and frozen-body-frame inertia."""
    def __init__(self,robot):
        self.r=robot
        m=robot.m
        ids=[]
        for i in range(1,m.nbody):
            parent=i
            while parent!=0 and parent!=robot.body:
                parent=int(m.body_parentid[parent])
            if parent==robot.body:
                ids.append(i)
        self.ids=np.asarray(ids,dtype=int)
        self.member=set(ids)
        self.mass=float(np.sum(m.body_mass[self.ids]))
        if self.mass<=0: raise RuntimeError("Invalid robot mass")
        self.I0=None
        self.rows=[]

    def inertia(self,com):
        m,d=self.r.m,self.r.d
        I=np.zeros((3,3))
        for i in self.ids:
            R=d.ximat[i].reshape(3,3)
            I+=R@np.diag(m.body_inertia[i])@R.T
            I+=parallel_axis(m.body_mass[i],d.xipos[i]-com)
        return (I+I.T)*.5

    def external_wrench(self,com):
        m,d=self.r.m,self.r.d
        fc=np.zeros(3); mc=np.zeros(3)
        fp=np.zeros(3); mp=np.zeros(3)
        # All external contacts, including nonfoot contacts.
        # Internal self-contacts cancel in the whole-robot balance.
        w=np.zeros(6)
        for k in range(d.ncon):
            c=d.contact[k]
            if c.efc_address<0: continue
            b1=int(m.geom_bodyid[c.geom1])
            b2=int(m.geom_bodyid[c.geom2])
            if (b1 in self.member)==(b2 in self.member): continue
            sign=1. if b2 in self.member else -1.
            mujoco.mj_contactForce(m,d,k,w)
            R=np.asarray(c.frame).reshape(3,3).T
            F=sign*R@w[:3]
            M=sign*R@w[3:]
            fc+=F
            mc+=np.cross(np.asarray(c.pos)-com,F)+M
        # MuJoCo xfrc_applied contains world force, then torque at body CoM.
        for i in self.ids:
            F=d.xfrc_applied[i,:3]
            fp+=F
            mp+=d.xfrc_applied[i,3:]+np.cross(d.xipos[i]-com,F)
        return fc,mc,fp,mp

    def sample(self,t,phase,contacts):
        m,d=self.r.m,self.r.d
        mujoco.mj_subtreeVel(m,d)
        c=d.subtree_com[self.r.body].copy()
        v=d.subtree_linvel[self.r.body].copy()
        H=d.subtree_angmom[self.r.body].copy()
        R=d.xmat[self.r.body].reshape(3,3).copy()
        I=self.inertia(c)
        if self.I0 is None:
            self.I0=R.T@I@R
            if np.min(np.linalg.eigvalsh(self.I0))<=0:
                raise RuntimeError("Inertia is not positive definite")
        Ir=R@self.I0@R.T
        spatial=np.zeros(6)
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,
                                 self.r.body,spatial,0)
        omega=spatial[:3]
        Fg=self.mass*m.opt.gravity
        Fc,Mc,Fp,Mp=self.external_wrench(c)
        F=Fc+Fp+Fg
        M=Mc+Mp
        a=F/self.mass
        alpha=rigid_alpha(Ir,omega,M)
        Hrigid=Ir@omega
        row=dict(time=t,phase=phase,contacts=int(contacts),mass_kg=self.mass,
                 body_height_m=float(self.r.base()[2]),
                 inertia_relative_error=float(np.linalg.norm(I-Ir)/np.linalg.norm(Ir)))
        for name,value in (("com",c),("velocity",v),("omega",omega),("H_actual",H),
            ("H_rigid",Hrigid),("H_relative",H-Hrigid),("force_contact",Fc),
            ("force_push",Fp),("force_gravity",Fg),("force_net",F),
            ("moment_contact",Mc),("moment_push",Mp),("moment_net",M),
            ("acc_pred",a),("alpha_pred",alpha)):
            row.update(vector_fields(name,value))
        row.update(tensor_fields("I_actual",I))
        row.update(tensor_fields("I_rigid",Ir))
        self.rows.append(row)

    def finish(self,folder):
        rows=self.rows
        if len(rows)<3:
            write_csv(folder/"srbm_history.csv",rows)
            return dict(srbm_samples=len(rows))
        t=np.array([r["time"] for r in rows])
        vec=lambda name: np.array([[r[f"{name}_{a}"] for a in AXES] for r in rows])
        # 100 Hz central differences; endpoints are excluded from metrics.
        measured=np.gradient(vec("velocity"),t,axis=0,edge_order=2)
        alpha_measured=np.gradient(vec("omega"),t,axis=0,edge_order=2)
        Hdot=np.gradient(vec("H_actual"),t,axis=0,edge_order=2)
        acceleration_error=vec("acc_pred")-measured
        alpha_error=vec("alpha_pred")-alpha_measured
        moment_error=vec("moment_net")-Hdot
        force_error=self.mass*acceleration_error
        for i,row in enumerate(rows):
            for name,value in (("acc_measured",measured[i]),
                ("alpha_measured",alpha_measured[i]),("Hdot",Hdot[i]),
                ("acc_error",acceleration_error[i]),("alpha_error",alpha_error[i]),
                ("force_measured",self.mass*measured[i]),("force_error",force_error[i]),("moment_error",moment_error[i])):
                row.update(vector_fields(name,value))
        # Only compare active gait or standing hold; exclude transition endpoints.
        phase=np.array([r["phase"] for r in rows])
        mask=np.isin(phase,ACTIVE+("hold",))
        mask[0]=mask[-1]=False
        mask[1:] &= (phase[1:]==phase[:-1])
        mask[:-1] &= (phase[:-1]==phase[1:])
        def rms(v,sel):
            return float(np.sqrt(np.mean(np.sum(v[sel]**2,axis=1)))) if np.any(sel) else np.nan
        def statistics(sel):
            return dict(samples=int(sel.sum()),mass_kg=self.mass,
                linear_acc_rmse_m_s2=rms(acceleration_error,sel),
                force_balance_rmse_N=rms(force_error,sel),
                angular_momentum_balance_rmse_Nm=rms(moment_error,sel),
                rigid_angular_acc_rmse_rad_s2=rms(alpha_error,sel),
                rigid_angular_momentum_rmse_kg_m2_s=rms(vec("H_relative"),sel),
                inertia_relative_rms=float(np.sqrt(np.mean(np.array(
                    [r["inertia_relative_error"] for r in rows])[sel]**2))) if np.any(sel) else np.nan)
        result=statistics(mask)
        phases=[dict(phase=p,**statistics(mask&(phase==p))) for p in dict.fromkeys(phase)]
        write_csv(folder/"srbm_history.csv",rows)
        write_csv(folder/"srbm_metrics.csv",[result])
        write_csv(folder/"srbm_phase_metrics.csv",phases)
        keys=[dict(component=k,value_kg_m2=v) for k,v in tensor_fields("I0",self.I0).items()]
        write_csv(folder/"srbm_frozen_inertia.csv",keys)
        for filename,actual,pred,unit in (
            ("22_SRBM_Linear_Acceleration","acc_measured","acc_pred","m/s²"),
            ("23_SRBM_Angular_Acceleration","alpha_measured","alpha_pred","rad/s²"),
            ("24_Centroidal_Moment_Balance","Hdot","moment_net","Nm"),
            ("25_Angular_Momentum","H_actual","H_rigid","kg m²/s"),
            ("26_Force_Balance","force_measured","force_net","N")):
            fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True)
            for i,ax in enumerate(axs):
                ax.plot(t,vec(actual)[:,i],label=actual)
                ax.plot(t,vec(pred)[:,i],"--",label=pred)
                ax.set_ylabel(f"{AXES[i]} ({unit})")
                ax.grid(alpha=.2)
            axs[0].legend(loc="upper right")
            axs[-1].set_xlabel("Time (s)")
            save_fig(fig,folder,filename)
        fig,ax=plt.subplots(figsize=(10,4))
        ax.plot(t,[r["inertia_relative_error"] for r in rows])
        ax.set(xlabel="Time (s)",ylabel="Relative inertia difference")
        ax.grid(alpha=.2)
        save_fig(fig,folder,"27_Inertia_Error")
        fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True)
        for i,ax in enumerate(axs):
            for key in ("force_contact","force_push","force_gravity","force_net"):
                ax.plot(t,vec(key)[:,i],label=key)
            ax.set_ylabel(f"{AXES[i]} (N)")
            ax.grid(alpha=.2)
        axs[0].legend(loc="upper right",ncol=2)
        axs[-1].set_xlabel("Time (s)")
        save_fig(fig,folder,"28_External_Forces")
        return {"srbm_"+k:v for k,v in result.items()}


# 4. Experiment FSM and controller
def run(group,folder):
    folder.mkdir(parents=True,exist_ok=True)
    stride,shift_s,swing_s,ramp=GROUPS[group]
    length=stride/1000
    r=Go2()
    observer=SRBM(r)
    m,d=r.m,r.d
    rng=np.random.default_rng(SEED)
    qprev=r.crouch()
    qstart,qend=qprev.copy(),qprev.copy()
    qf,vf=d.qpos[r.qi].copy(),d.qvel[r.vi].copy()
    anchors=r.anchors.copy()
    xy=r.xy.copy()
    yaw0=r.yaw
    forward=np.array([np.cos(yaw0),np.sin(yaw0)])
    lateral=np.array([-forward[1],forward[0]])
    origin=com0=fixed=None
    planned=np.zeros(2)
    xystart,xygoal=xy.copy(),xy.copy()
    com_start=com_goal=np.zeros(2)
    comp=np.zeros((4,2))
    integral,prev_tau=np.zeros(5),np.zeros(12)
    jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
    old_feet=r.feet()
    old_com=d.subtree_com[r.body,:2].copy()
    foot_vel=np.zeros((4,3))
    com_vel=np.zeros(2)
    prev_contact=np.zeros(4,dtype=bool)
    slip=np.zeros(4)
    phase,entered,index="initialize",0.,0
    total=0 if group=="S" else 2*CYCLES
    rows,attempts,steps,cycles=[],[],[],[]
    reason=""
    gate=lost=both_air=0.
    air,lift,unload_z=np.zeros(2),np.zeros(2),np.zeros(2)
    start=swing_start=landing=nominal=None
    threshold=UNLOAD_FRAC*r.weight/4
    t=0.
    failures=consecutive=low_support=other_touch=0
    counts=np.zeros(5,dtype=int)
    peak_rate=energy=positive_work=0.
    error_sum=np.zeros(2)
    error_n=0
    sync_mismatch=0.
    line_peak=0.
    line_abs=np.nan
    contact=np.zeros(4,dtype=bool)
    grf=np.zeros((4,3))
    attempt_open=False
    unload_time=0.
    unload_force=np.full(2,np.nan)
    walk_end=None

    def enter(name):
        nonlocal phase,entered,gate
        phase,entered,gate=name,t,0.
        print(f"{t:7.3f}s {name:11s} pair={index+1}",flush=True)

    def prepare(body,com,feet):
        nonlocal xystart,xygoal,com_start,com_goal,planned
        nonlocal nominal,landing,start,air,lift,unload_z,both_air,lost
        nonlocal error_sum,error_n,sync_mismatch,line_peak,attempt_open,unload_time,unload_force
        pair=PAIRS[index%2]
        support=PAIRS[1-index%2]
        a,b=feet[support,:2]
        # Move toward the next supporting diagonal, not a triangle.
        center=com0+((index+.5)/2)*length*forward
        planned=segment_projection(center,a,b,.15)
        com_start=planned.copy()
        # Forward reference advances along the supporting diagonal.
        com_goal=segment_projection(com0+((index+1)/2)*length*forward,a,b,.15)
        xystart=xy.copy()
        xygoal=body[:2]+planned-com
        nominal=foothold(fixed,pair,index,length,forward)
        landing=nominal.copy()
        landing[:,:2]-=comp[pair]
        start=None
        air,lift,unload_z=np.zeros(2),np.zeros(2),np.zeros(2)
        both_air=lost=sync_mismatch=line_peak=0.
        error_sum=np.zeros(2)
        error_n=0
        unload_time=0.
        unload_force=np.full(2,np.nan)
        attempt_open=True
        enter("shift")

    def attempt(status):
        pair=PAIRS[index%2]
        return dict(half_cycle=index+1,cycle=index//2+1,
            pair="+".join(LEGS[i] for i in pair),phase=phase,status=status,
            time=t,reason=reason,both_air_s=both_air,
            min_lift_mm=1000*min(lift),support_line_error_mm=1000*line_peak,
            force_1_N=grf[pair[0],2],force_2_N=grf[pair[1],2],
            unload_time_s=unload_time,unload_force_1_N=unload_force[0],unload_force_2_N=unload_force[1],
            support_contacts=int(contact[PAIRS[1-index%2]].sum()))

    if group in VIEWER_GROUPS:
        from mujoco import viewer
        context=viewer.launch_passive(m,d)
    else:
        context=nullcontext(None)

    try:
        with context as vis:
            if vis is not None:
                with vis.lock():
                    vis.cam.type=mujoco.mjtCamera.mjCAMERA_TRACKING
                    vis.cam.trackbodyid=r.body
                    vis.cam.distance,vis.cam.azimuth,vis.cam.elevation=1.6,135,-20
                vis.sync()
            wall=time.perf_counter()
            for k in range(int((16+total*(shift_s+swing_s+6))/DT)):
                t=k*DT
                if vis is not None and not vis.is_running():
                    reason="Viewer closed by user"; break
                body,angles,feet=r.base(),r.angles(),r.feet()
                com=d.subtree_com[r.body,:2].copy()
                grf,other,friction=r.contacts()
                contact=grf[:,2]>CONTACT_N
                pair=PAIRS[index%2]
                support=PAIRS[1-index%2]
                a,b=feet[support,:2]
                e,u=line_metrics(com,a,b)
                line_abs=abs(e)
                elapsed=t-entered
                h=CROUCH+(STAND-CROUCH)*smooth((t-3)/4)
                target=anchors.copy()
                delta=feet-old_feet
                foot_vel+=.17*(delta/DT-foot_vel)
                com_vel+=.12*((com-old_com)/DT-com_vel)
                # LIPM capture-point proxy, diagnostic only (not a stability proof).
                cp=com+com_vel/np.sqrt(9.81/max(body[2],.10))
                cp_e,cp_u=line_metrics(cp,a,b)
                if (not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel))
                    or body[2]<.12 or max(abs(angles[:2]))>np.deg2rad(35)):
                    reason="Fall or invalid state"; break
                if k%N==0 and t>=9 and phase!="initialize":
                    observer.sample(t,phase,contact.sum())

                if phase in ACTIVE+("hold",):
                    counts[int(contact.sum())]+=1
                    low_support+=int(contact.sum()<2)
                    other_touch+=int(other)
                    mask=contact&prev_contact
                    if phase in ("unload","swing","landing"): mask[pair]=False
                    slip[mask]+=np.linalg.norm(delta[mask,:2],axis=1)
                    power=d.qfrc_actuator[r.vi]*d.qvel[r.vi]
                    energy+=float(np.sum(abs(power)))*DT
                    positive_work+=float(np.sum(np.maximum(power,0)))*DT
                old_feet,old_com,prev_contact=feet.copy(),com.copy(),contact.copy()

                if phase=="initialize" and t>=9:
                    if not np.all(contact): reason="Initial contact failed"; break
                    origin,com0,fixed=body.copy(),com.copy(),feet.copy()
                    anchors=fixed.copy()
                    yaw0=angles[2]
                    forward=np.array([np.cos(yaw0),np.sin(yaw0)])
                    lateral=np.array([-forward[1],forward[0]])
                    target=anchors.copy()
                    if group=="S": enter("hold")
                    else: prepare(body,com,feet)

                elif phase=="hold":
                    gate=gate+DT if np.all(contact) else 0.
                    if elapsed>=STAND_HOLD_S:
                        if gate<.25: reason="Standing contact failed"
                        break

                elif phase=="shift":
                    xy=xystart+(xygoal-xystart)*smooth(elapsed/shift_s)
                    if elapsed>=shift_s: enter("verify")

                elif phase=="verify":
                    valid=np.all(contact) and line_abs<=.025 and .10<=u<=.90
                    gate=gate+DT if valid else 0.
                    if gate>=.10:
                        start=feet[pair].copy()
                        target[pair]=start
                        enter("unload")
                    elif elapsed>1.5: reason="Diagonal alignment timeout"; break

                elif phase=="unload":
                    valid=np.all(contact[support])
                    unload_z=np.maximum(unload_z,.010*smooth(elapsed/ramp))
                    excess=np.maximum(grf[pair,2]-threshold,0.)
                    if valid and elapsed>=ramp:
                        unload_z=np.minimum(UNLOAD_Z_MAX,
                            unload_z+np.where(excess>0,np.minimum(.035,.003+.003*excess),0.)*DT)
                    target[pair]=start
                    target[pair,2]+=unload_z
                    gate=gate+DT if valid and np.all(grf[pair,2]<=threshold) else 0.
                    lost=0. if valid else lost+DT
                    if lost>SUPPORT_LOSS_MAX: reason="Diagonal support lost in unload"; break
                    unload_time=elapsed
                    unload_force=grf[pair,2].copy()
                    if elapsed>=ramp and gate>=.035:
                        swing_start=target[pair].copy()
                        enter("swing")
                    elif elapsed>UNLOAD_TIMEOUT: reason="Pair unloading timeout"; break

                elif phase=="swing":
                    u_s=float(np.clip(elapsed/swing_s,0,1))
                    target[pair]=np.array([swing(swing_start[j],landing[j],u_s) for j in range(2)])
                    planned=com_start+(com_goal-com_start)*smooth(u_s)
                    xy=xygoal+(planned-com_start)
                    air+=DT*(~contact[pair])
                    both_air+=DT*int(not np.any(contact[pair]))
                    sync_mismatch+=DT*int(contact[pair[0]]!=contact[pair[1]])
                    lift=np.maximum(lift,feet[pair,2]-start[:,2])
                    error_sum+=np.sum((feet[pair]-target[pair])**2,axis=1)
                    error_n+=1
                    line_peak=max(line_peak,line_abs) if np.isfinite(line_abs) else np.inf
                    lost=0. if np.all(contact[support]) else lost+DT
                    if lost>SUPPORT_LOSS_MAX: reason="Diagonal support lost in swing"; break
                    if elapsed>=swing_s: enter("landing")

                elif phase=="landing":
                    target[pair]=landing
                    gate=gate+DT if np.all(contact) else 0.
                    if gate>=.15:
                        if both_air<.050 or min(lift)<.010 or min(air)<.080:
                            reason="Insufficient simultaneous diagonal lift"; break
                        actual=feet[pair,:2]
                        err=actual-nominal[:,:2]
                        for j,leg in enumerate(pair):
                            steps.append(dict(half_cycle=index+1,cycle=index//2+1,leg=LEGS[leg],
                                actual_lift_mm=1000*lift[j],airborne_s=air[j],
                                actual_foot_forward_mm=1000*((actual[j]-start[j,:2])@forward),
                                rmse_mm=1000*np.sqrt(error_sum[j]/max(1,error_n)),
                                nominal_error_mm=1000*np.linalg.norm(err[j]),
                                landing_error_mm=1000*np.linalg.norm(actual[j]-landing[j,:2]),
                                unload_z_mm=1000*unload_z[j],unload_time_s=unload_time,
                                unload_force_N=unload_force[j],both_air_s=both_air,
                                sync_mismatch_s=sync_mismatch,line_peak_mm=1000*line_peak))
                            comp[leg]=limit(comp[leg]+.35*err[j],.008)
                        attempts.append(attempt("completed"))
                        attempt_open=False
                        anchors[pair]=landing
                        target=anchors.copy()
                        index+=1
                        if index%2==0:
                            rel=body[:2]-origin[:2]
                            cycles.append(dict(cycle=index//2,time=t,
                                expected_forward_mm=1000*(index//2)*length,
                                actual_forward_mm=1000*(rel@forward),
                                lateral_mm=1000*(rel@lateral),
                                yaw_deg=np.degrees(wrap(angles[2]-yaw0))))
                            for name,data in (("steps",steps),("cycles",cycles),("attempts",attempts)):
                                write_csv(folder/f"{name}.csv",data)
                        if index==total:
                            walk_end=t
                            xystart=xy.copy()
                            # Actual support centroid, safe return after all legs land.
                            xygoal=body[:2]+feet[:,:2].mean(axis=0)-com
                            enter("final")
                        else: prepare(body,com,feet)
                    elif elapsed>1.: reason="Pair landing timeout"; break

                elif phase=="final":
                    xy=xystart+(xygoal-xystart)*smooth(elapsed/2)
                    gate=gate+DT if elapsed>=2 and np.all(contact) else 0.
                    if elapsed>=3:
                        if gate<.25: reason="Final contact failed"
                        break

                # Body PI and DLS IK at 100 Hz.
                residual,iterations=np.nan,-1
                if k%N==0:
                    correction=np.zeros(2)
                    if ENABLE_LINE_FEEDBACK and phase in ("verify","unload","swing","landing"):
                        correction=limit(.45*(planned-com)-.04*com_vel,.018)
                    xyref=xy+correction
                    yaw_ref=yaw0+np.clip(.65*wrap(yaw0-angles[2]),-.08,.08)
                    err=np.r_[h-body[2],-angles[:2],xyref-body[:2]]
                    integral=np.clip(integral+err*BODY_DT,-ILIM,ILIM)
                    corr=np.clip(BODY_KP*err+BODY_KI*integral,-CLIM,CLIM)
                    qnew,ok,residual,iterations=r.solve_ik(
                        np.clip(h+corr[0],.14,.34),corr[1],corr[2],
                        yaw_ref,xyref+corr[3:],target,qprev)
                    if not ok:
                        failures+=1
                        consecutive+=1
                        qnew=qprev.copy()
                    else: consecutive=0
                    if consecutive>=20: reason="Repeated IK failure"; break
                    qstart,qend,qprev=qprev.copy(),qnew.copy(),qnew.copy()

                # Joint PD at 1000 Hz.
                qd=qstart+(k%N)/N*(qend-qstart)
                vd=(qend-qstart)/BODY_DT
                qobs=d.qpos[r.qi]+rng.normal(0,NOISE_STD_Q,12) if NOISE_STD_Q else d.qpos[r.qi]
                vobs=d.qvel[r.vi]+rng.normal(0,NOISE_STD_DQ,12) if NOISE_STD_DQ else d.qvel[r.vi]
                qf+=ALPHA*(qobs-qf)
                vf+=ALPHA*(vobs-vf)
                raw=KP*(qd-qf)+KD*(vd-vf)
                if ENABLE_SWING_FEEDBACK and phase=="swing":
                    u_s=np.clip((t-entered)/swing_s,0,1)
                    blend=smooth(u_s/.15)*smooth((1-u_s)/.15)
                    for j,leg in enumerate(pair):
                        sl=slice(3*leg,3*leg+3)
                        mujoco.mj_jac(m,d,jp,jr,feet[leg],int(r.fb[leg]))
                        force=np.clip(1000*(target[leg]-feet[leg]),-15,15)
                        lo,hi=max(0,u_s-DT/swing_s),min(1,u_s+DT/swing_s)
                        vel=(swing(swing_start[j],landing[j],hi)-swing(swing_start[j],landing[j],lo))/max(DT,(hi-lo)*swing_s)
                        force[:2]=limit(1600*(target[leg,:2]-feet[leg,:2])+35*(vel[:2]-foot_vel[leg,:2]),20.)
                        raw[sl]+=blend*(d.qfrc_bias[r.vi[sl]]+np.clip(jp[:,r.vi[sl]].T@force,-5.,5.))
                if ENABLE_STANCE_FEEDBACK and phase in ACTIVE:
                    for leg in range(4):
                        if not contact[leg] or (leg in pair and phase in ("unload","swing","landing")): continue
                        sl=slice(3*leg,3*leg+3)
                        mujoco.mj_jac(m,d,jp,jr,feet[leg],int(r.fb[leg]))
                        f=limit(450*(target[leg,:2]-feet[leg,:2])-12*foot_vel[leg,:2],
                                min(8.,.25*max(grf[leg,2],0.)))
                        raw[sl]+=np.clip(jp[:2,r.vi[sl]].T@f,-2.,2.)
                tau=prev_tau+np.clip(np.clip(raw,r.tl,r.tu)-prev_tau,-RATE*DT,RATE*DT)
                rate=float(np.max(abs(tau-prev_tau))/DT)
                peak_rate=max(peak_rate,rate)
                prev_tau=tau.copy()
                d.ctrl[:]=0
                d.ctrl[r.ai]=tau
                d.xfrc_applied[:]=0
                if PUSH_N and 10.5<=t<10.5+PUSH_DURATION:
                    d.xfrc_applied[r.body,:2]=PUSH_N*lateral

                if k%N==0:
                    rel=body[:2]-origin[:2] if origin is not None else np.full(2,np.nan)
                    row=dict(time=t,phase=phase,half_cycle=min(index+1,total),
                        height=body[2],height_ref=h,forward_mm=1000*(rel@forward),
                        lateral_mm=1000*(rel@lateral),roll_deg=np.degrees(angles[0]),
                        pitch_deg=np.degrees(angles[1]),yaw_deg=np.degrees(wrap(angles[2]-yaw0)),
                        com_x=com[0],com_y=com[1],contacts=int(contact.sum()),
                        support_line_mm=1000*e,capture_line_mm=1000*cp_e,line_u=u,capture_u=cp_u,
                        rate=rate,ik_residual_mm=1000*residual,ik_iterations=iterations,
                        energy_J=energy,positive_work_J=positive_work,nonfoot_contact=int(other),
                        both_air_s=both_air,unload_threshold_N=threshold)
                    for i,n in enumerate(LEGS):
                        row.update({f"z_{n}":feet[i,2],f"zref_{n}":target[i,2],
                            f"x_{n}":feet[i,0],f"y_{n}":feet[i,1],f"xref_{n}":target[i,0],f"yref_{n}":target[i,1],
                            f"contact_{n}":int(contact[i]),f"grf_{n}":grf[i,2],
                            f"grfx_{n}":grf[i,0],f"grfy_{n}":grf[i,1],
                            f"friction_{n}":friction[i],f"slip_{n}_mm":1000*slip[i]})
                    for j,n in enumerate(JOINTS):
                        row.update({f"q_{n}":d.qpos[r.qi[j]],f"qd_{n}":qd[j],
                            f"dq_{n}":d.qvel[r.vi[j]],f"vd_{n}":vd[j],f"tau_{n}":tau[j],
                            f"actual_tau_{n}":d.qfrc_actuator[r.vi[j]]})
                    for j,n in enumerate(("h","roll","pitch","x","y")): row[f"pi_{n}"]=integral[j]
                    rows.append(row)
                mujoco.mj_step(m,d)
                mujoco.mj_forward(m,d)
                if vis is not None and k%20==0:
                    vis.sync()
                    delay=wall+(k+1)*DT/VIEWER_SPEED-time.perf_counter()
                    if delay>0: time.sleep(delay)
            else: reason="Experiment timeout"
    except KeyboardInterrupt: reason="Interrupted by user"

    if attempt_open and reason:
        attempts.append(attempt("interrupted" if reason in ("Interrupted by user","Viewer closed by user") else "failed"))
    success=not reason and index==total
    rel=r.base()[:2]-origin[:2] if origin is not None else np.full(2,np.nan)
    distance=float(rel@forward)
    walk_s=walk_end-9 if walk_end is not None else np.nan
    walk_rows=[x for x in rows if x["phase"] in ACTIVE+("hold",)]
    q_rmse=lambda p,q: np.sqrt(mean([(x[p]-x[q])**2 for x in walk_rows]))
    # Energy and distance use the active gait interval, not the final recentering.
    walk_distance=(cycles[-1]["actual_forward_mm"]/1000 if success and cycles else np.nan)
    summary=dict(group=group,stride_mm=stride,shift_s=shift_s,swing_s=swing_s,
        success=bool(success),reason=reason,failed_phase=phase if reason else "",
        noise_std_q=NOISE_STD_Q,noise_std_dq=NOISE_STD_DQ,push_N=PUSH_N,
        swing_feedback=ENABLE_SWING_FEEDBACK,stance_feedback=ENABLE_STANCE_FEEDBACK,line_feedback=ENABLE_LINE_FEEDBACK,
        pairs_completed=index,steps_completed=2*index,cycles_completed=index//2,
        requested_cycles=total//2,expected_forward_mm=total//2*stride,
        final_forward_mm=1000*distance,final_lateral_mm=1000*(rel@lateral),
        final_yaw_deg=np.degrees(wrap(r.angles()[2]-yaw0)),
        average_speed_mm_s=1000*distance/(t-9) if success and t>9 else np.nan,
        gait_duration_s=walk_s,sim_time_s=t,ik_failures=failures,
        peak_rate_Nm_s=peak_rate,less_than_two_contacts_s=low_support*DT,
        nonfoot_contact_s=other_touch*DT,
        two_contact_pct=100*counts[2]/max(1,counts.sum()),
        three_contact_pct=100*counts[3]/max(1,counts.sum()),
        four_contact_pct=100*counts[4]/max(1,counts.sum()),
        mean_lift_mm=mean([x["actual_lift_mm"] for x in steps]),
        mean_landing_error_mm=mean([x["landing_error_mm"] for x in steps]),
        mean_foot_rmse_mm=mean([x["rmse_mm"] for x in steps]),
        mean_pair_air_s=mean([x["both_air_s"] for x in attempts if x["status"]=="completed"]),
        peak_pair_line_mm=max([x["line_peak_mm"] for x in steps],default=np.nan),
        absolute_joint_work_J=energy,positive_joint_work_J=positive_work,
        mechanical_COT=energy/(r.weight*walk_distance) if stride>0 and walk_distance>.005 else np.nan,
        height_rmse_mm=1000*q_rmse("height","height_ref"),
        peak_roll_pitch_deg=max([max(abs(x["roll_deg"]),abs(x["pitch_deg"])) for x in walk_rows],default=np.nan))
    summary.update(observer.finish(folder))
    joint=[]
    for n in JOINTS:
        joint.append(dict(joint=n,position_rmse_rad=q_rmse("q_"+n,"qd_"+n),
                          velocity_rmse_rad_s=q_rmse("dq_"+n,"vd_"+n),
                          peak_command_Nm=max([abs(x["tau_"+n]) for x in walk_rows],default=np.nan)))
    for name,data in (("summary",[summary]),("steps",steps),("cycles",cycles),
                      ("attempts",attempts),("history",rows),("joint_metrics",joint)):
        write_csv(folder/f"{name}.csv",data)
    print(summary,flush=True)
    plots(folder,rows,cycles)
    return summary

# 5. PDF / PNG output
def plots(folder,rows,cycles):
    if not rows: return
    t=[x["time"] for x in rows]
    series=[
        ("01_Height",["height","height_ref"],"m"),
        ("02_Foot_Z",[f"z_{n}" for n in LEGS]+[f"zref_{n}" for n in LEGS],"m"),
        ("03_Contact",[f"contact_{n}" for n in LEGS],"contact"),
        ("04_Diagonal_Line",["support_line_mm","capture_line_mm"],"mm"),
        ("05_GRF",[f"grf_{n}" for n in LEGS],"N"),
        ("06_Body_Angles",["roll_deg","pitch_deg","yaw_deg"],"deg"),
        ("07_Torque_Rate",["rate"],"Nm/s"),
        ("08_Forward",["forward_mm","lateral_mm"],"mm"),
        ("10_IK_Residual",["ik_residual_mm"],"mm"),
        ("13_Stance_Travel",[f"slip_{n}_mm" for n in LEGS],"mm"),
        ("14_Friction",[f"friction_{n}" for n in LEGS],"ratio"),
        ("15_Horizontal_GRF",[f"grfx_{n}" for n in LEGS]+[f"grfy_{n}" for n in LEGS],"N"),
        ("16_Energy",["energy_J","positive_work_J"],"J"),
        ("20_Body_PI",[f"pi_{n}" for n in ("h","roll","pitch","x","y")],"integral")]
    for name,keys,unit in series:
        fig,ax=plt.subplots(figsize=(10,4))
        for key in keys: ax.plot(t,[x[key] for x in rows],label=key)
        ax.set(xlabel="Time (s)",ylabel=unit)
        ax.grid(alpha=.25)
        ax.legend(loc="upper right",ncol=2)
        save_fig(fig,folder,name)
    fig,ax=plt.subplots()
    ax.plot([x["com_x"] for x in rows],[x["com_y"] for x in rows])
    ax.set(xlabel="World X (m)",ylabel="World Y (m)",aspect="equal")
    save_fig(fig,folder,"09_CoM_XY")
    if cycles:
        fig,ax=plt.subplots()
        for key in ("expected_forward_mm","actual_forward_mm","lateral_mm"):
            ax.plot([x["cycle"] for x in cycles],[x[key] for x in cycles],"o-",label=key)
        ax.set(xlabel="Cycle",ylabel="mm")
        ax.legend(loc="upper left")
        save_fig(fig,folder,"11_Cycle_Progress")
    fig,axes=plt.subplots(2,2,figsize=(9,7))
    for ax,n in zip(axes.ravel(),LEGS):
        ax.plot([x[f"x_{n}"] for x in rows],[x[f"y_{n}"] for x in rows],label="Actual")
        ax.plot([x[f"xref_{n}"] for x in rows],[x[f"yref_{n}"] for x in rows],"--",label="Reference")
        ax.set(title=n,xlabel="X (m)",ylabel="Y (m)",aspect="equal")
        ax.legend(loc="upper right")
    save_fig(fig,folder,"12_Foot_XY")
    for name,a,b,unit in (("17_Joint_Position","q_","qd_","rad"),
                           ("18_Joint_Velocity","dq_","vd_","rad/s"),
                           ("19_Joint_Torque","actual_tau_","tau_","Nm")):
        fig,axes=plt.subplots(4,3,figsize=(12,9),sharex=True)
        for ax,n in zip(axes.ravel(),JOINTS):
            ax.plot(t,[x[a+n] for x in rows],label="Actual")
            ax.plot(t,[x[b+n] for x in rows],"--",label="Reference / Command")
            ax.set(title=n,ylabel=unit)
            ax.grid(alpha=.2)
        axes.ravel()[0].legend(loc="upper right")
        save_fig(fig,folder,name)

def self_test():
    a,b=np.array([0.,0.]),np.array([1.,0.])
    assert np.allclose(segment_projection(np.array([.4,.2]),a,b),[.4,0])
    assert np.allclose(line_metrics(np.array([.4,.2]),a,b),[.2,.4])
    s,e=np.array([0.,0.,.03]),np.array([.04,0.,.02])
    assert np.allclose(swing(s,e,0),s) and np.allclose(swing(s,e,1),e)
    assert np.isclose(swing(s,e,.5)[2],.06)
    assert np.allclose(euler(quat(.1,-.2,.3)),[.1,-.2,.3])
    for i in range(6):
        p=foothold(np.zeros((4,3)),PAIRS[i%2],i,.04,np.array([1.,0.]))
        assert np.allclose(p[:,0],.04*(i//2+1))
    assert set(PAIRS[0]).isdisjoint(PAIRS[1])
    assert np.allclose(parallel_axis(2.,np.array([1.,0.,0.])),np.diag([0.,2.,2.]))
    assert np.allclose(rigid_alpha(np.diag([2.,3.,4.]),np.zeros(3),np.array([2.,6.,8.])),[1.,2.,2.])
    assert np.allclose(rigid_alpha(np.diag([2.,3.,4.]),np.array([1.,1.,0.]),np.array([0.,0.,1.])),0)
    print("Math, pair grouping, trajectory and SRBM tests passed.")

def main():
    self_test()
    if mujoco is None: raise ImportError("Install mujoco in robot_rl")
    if not MODEL_PATH.is_file(): raise FileNotFoundError(f"Set MODEL_PATH: {MODEL_PATH}")
    if CYCLES<1 or VIEWER_SPEED<=0 or not set(RUN_GROUPS)<=set(GROUPS):
        raise ValueError("Invalid settings")
    root=OUTPUT_DIR/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    summaries=[]
    for group in RUN_GROUPS:
        print(f"\n===== Group {group}: {GROUPS[group]} =====",flush=True)
        summaries.append(run(group,root/group))
        write_csv(root/"comparison.csv",summaries)
        if summaries[-1]["reason"]=="Interrupted by user": break
    print("All results:",root,flush=True)

if __name__=="__main__":
    main()
