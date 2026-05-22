"""
╔══════════════════════════════════════════════════════════════════╗
║   Автономит Дрон Симуляц v4  —  drone_simulation_v4.py         ║
║                                                                  ║
║  Шинэ онцлогууд (v4):                                          ║
║    • Виртуал 3D орчин (газар, торон, уур амьсгал)               ║
║    • Газрын гадаргуу (Poly3D хавтгай + Grid)                   ║
║    • Манан/уур амьсгалын effect                                  ║
║    • Барилга / газрын саадууд                                    ║
║    • C++ radar-тай нийцэх RADAR_OUT log файл                   ║
║    • 45° Line+Sphere trace radar (Python орчинд)                ║
╚══════════════════════════════════════════════════════════════════╝
"""

import sys, os, json, time, heapq, random, traceback
import numpy as np

# ── Backend ──────────────────────────────────────────────────────
import matplotlib
def _pick_backend():
    if "MPLBACKEND" in os.environ:
        return os.environ["MPLBACKEND"]
    candidates = (["MacOSX","TkAgg","Qt5Agg","QtAgg"] if sys.platform=="darwin"
                  else ["TkAgg","Qt5Agg","QtAgg","WXAgg","GTK3Agg"]
                  if sys.platform!="win32"
                  else ["TkAgg","Qt5Agg","QtAgg","WXAgg"])
    for b in candidates:
        try:
            matplotlib.use(b)
            import matplotlib.pyplot as _p
            _f = _p.figure(figsize=(1,1)); _p.close(_f)
            return b
        except: pass
    return "Agg"

_BACK = _pick_backend()
matplotlib.use(_BACK)
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D           # noqa
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.lines import Line2D

_INTERACTIVE = _BACK != "Agg"
print(f"  🖥️   Backend: {_BACK}  ({'интерактив' if _INTERACTIVE else 'зураг'})")

# ══════════════════════════════════════════════════════════════════
#  1. ТОХИРГОО
# ══════════════════════════════════════════════════════════════════

CFG = {
    "start"            : [0.0,   0.0,  5.0],
    "goal"             : [100.0, 0.0, 45.0],
    "num_obstacles"    : 6,
    "obs_radius"       : 6.0,
    "area"             : {"x": [10, 90], "y": [-20, 20], "z": [5, 45]},
    "grid_resolution"  : 3.0,
    "max_nodes"        : 120_000,
    "blocked_margin"   : 2.5,
    "max_speed"        : 30.0,
    "dt"               : 0.025,
    "waypoint_thresh"  : 1.2,
    "max_sim_steps"    : 25_000,
    "trail_len"        : 180,
    "anim_interval_ms" : 28,
    "seed"             : 42,
    # Виртуал орчин
    "env_xrange"       : [-10, 110],
    "env_yrange"       : [-30, 30],
    "ground_z"         : 0.0,
    "grid_step"        : 10,
    "radar_log"        : "radar_detections.json",
}

RADAR = {
    "half_angle_deg"   : 45,
    "length"           : 16.0,
    "n_rays"           : 20,
    "n_rings"          : 3,
    "col_clear"        : "#009944",
    "col_detect"       : "#cc2200",
    "ray_alpha"        : 0.45,
    "rim_alpha"        : 0.85,
    "ring_alpha"       : 0.25,
}

THEME = {
    "bg"        : "#ffffff",
    "ax_bg"     : "#f5f7fa",
    "trail"     : "#0066cc",
    "ekf"       : "#cc5500",
    "path_wp"   : "#2255cc",
    "start"     : "#007744",
    "goal"      : "#bb8800",
    "obs_sphere": "#cc1111",
    "obs_box"   : "#aa1144",
    "info_bg"   : "#eef2f8",
    "grid_edge" : "#ccccdd",
    "text"      : "#111122",
    "subtext"   : "#556677",
    "detect"    : "#cc2200",
    "ground"    : "#e8f0e8",
    "grid_line" : "#aaccaa",
    "sky"       : "#ddeeff",
    "building"  : "#8899bb",
}

_EMPTY = np.array([], dtype=float)
def _clr(ln):  ln.set_data_3d(_EMPTY, _EMPTY, _EMPTY)
def _s3(ln, x, y, z):
    ln.set_data_3d(np.asarray(x,float), np.asarray(y,float), np.asarray(z,float))


# ══════════════════════════════════════════════════════════════════
#  2. СААДЫН ТӨРЛҮҮД
# ══════════════════════════════════════════════════════════════════

class SphereObstacle:
    kind = "sphere"
    def __init__(self, center, radius):
        self.center = np.asarray(center, float); self.radius = float(radius)
    def contains(self, pt, m=0.0):
        return np.linalg.norm(np.asarray(pt,float) - self.center) < self.radius + m
    def __repr__(self):
        c = self.center
        return f"Sphere(c=({c[0]:.1f},{c[1]:.1f},{c[2]:.1f}), r={self.radius:.1f})"


class BoxObstacle:
    kind = "box"
    def __init__(self, mn, mx):
        self.min_corner = np.asarray(mn, float)
        self.max_corner = np.asarray(mx, float)
        self.center     = (self.min_corner + self.max_corner) / 2.0
    def contains(self, pt, m=0.0):
        pt = np.asarray(pt, float)
        return bool(np.all(pt >= self.min_corner-m) and np.all(pt <= self.max_corner+m))
    def __repr__(self):
        a, b = self.min_corner, self.max_corner
        return f"Box(min=({a[0]:.1f},{a[1]:.1f},{a[2]:.1f}), max=({b[0]:.1f},{b[1]:.1f},{b[2]:.1f}))"


class BuildingObstacle:
    kind = "building"
    def __init__(self, x, y, width, depth, height):
        self.min_corner = np.array([x - width/2, y - depth/2, 0.0])
        self.max_corner = np.array([x + width/2, y + depth/2, height])
        self.center     = (self.min_corner + self.max_corner) / 2.0
        self.height     = height
    def contains(self, pt, m=0.0):
        pt = np.asarray(pt, float)
        return bool(np.all(pt >= self.min_corner-m) and np.all(pt <= self.max_corner+m))
    def __repr__(self):
        c = self.center
        return f"Building(c=({c[0]:.1f},{c[1]:.1f}), h={self.height:.1f})"


# ══════════════════════════════════════════════════════════════════
#  3. СААД + БАРИЛГА ҮҮСГЭГЧ
# ══════════════════════════════════════════════════════════════════

def generate_obstacles(cfg, seed=42):
    rng   = random.Random(seed)
    axx   = cfg["area"]["x"]; ay = cfg["area"]["y"]; az = cfg["area"]["z"]
    r     = cfg["obs_radius"]
    start = np.array(cfg["start"]); goal = np.array(cfg["goal"])
    obs   = []

    def too_close(pt):
        return any(np.linalg.norm(pt - o.center) < r * 2.2 for o in obs)

    att = 0
    while len(obs) < cfg["num_obstacles"] and att < 800:
        att += 1
        pt = np.array([rng.uniform(*axx), rng.uniform(*ay), rng.uniform(*az)])
        if np.linalg.norm(pt - start) < r * 3.5: continue
        if np.linalg.norm(pt - goal)  < r * 3.5: continue
        if too_close(pt): continue
        if rng.random() < 0.55:
            sx, sy, sz = rng.uniform(4,10), rng.uniform(4,10), rng.uniform(3,6)
            obs.append(BoxObstacle(pt-[sx,sy,sz], pt+[sx,sy,sz]))
        else:
            obs.append(SphereObstacle(pt, rng.uniform(4,7)))
    return obs


def generate_buildings(cfg, seed=42):
    rng   = random.Random(seed + 100)
    xr    = cfg["env_xrange"]; yr = cfg["env_yrange"]
    blds  = []
    for _ in range(8):
        x = rng.uniform(xr[0]+5, xr[1]-5)
        y = rng.uniform(yr[0]+5, yr[1]-5)
        w = rng.uniform(4, 9); d = rng.uniform(4, 9)
        h = rng.uniform(8, 25)
        blds.append(BuildingObstacle(x, y, w, d, h))
    return blds


# ══════════════════════════════════════════════════════════════════
#  ▼▼▼  НЭМЭЛТ: HTML-ийн seededRng + generateObstacles  ▼▼▼
#  Эх код өөрчлөгдөөгүй — зөвхөн доорх хоёр функц нэмэгдсэн.
#  HTML файлын JavaScript кодтой яг ижил LCG алгоритм ашиглана
#  тул ижил seed өгөхөд HTML болон Python-д ижил саад гарна.
# ══════════════════════════════════════════════════════════════════

class _SeededRng:
    """
    HTML-ийн seededRng()-тай яг ижил LCG (Linear Congruential Generator).

    JavaScript хувилбар:
        function seededRng(seed) {
            let s = seed >>> 0;
            return () => {
                s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
                return s / 4294967296;
            };
        }

    Томьёо:  s = (s * 1664525 + 1013904223) mod 2^32
    Буцаах:  [0.0, 1.0) хооронд float
    """
    _MOD  = 0x1_0000_0000      # 2^32
    _MULT = 1_664_525
    _INC  = 1_013_904_223

    def __init__(self, seed: int):
        self._s = int(seed) & 0xFFFF_FFFF    # unsigned 32-bit

    def __call__(self) -> float:
        self._s = (self._s * self._MULT + self._INC) & 0xFFFF_FFFF
        return self._s / self._MOD

    def uniform(self, lo: float, hi: float) -> float:
        """[lo, hi) хязгаарт тасралтгүй тоо."""
        return lo + self() * (hi - lo)

    def choice_lt(self, threshold: float) -> bool:
        """rng() < threshold шалгалт."""
        return self() < threshold


def generate_obstacles_html(cfg, seed: int):
    """
    HTML-ийн generateObstacles(seed) функцийн Python хувилбар.
    Яг ижил дараалал, яг ижил шалгалтуудтай тул:
        Python generate_obstacles_html(cfg, 42)
        == JavaScript generateObstacles(42)

    ┌─────────────────────────────────────────────────────┐
    │  HTML JS кодын Python орчуулга (мөр бүр тайлбартай)│
    └─────────────────────────────────────────────────────┘
    """
    rng   = _SeededRng(seed)                          # JS: const rng = seededRng(seed)
    ax    = cfg["area"]["x"]                          # JS: const { x: ax, y: ay, z: az } = CFG.area
    ay    = cfg["area"]["y"]
    az    = cfg["area"]["z"]
    r     = cfg["obs_radius"]                         # JS: const r = CFG.obsRadius
    start = np.array(cfg["start"])
    goal  = np.array(cfg["goal"])
    obs   = []                                        # JS: obstacles = []
    attempts = 0                                      # JS: let attempts = 0

    while len(obs) < cfg["num_obstacles"] and attempts < 600:   # JS: while(obstacles.length < CFG.numObs && attempts < 600)
        attempts += 1                                            # JS: attempts++

        # Санамсаргүй байрлал — JS: const pt = [ax[0]+rng()*(ax[1]-ax[0]), ...]
        pt = np.array([
            rng.uniform(ax[0], ax[1]),
            rng.uniform(ay[0], ay[1]),
            rng.uniform(az[0], az[1]),
        ])

        # Эхлэл / зорилгоос хол эсэх — JS: const ds = Math.hypot(...); if (ds < r*3.5...) continue
        ds = np.linalg.norm(pt - start)
        dg = np.linalg.norm(pt - goal)
        if ds < r * 3.5 or dg < r * 3.5:
            continue

        # Бусад саадаас хол эсэх — JS: for(const o of obstacles) { ... if(d < r*2.2) ... }
        too_close = False
        for o in obs:
            if np.linalg.norm(pt - o.center) < r * 2.2:
                too_close = True
                break
        if too_close:
            continue

        # 55% хайрцаг, 45% бөмбөрцөг — JS: if(rng() < 0.55) { box } else { sphere }
        if rng.choice_lt(0.55):
            # JS: const sx = 4 + rng()*9, sy = 4 + rng()*9, sz = 3 + rng()*5
            sx = 4.0 + rng() * 9.0
            sy = 4.0 + rng() * 9.0
            sz = 3.0 + rng() * 5.0
            obs.append(BoxObstacle(pt - [sx, sy, sz], pt + [sx, sy, sz]))
        else:
            # JS: obs = { type:'sphere', center: pt, radius: 4 + rng()*5 }
            radius = 4.0 + rng() * 5.0
            obs.append(SphereObstacle(pt, radius))

    return obs


# ══════════════════════════════════════════════════════════════════
#  ▲▲▲  НЭМЭЛТ ДУУСАВ  ▲▲▲
# ══════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════
#  4. A* ЗАМНАЛ
# ══════════════════════════════════════════════════════════════════

_DIRS = np.array([
    [1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],
    [1,1,0],[-1,1,0],[1,-1,0],[-1,-1,0],
    [0,1,1],[0,-1,1],[0,1,-1],[0,-1,-1],
], float)

class AStarPlanner3D:
    def __init__(self, res=3.0): self.res = float(res)
    def _key(self, p): return tuple(np.round(p/self.res).astype(int))
    def _blocked(self, pt, obs, mg):
        for o in obs:
            if isinstance(o, SphereObstacle):
                if np.linalg.norm(pt - o.center) < o.radius + mg: return True
            else:
                if np.all(pt >= o.min_corner-mg) and np.all(pt <= o.max_corner+mg): return True
        return False

    def find_path(self, start, goal, obs, max_n=None):
        max_n = max_n or CFG["max_nodes"]; mg = CFG["blocked_margin"]
        s = np.array(start,float); g = np.array(goal,float)
        if self._blocked(s, obs, mg): mg = 0.5
        sk = self._key(s); gk = self._key(g)
        heap = [(0.,0.,sk,s)]; gs = {sk:0.}; cf = {}; cl = set(); n = 0
        while heap:
            f, c, ck, cp = heapq.heappop(heap)
            if ck in cl: continue
            cl.add(ck); n += 1
            if n > max_n: return []
            if np.linalg.norm(cp-g) <= self.res*1.8:
                cf[gk]=(ck,cp); return self._recon(cf,sk,gk,g)
            for d in _DIRS:
                nb=cp+d*self.res; nbk=self._key(nb)
                if nbk in cl or self._blocked(nb,obs,mg): continue
                ng=c+np.linalg.norm(d)*self.res
                if ng < gs.get(nbk,1e18):
                    gs[nbk]=ng; cf[nbk]=(ck,cp)
                    heapq.heappush(heap,(ng+np.linalg.norm(nb-g),ng,nbk,nb))
        return []

    def _recon(self, cf, sk, gk, goal):
        path=[goal]; cur=gk
        while cur in cf:
            pk,pp=cf[cur]; path.append(pp)
            if pk==cur: break
            cur=pk
        path.reverse(); return path


# ══════════════════════════════════════════════════════════════════
#  5. EKF
# ══════════════════════════════════════════════════════════════════

class EKF:
    def __init__(self):
        self.x=np.zeros(6); self.P=np.eye(6)*10.
        self.Q=np.eye(6)*.1; self.R=np.eye(3)*.5; self.H=np.eye(3,6)
    def init(self, p): self.x[:3]=p; self.x[3:]=0.
    def predict(self, dt):
        F=np.eye(6); F[:3,3:]=np.eye(3)*dt
        self.x=F@self.x; self.P=F@self.P@F.T+self.Q
    def update(self, v, m):
        self.x[3:]=v; y=m-self.H@self.x
        S=self.H@self.P@self.H.T+self.R; K=self.P@self.H.T@np.linalg.inv(S)
        self.x+=K@y; self.P=(np.eye(6)-K@self.H)@self.P
    @property
    def pos(self): return self.x[:3].copy()


# ══════════════════════════════════════════════════════════════════
#  6. RADAR
# ══════════════════════════════════════════════════════════════════

def cone_basis(d):
    d = np.asarray(d,float); n=np.linalg.norm(d)
    if n<1e-6: return None,None,None
    d/=n; ref=[1,0,0] if abs(d[0])<.9 else [0,1,0]
    p1=np.cross(d,ref); p1/=np.linalg.norm(p1)
    return d, p1, np.cross(d,p1)

def cone_geo(apex, direction, half_deg, length, n_rays):
    apex=np.asarray(apex,float)
    d,p1,p2=cone_basis(direction)
    if d is None: return None
    r=length*np.tan(np.radians(half_deg))
    a=np.linspace(0,2*np.pi,n_rays,endpoint=False)
    tip=apex+d*length
    rim=tip+np.outer(np.cos(a),p1)*r+np.outer(np.sin(a),p2)*r
    return dict(apex=apex,rim=rim,d=d,p1=p1,p2=p2,radius=r,tip=tip)


class RadarSystem:
    def __init__(self, half_angle_deg=45, max_range=16.0, n_rays=20):
        self.half_angle = half_angle_deg
        self.max_range  = max_range
        self.n_rays     = n_rays
        self.detections = []

    def line_trace(self, origin, direction, obstacles):
        d = np.asarray(direction, float)
        dn = np.linalg.norm(d)
        if dn < 1e-9: return -1, float('inf')
        d = d / dn; origin = np.asarray(origin, float)
        best_dist = float('inf'); best_idx = -1
        for idx, obs in enumerate(obstacles):
            if isinstance(obs, SphereObstacle):
                oc=origin-obs.center; b=2*np.dot(d,oc)
                c=np.dot(oc,oc)-obs.radius**2; disc=b*b-4*c
                if disc < 0: continue
                t=(-b-np.sqrt(disc))/2
                if 0<t<best_dist and t<self.max_range:
                    best_dist=t; best_idx=idx
            else:
                mn=obs.min_corner; mx=obs.max_corner
                t1=(mn-origin)/np.where(np.abs(d)>1e-9,d,1e-9)
                t2=(mx-origin)/np.where(np.abs(d)>1e-9,d,1e-9)
                tmin=np.max(np.minimum(t1,t2)); tmax=np.min(np.maximum(t1,t2))
                if tmax<0 or tmin>tmax: continue
                t=tmin if tmin>0 else tmax
                if 0<t<best_dist and t<self.max_range:
                    best_dist=t; best_idx=idx
        return best_idx, best_dist

    def sphere_trace(self, pos, velocity, obstacles):
        vn=np.linalg.norm(velocity)
        if vn<1e-6: return []
        d=velocity/vn; cos_half=np.cos(np.radians(self.half_angle)); results=[]
        for idx, obs in enumerate(obstacles):
            to_obs=obs.center-pos; dist=np.linalg.norm(to_obs)
            if dist<1e-6 or dist>self.max_range: continue
            cos_a=np.dot(d,to_obs/dist)
            if cos_a>cos_half:
                angle_deg=float(np.degrees(np.arccos(np.clip(cos_a,-1,1))))
                results.append((idx,float(dist),angle_deg))
        return sorted(results,key=lambda x:x[1])

    def scan(self, pos, velocity, obstacles, step=0):
        sphere_hits=self.sphere_trace(pos,velocity,obstacles)
        vn=np.linalg.norm(velocity)
        if vn<1e-6: return []
        d,p1,p2=cone_basis(velocity)
        if d is None: return []
        angles=np.linspace(0,2*np.pi,self.n_rays,endpoint=False)
        tan_a=np.tan(np.radians(self.half_angle)); line_hits=set()
        for a in angles:
            ray_dir=d+(np.cos(a)*p1+np.sin(a)*p2)*tan_a
            ray_dir/=np.linalg.norm(ray_dir)
            hit_idx,_=self.line_trace(pos,ray_dir,obstacles)
            if hit_idx>=0: line_hits.add(hit_idx)
        detected_ids=set(i for i,_,_ in sphere_hits)|line_hits
        for obs_idx in detected_ids:
            to_obs=obstacles[obs_idx].center-pos; dist=float(np.linalg.norm(to_obs))
            vdir=velocity/vn; cos_a=float(np.dot(vdir,to_obs/max(dist,1e-6)))
            angle=float(np.degrees(np.arccos(np.clip(cos_a,-1,1))))
            self.detections.append({"step":step,"obs_idx":obs_idx,
                                    "dist_m":round(dist,3),"angle_deg":round(angle,2),
                                    "type":obstacles[obs_idx].kind})
        return list(detected_ids)

    def save_log(self, path):
        with open(path,"w",encoding="utf-8") as f:
            json.dump(self.detections,f,indent=2,ensure_ascii=False)
        print(f"  📋  Radar log → {path}  ({len(self.detections)} илрүүлэлт)")


# ══════════════════════════════════════════════════════════════════
#  7. ДРОН СИМУЛЯТОР
# ══════════════════════════════════════════════════════════════════

class DroneSimulator:
    def __init__(self, cfg):
        self.cfg      = cfg; self.ekf = EKF()
        self.position = np.array(cfg["start"], float)
        self.velocity = np.zeros(3)
        self.path     = []; self.path_idx = 0
        self.done     = False; self.steps = 0
        self.obstacles= []; self.radar = None

        self.pos_hist   = [self.position.copy()]
        self.ekf_hist   = [self.position.copy()]
        self.speed_hist = [0.0]
        self.err_hist   = [0.0]
        self.vel_hist   = [np.zeros(3)]
        self.det_hist   = [[]]
        self.ekf.init(self.position)

    def set_path(self, path, obstacles=None, radar=None):
        self.path      = [np.array(p,float) for p in path]
        self.path_idx  = 0; self.done = False
        self.obstacles = obstacles or []
        self.radar     = radar

    def step(self):
        if self.path_idx >= len(self.path): self.done = True; return
        dt     = self.cfg["dt"]
        target = self.path[self.path_idx]
        diff   = target - self.position
        dist   = np.linalg.norm(diff)
        if dist < self.cfg["waypoint_thresh"]: self.path_idx += 1; return
        speed         = min(self.cfg["max_speed"], dist/dt*0.5)
        self.velocity = diff/dist*speed
        self.position = self.position + self.velocity*dt

        self.ekf.predict(dt)
        self.ekf.update(self.velocity, self.position + np.random.randn(3)*0.3)
        err = np.linalg.norm(self.position - self.ekf.pos)

        det = []
        if self.radar and len(self.obstacles) > 0:
            det = self.radar.scan(self.position, self.velocity,
                                  self.obstacles, step=self.steps)

        self.pos_hist.append(self.position.copy())
        self.ekf_hist.append(self.ekf.pos)
        self.speed_hist.append(float(np.linalg.norm(self.velocity)))
        self.err_hist.append(float(err))
        self.vel_hist.append(self.velocity.copy())
        self.det_hist.append(det)
        self.steps += 1


# ══════════════════════════════════════════════════════════════════
#  8. ВИРТУАЛ 3D ОРЧИН ЗУРАХ
# ══════════════════════════════════════════════════════════════════

def draw_ground(ax, cfg):
    xr = cfg["env_xrange"]; yr = cfg["env_yrange"]; gz = cfg["ground_z"]
    gs = cfg["grid_step"]
    verts = [[(xr[0],yr[0],gz),(xr[1],yr[0],gz),
               (xr[1],yr[1],gz),(xr[0],yr[1],gz)]]
    poly = Poly3DCollection(verts, alpha=0.35,
                            facecolor=THEME["ground"],
                            edgecolor=THEME["grid_line"], linewidth=0.3)
    ax.add_collection3d(poly)
    for x in np.arange(xr[0],xr[1]+gs,gs):
        ax.plot([x,x],[yr[0],yr[1]],[gz,gz],color=THEME["grid_line"],lw=0.35,alpha=0.70)
    for y in np.arange(yr[0],yr[1]+gs,gs):
        ax.plot([xr[0],xr[1]],[y,y],[gz,gz],color=THEME["grid_line"],lw=0.35,alpha=0.70)
    ax.plot([xr[0],xr[1]],[0,0],[gz,gz],color="#99aabb",lw=0.9,alpha=0.55,ls="--")
    ax.plot([0,0],[yr[0],yr[1]],[gz,gz],color="#99aabb",lw=0.9,alpha=0.55,ls="--")


def draw_buildings(ax, buildings):
    for b in buildings:
        mn, mx = b.min_corner, b.max_corner
        pts = [[mn[0],mn[1],mn[2]],[mx[0],mn[1],mn[2]],
               [mx[0],mx[1],mn[2]],[mn[0],mx[1],mn[2]],
               [mn[0],mn[1],mx[2]],[mx[0],mn[1],mx[2]],
               [mx[0],mx[1],mx[2]],[mn[0],mx[1],mx[2]]]
        faces = [[pts[0],pts[1],pts[5],pts[4]],[pts[1],pts[2],pts[6],pts[5]],
                 [pts[2],pts[3],pts[7],pts[6]],[pts[3],pts[0],pts[4],pts[7]],
                 [pts[4],pts[5],pts[6],pts[7]]]
        poly = Poly3DCollection(faces,alpha=0.18,facecolor=THEME["building"],
                                edgecolor="#667788",linewidth=0.4)
        ax.add_collection3d(poly)
        ax.scatter(b.center[0],b.center[1],mx[2],c="#ffee88",s=12,
                   marker="o",alpha=0.6,zorder=3)


def draw_atmosphere(ax, cfg):
    xr=cfg["env_xrange"]; yr=cfg["env_yrange"]; max_z=cfg["area"]["z"][1]+15
    verts=[[(xr[0],yr[0],max_z),(xr[1],yr[0],max_z),
             (xr[1],yr[1],max_z),(xr[0],yr[1],max_z)]]
    poly=Poly3DCollection(verts,alpha=0.04,facecolor="#cce8ff",edgecolor="none")
    ax.add_collection3d(poly)
    for x,y in [(xr[0],yr[0]),(xr[1],yr[0]),(xr[1],yr[1]),(xr[0],yr[1])]:
        ax.plot([x,x],[y,y],[0,max_z],color="#99aabb",lw=0.5,alpha=0.40)


def draw_obstacle(ax, obs, color, alpha=0.15):
    if isinstance(obs, SphereObstacle):
        c,r=obs.center,obs.radius
        u,v=np.mgrid[0:2*np.pi:16j,0:np.pi:10j]
        ax.plot_wireframe(c[0]+r*np.cos(u)*np.sin(v),c[1]+r*np.sin(u)*np.sin(v),
                          c[2]+r*np.cos(v),color=color,alpha=alpha,lw=0.35)
        ax.scatter(*c,c=color,s=35,marker="o",alpha=0.55,zorder=5)
        ax.scatter(c[0],c[1],0.05,c=color,s=60,marker="o",alpha=0.15,zorder=2)
    else:
        mn,mx=obs.min_corner,obs.max_corner
        cs=np.array([[mn[0],mn[1],mn[2]],[mx[0],mn[1],mn[2]],
                      [mx[0],mx[1],mn[2]],[mn[0],mx[1],mn[2]],
                      [mn[0],mn[1],mx[2]],[mx[0],mn[1],mx[2]],
                      [mx[0],mx[1],mx[2]],[mn[0],mx[1],mx[2]]])
        for a,b in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
            ax.plot(*zip(cs[a],cs[b]),color=color,alpha=0.55,lw=0.9)


# ══════════════════════════════════════════════════════════════════
#  9. WAYPOINT ЯВЦ
# ══════════════════════════════════════════════════════════════════

def precompute_wp(pos_arr, path, thresh):
    T=len(pos_arr); wp=[np.array(w,float) for w in path]
    res=np.zeros(T,int); thr=thresh*3
    for i in range(T):
        idx=0
        for k,w in enumerate(wp):
            if np.linalg.norm(pos_arr[i]-w)<thr: idx=k+1
        res[i]=min(idx,len(path))
    return res


# ══════════════════════════════════════════════════════════════════
#  10. АНИМАЦ
# ══════════════════════════════════════════════════════════════════

def _animate(sim, obstacles, buildings, path, cfg, save_gif=False):
    start=np.array(cfg["start"]); goal=np.array(cfg["goal"])
    TL=cfg["trail_len"]
    NR=RADAR["n_rays"]; NK=RADAR["n_rings"]
    RL=RADAR["length"]; RA=RADAR["half_angle_deg"]

    pos_arr=np.array(sim.pos_hist,float)
    ekf_arr=np.array(sim.ekf_hist,float)
    spd_arr=np.array(sim.speed_hist,float)
    err_arr=np.array(sim.err_hist,float)
    vel_arr=np.array(sim.vel_hist,float)
    det_h=sim.det_hist; T=len(pos_arr)
    n_obs=len(obstacles); wp_arr=np.array(path,float)
    wp_prog=precompute_wp(pos_arr,path,cfg["waypoint_thresh"])

    fig=plt.figure(figsize=(21,11),facecolor=THEME["bg"])
    fig.suptitle("Автономит Дрон Симуляц  v4  ·  A* + EKF  ·  45° Radar (Line/Sphere Trace)",
                 color=THEME["text"],fontsize=13,fontweight="bold",y=0.993)
    gs=gridspec.GridSpec(4,3,figure=fig,left=0.01,right=0.99,top=0.96,bottom=0.03,
                         wspace=0.28,hspace=0.52,width_ratios=[2.4,1,1],height_ratios=[1,1,1,1])

    ax3d=fig.add_subplot(gs[:,0],projection="3d")
    ax_spd=fig.add_subplot(gs[0,1:]); ax_ekf=fig.add_subplot(gs[1,1:])
    ax_wp=fig.add_subplot(gs[2,1:]); ax_rad=fig.add_subplot(gs[3,1:])

    ax3d.set_facecolor(THEME["ax_bg"])
    for pane in [ax3d.xaxis.pane,ax3d.yaxis.pane,ax3d.zaxis.pane]:
        pane.fill=False; pane.set_edgecolor(THEME["grid_edge"])
    ax3d.set_xlabel("X (м)",color=THEME["subtext"],fontsize=8,labelpad=4)
    ax3d.set_ylabel("Y (м)",color=THEME["subtext"],fontsize=8,labelpad=4)
    ax3d.set_zlabel("Z өндөр (м)",color=THEME["subtext"],fontsize=8,labelpad=4)
    ax3d.tick_params(colors="#444",labelsize=5); ax3d.set_box_aspect([1,0.5,0.5])
    xr=cfg["env_xrange"]; yr=cfg["env_yrange"]; zmax=cfg["area"]["z"][1]+18
    ax3d.set_xlim(*xr); ax3d.set_ylim(*yr); ax3d.set_zlim(0,zmax)
    ax3d.view_init(elev=22,azim=-55)

    draw_ground(ax3d,cfg); draw_atmosphere(ax3d,cfg); draw_buildings(ax3d,buildings)

    for ax,title in [(ax_spd,"Хурд (м/с)"),(ax_ekf,"EKF байрлалын алдаа (м)"),
                     (ax_wp,"Waypoint явц"),
                     (ax_rad,"Radar  [Line/Sphere Trace  ·  цаг × саад]")]:
        ax.set_facecolor(THEME["ax_bg"]); ax.set_title(title,color=THEME["text"],fontsize=8,pad=3)
        ax.tick_params(colors="#444",labelsize=6)
        for sp in ax.spines.values(): sp.set_color("#cccccc")

    ax_spd.set_xlim(0,T); ax_spd.set_ylim(0,cfg["max_speed"]*1.1)
    ax_spd.axhline(cfg["max_speed"],color="#cc3333",lw=0.6,ls="--",alpha=0.7)
    ax_ekf.set_xlim(0,T); ax_ekf.set_ylim(0,max(float(err_arr.max())*1.2,0.5))
    ax_wp.set_xlim(0,T); ax_wp.set_ylim(0,len(path)+1)
    ax_wp.axhline(len(path),color=THEME["goal"],lw=0.6,ls="--",alpha=0.5)
    ax_rad.set_xlim(0,T); ax_rad.set_ylim(-0.5,n_obs-0.5)
    ax_rad.set_yticks(range(n_obs))
    ax_rad.set_yticklabels(
        [f"{'◉' if isinstance(o,SphereObstacle) else '▪'} #{i}" for i,o in enumerate(obstacles)],
        color=THEME["text"],fontsize=6)

    det_mask=np.zeros((T,n_obs),bool)
    for t,det in enumerate(det_h):
        if t<T:
            for j in det:
                if j<n_obs: det_mask[t,j]=True
    for j in range(n_obs):
        ts=np.where(det_mask[:,j])[0]
        if len(ts):
            c=THEME["obs_sphere"] if isinstance(obstacles[j],SphereObstacle) else THEME["obs_box"]
            ax_rad.scatter(ts,[j]*len(ts),c=c,s=4,marker="|",alpha=0.4,linewidths=0.6)

    for obs in obstacles:
        clr=THEME["obs_sphere"] if isinstance(obs,SphereObstacle) else THEME["obs_box"]
        draw_obstacle(ax3d,obs,clr)

    ax3d.plot(wp_arr[:,0],wp_arr[:,1],wp_arr[:,2],"--",color=THEME["path_wp"],lw=0.8,alpha=0.22)
    ax3d.scatter(wp_arr[:,0],wp_arr[:,1],wp_arr[:,2],c=THEME["path_wp"],s=7,marker=".",alpha=0.30)
    ax3d.scatter(*start,c=THEME["start"],s=200,marker="^",zorder=12,depthshade=False)
    ax3d.scatter(*goal, c=THEME["goal"], s=240,marker="*",zorder=12,depthshade=False)
    ax3d.text(start[0]+1,start[1]+1,start[2]+2,"Эхлэл",color=THEME["start"],fontsize=8)
    ax3d.text(goal[0]+1, goal[1]+1, goal[2]+2, "Зорилго",color=THEME["goal"],fontsize=8)

    shadow_ln,=ax3d.plot([],[],[],"--",color="#336633",lw=0.8,alpha=0.45)
    obs_labels=[]
    for j,obs in enumerate(obstacles):
        lbl=ax3d.text(obs.center[0],obs.center[1],obs.center[2]+9,
                      f"📡 #{j}",color=THEME["detect"],fontsize=7,visible=False,zorder=20,
                      bbox=dict(boxstyle="round,pad=0.25",facecolor="#ffeeee",
                                alpha=0.92,edgecolor="#cc2200"))
        obs_labels.append(lbl)

    trail_ln,=ax3d.plot([],[],[],"--",color=THEME["trail"],lw=2.2,alpha=0.90)
    ekf_ln,  =ax3d.plot([],[],[],"-", color=THEME["ekf"],  lw=0.9,alpha=0.55)
    drone_dot,=ax3d.plot([],[],[],"o",color=THEME["trail"],markersize=14,
                         markeredgecolor="#003366",markeredgewidth=1.5,zorder=15)
    dir_ln,  =ax3d.plot([],[],[],"-",color="#222222",lw=2.0,alpha=0.70)

    cone_rays=[ax3d.plot([],[],[],lw=0.75,alpha=RADAR["ray_alpha"],
                         color=RADAR["col_clear"])[0] for _ in range(NR)]
    cone_rim,=ax3d.plot([],[],[],lw=1.5,alpha=RADAR["rim_alpha"],color=RADAR["col_clear"])
    cone_rngs=[ax3d.plot([],[],[],lw=0.5,alpha=RADAR["ring_alpha"],
                          color=RADAR["col_clear"])[0] for _ in range(NK)]
    det_beams=[ax3d.plot([],[],[],"--",lw=1.4,alpha=0.0,
                          color=THEME["detect"])[0] for _ in range(n_obs)]

    spd_ln, =ax_spd.plot([],[],color=THEME["trail"],  lw=1.2)
    ekf_eln,=ax_ekf.plot([],[],color=THEME["ekf"],    lw=1.2)
    wp_ln,  =ax_wp.plot( [],[],color=THEME["path_wp"],lw=1.2)
    rad_vl  =ax_rad.axvline(0,color="#8899bb",lw=0.9,alpha=0.75)
    det_sc  =ax_rad.scatter([],[],s=60,marker="D",c=THEME["detect"],zorder=10,alpha=0.9)

    info_box=ax3d.text2D(0.01,0.985,"",transform=ax3d.transAxes,
                         fontsize=8,color=THEME["text"],va="top",
                         bbox=dict(boxstyle="round,pad=0.45",facecolor=THEME["info_bg"],
                                   alpha=0.95,edgecolor="#99aabb"))

    ax3d.legend(handles=[
        Line2D([0],[0],color=THEME["trail"],    lw=2,  label="Нислэгийн зам"),
        Line2D([0],[0],color=THEME["ekf"],      lw=1,  label="EKF тооцоо"),
        Line2D([0],[0],color=THEME["path_wp"],  lw=1,  ls="--",label="A* замнал"),
        Line2D([0],[0],color=RADAR["col_clear"],lw=1.4,label="Radar (хоосон)"),
        Line2D([0],[0],color=RADAR["col_detect"],lw=1.4,label="Radar (илрүүлсэн)"),
        Line2D([0],[0],color=THEME["start"],marker="^",markersize=8,ls="",label="Эхлэл"),
        Line2D([0],[0],color=THEME["goal"], marker="*",markersize=10,ls="",label="Зорилго"),
        Line2D([0],[0],color=THEME["building"],lw=3,alpha=0.6,label="Барилга"),
    ],loc="upper right",facecolor=THEME["info_bg"],
       labelcolor=THEME["text"],fontsize=6.5,framealpha=0.95)

    def _upd_cone(pos, vel, det_set):
        geo=cone_geo(pos,vel,RA,RL,NR)
        c=RADAR["col_detect"] if det_set else RADAR["col_clear"]
        rlw=2.2 if det_set else 1.5
        if geo is None:
            for r in cone_rays: _clr(r)
            _clr(cone_rim)
            for r in cone_rngs: _clr(r)
            for b in det_beams: _clr(b); b.set_alpha(0.0)
            return
        apex=geo["apex"]; rim=geo["rim"]
        d=geo["d"]; p1=geo["p1"]; p2=geo["p2"]; R=geo["radius"]
        for k,ray in enumerate(cone_rays):
            _s3(ray,[apex[0],rim[k,0]],[apex[1],rim[k,1]],[apex[2],rim[k,2]])
            ray.set_color(c); ray.set_alpha(RADAR["ray_alpha"]*(1.6 if det_set else 1.0))
        rc=np.vstack([rim,rim[0]])
        _s3(cone_rim,rc[:,0],rc[:,1],rc[:,2])
        cone_rim.set_color(c); cone_rim.set_linewidth(rlw)
        ang=np.linspace(0,2*np.pi,NR+1)
        for k,rg in enumerate(cone_rngs):
            fr=(k+1)/(NK+1)
            rp=(apex+d*RL*fr+np.outer(np.cos(ang),p1)*R*fr+np.outer(np.sin(ang),p2)*R*fr)
            _s3(rg,rp[:,0],rp[:,1],rp[:,2]); rg.set_color(c)
        for j,bm in enumerate(det_beams):
            if j in det_set:
                oc=obstacles[j].center
                _s3(bm,[apex[0],oc[0]],[apex[1],oc[1]],[apex[2],oc[2]])
                bm.set_alpha(0.72); bm.set_color(THEME["detect"])
            else: _clr(bm); bm.set_alpha(0.0)
        for j,lbl in enumerate(obs_labels): lbl.set_visible(j in det_set)

    def update(frame):
        i=min(int(frame),T-1); lo=max(0,i-TL)
        _s3(trail_ln,pos_arr[lo:i+1,0],pos_arr[lo:i+1,1],pos_arr[lo:i+1,2])
        _s3(ekf_ln,  ekf_arr[lo:i+1,0],ekf_arr[lo:i+1,1],ekf_arr[lo:i+1,2])
        x,y,z=pos_arr[i]; _s3(drone_dot,[x],[y],[z])
        _s3(shadow_ln,[x,x],[y,y],[z,0.1])
        if i>0:
            dv=pos_arr[i]-pos_arr[i-1]; nrm=max(np.linalg.norm(dv),1e-6); sc=6.0
            _s3(dir_ln,[x,x+dv[0]/nrm*sc],[y,y+dv[1]/nrm*sc],[z,z+dv[2]/nrm*sc])
        vi=vel_arr[i] if i<len(vel_arr) else np.zeros(3)
        deti=set(det_h[i]) if i<len(det_h) else set()
        _upd_cone(pos_arr[i],vi,deti)
        xs=np.arange(i+1)
        spd_ln.set_data(xs,spd_arr[:i+1]); ekf_eln.set_data(xs,err_arr[:i+1])
        wp_ln.set_data(xs,wp_prog[:i+1])
        xl=max(T,i+2)
        for ax in [ax_spd,ax_ekf,ax_wp,ax_rad]: ax.set_xlim(0,xl)
        rad_vl.set_xdata([i,i])
        if deti: det_sc.set_offsets(np.array([[i,j] for j in sorted(deti)]))
        else:    det_sc.set_offsets(np.zeros((0,2)))
        spd=float(spd_arr[i]); err=float(err_arr[i])
        dg=np.linalg.norm(pos_arr[i]-goal); pct=i/max(T-1,1)*100
        wp_p=int(wp_prog[i]); nd=len(deti)
        rtxt=(f"🔴 {nd} саад ("+", ".join(f"#{j}" for j in sorted(deti))+")" if nd else "🟢 Цэвэр")
        info_box.set_text(
            f"Алхам   : {i+1:>5} / {T}\n"
            f"Явсан   : {pct:5.1f} %\n"
            f"Хурд    : {spd:5.1f} м/с\n"
            f"Өндөр   : {z:5.1f} м\n"
            f"Зорилго : {dg:5.1f} м\n"
            f"EKF σ   : {err:5.2f} м\n"
            f"WP      : {wp_p} / {len(path)}\n"
            f"Radar   : {rtxt}"
        )
        return (trail_ln,ekf_ln,drone_dot,dir_ln,shadow_ln,
                cone_rim,*cone_rays,*cone_rngs,*det_beams,
                spd_ln,ekf_eln,wp_ln,info_box,rad_vl,det_sc)

    stride=max(1,T//900); frames=list(range(0,T,stride))+[T-1]
    ani=animation.FuncAnimation(fig,update,frames=frames,
                                interval=cfg["anim_interval_ms"],blit=False,repeat=False)
    if save_gif:
        out="drone_v4_anim.gif"; print(f"  📽️   GIF → {out}")
        ani.save(out,writer="pillow",fps=28,dpi=80); plt.close(fig)
    else:
        plt.show(block=True)
    return ani


# ══════════════════════════════════════════════════════════════════
#  11. СТАТИК ЗУРАГ
# ══════════════════════════════════════════════════════════════════

def save_result_image(sim, obstacles, buildings, path, cfg, out="drone_result_v4.png"):
    pos_arr=np.array(sim.pos_hist,float); ekf_arr=np.array(sim.ekf_hist,float)
    wp_arr=np.array(path,float); start=np.array(cfg["start"]); goal=np.array(cfg["goal"])
    fig=plt.figure(figsize=(16,9),facecolor=THEME["bg"])
    ax=fig.add_subplot(111,projection="3d")
    ax.set_facecolor(THEME["ax_bg"])
    ax.set_xlabel("X (м)",color="#888"); ax.set_ylabel("Y (м)",color="#888")
    ax.set_zlabel("Z (м)",color="#888"); ax.tick_params(colors="#444",labelsize=7)
    for pane in [ax.xaxis.pane,ax.yaxis.pane,ax.zaxis.pane]:
        pane.fill=False; pane.set_edgecolor(THEME["grid_edge"])
    ax.set_box_aspect([1,0.5,0.5]); ax.view_init(elev=22,azim=-55)
    xr=cfg["env_xrange"]; yr=cfg["env_yrange"]
    ax.set_xlim(*xr); ax.set_ylim(*yr); ax.set_zlim(0,cfg["area"]["z"][1]+18)
    draw_ground(ax,cfg); draw_atmosphere(ax,cfg); draw_buildings(ax,buildings)
    for obs in obstacles:
        clr=THEME["obs_sphere"] if isinstance(obs,SphereObstacle) else THEME["obs_box"]
        draw_obstacle(ax,obs,clr)
    ax.plot(wp_arr[:,0],wp_arr[:,1],wp_arr[:,2],"--",
            color=THEME["path_wp"],lw=0.7,alpha=0.28,label="A* замнал")
    ax.plot(pos_arr[:,0],pos_arr[:,1],pos_arr[:,2],
            color=THEME["trail"],lw=2.0,label="Нислэгийн зам")
    ax.plot(ekf_arr[:,0],ekf_arr[:,1],ekf_arr[:,2],
            color=THEME["ekf"],lw=0.8,alpha=0.50,label="EKF тооцоо")
    ax.scatter(*start,c=THEME["start"],s=160,marker="^",zorder=10,depthshade=False)
    ax.scatter(*goal, c=THEME["goal"], s=200,marker="*",zorder=10,depthshade=False)
    ax.text(start[0]+1,start[1]+1,start[2]+2,"Эхлэл",color=THEME["start"],fontsize=9)
    ax.text(goal[0]+1, goal[1]+1, goal[2]+2, "Зорилго",color=THEME["goal"],fontsize=9)
    final=np.linalg.norm(sim.position-goal)
    ax.set_title(f"Дрон Симуляц v4  ·  {sim.steps} алхам  ·  "
                 f"зорилгоос {final:.1f} м  ·  {len(path)} waypoint",
                 color=THEME["text"],fontsize=11,fontweight="bold",pad=10)
    ax.legend(loc="upper right",facecolor=THEME["info_bg"],
              labelcolor=THEME["text"],fontsize=8,framealpha=0.95)
    plt.tight_layout()
    plt.savefig(out,dpi=145,bbox_inches="tight",facecolor=THEME["bg"])
    print(f"  Зураг → {out}"); plt.close(fig)


# ══════════════════════════════════════════════════════════════════
#  12. ҮНДСЭН  — зөвхөн generate_obstacles дуудах мөрийг
#      generate_obstacles_html болгож өөрчилсөн.
#      Бусад бүх зүйл эх кодтой яг ижил.
# ══════════════════════════════════════════════════════════════════

def _run_once(n_obs, max_spd, rad_ang, rad_len):
    """
    Нэг удаагийн симуляц — seed автоматаар санамсаргүй үүснэ.
    HTML-ийн 'Шинэ саад' товчтой яг ижил зан төлөв.
    """
    # ── АВТОМАТ САНАМСАРГҮЙ SEED ────────────────────────────────
    # os.urandom → системийн entropy → үргэлж өөр тоо
    seed = int.from_bytes(os.urandom(4), "big") % 100_000
    print(f"\n  🎲  Шинэ санамсаргүй seed: {seed}")
    print(f"  (Дахин ижил саад харахыг хүсвэл CFG[\"seed\"]={seed} гэж тохируул)")
    # ────────────────────────────────────────────────────────────

    RADAR["half_angle_deg"] = rad_ang
    RADAR["length"]         = rad_len

    cfg = dict(CFG)
    cfg["seed"]           = seed
    cfg["num_obstacles"]  = n_obs
    cfg["max_speed"]      = max_spd

    start = np.array(cfg["start"]); goal = np.array(cfg["goal"])

    print("\n  [ Виртуал орчин үүсгэж байна... ]")
    buildings = generate_buildings(cfg, seed)
    print(f"  {len(buildings)} барилга үүссэн")

    print("  [ Саад үүсгэж байна (HTML LCG — санамсаргүй)... ]")
    obstacles = generate_obstacles_html(cfg, seed)
    all_obs   = obstacles + buildings
    print(f"  {len(obstacles)} нислэгийн саад  +  {len(buildings)} барилга  (seed={seed})")
    for i, o in enumerate(obstacles):
        print(f"    {i+1}. {o}")

    print("\n  [ A* замнал... ]")
    planner = AStarPlanner3D(res=cfg["grid_resolution"])
    t0   = time.perf_counter()
    path = planner.find_path(start, goal, all_obs)
    ms   = (time.perf_counter() - t0) * 1000
    if not path:
        print(f"  ❌  Зам олдсонгүй (seed={seed})! Дахин оролдоно уу.")
        return False
    print(f"  ✅  {len(path)} waypoint  ({ms:.0f} мс)")

    print("\n  [ Симуляц... ]")
    radar = RadarSystem(half_angle_deg=rad_ang, max_range=rad_len, n_rays=RADAR["n_rays"])
    sim   = DroneSimulator(cfg)
    sim.set_path(path, obstacles, radar)

    t0 = time.perf_counter()
    while not sim.done and sim.steps < cfg["max_sim_steps"]:
        sim.step()
    elapsed = time.perf_counter() - t0

    final = np.linalg.norm(sim.position - goal)
    ok    = sim.done and final < cfg["obs_radius"] * 2
    print(f"  {'✅' if ok else '⚠️'}  {sim.steps} алхам  ·  {elapsed:.2f} с  "
          f"·  зорилгоос {final:.1f} м")

    n_det_total  = sum(len(d) for d in sim.det_hist)
    n_det_frames = sum(1 for d in sim.det_hist if d)
    print(f"  📡  Radar: {n_det_total} нийт  ({n_det_frames} алхамд идэвхтэй)")

    radar.save_log(cfg["radar_log"])

    print("\n  [ Статик зураг хадгалж байна... ]")
    save_result_image(sim, obstacles, buildings, path, cfg)

    if _INTERACTIVE:
        print("  [ 3D анимац нээж байна... ]")
        try:
            _animate(sim, obstacles, buildings, path, cfg, save_gif=False)
        except Exception as e:
            print(f"\n  ⚠️   Анимац алдаа: {e}")
            traceback.print_exc()
            _try_gif(sim, obstacles, buildings, path, cfg)
    else:
        print("\n  ⚠️   Интерактив цонх байхгүй")
        print("       pip install tk  эсвэл  pip install PyQt5")
        _try_gif(sim, obstacles, buildings, path, cfg)

    return True


def main():
    print("="*62)
    print("  Автономит Дрон Симуляц  v4")
    print("  A* + EKF + Radar (Line/Sphere Trace) + Виртуал 3D орчин")
    print("  Саад бүр ажиллуулах тутам АВТОМАТААР санамсаргүй үүснэ")
    print("="*62)

    def _ask(label, default, cast):
        v = input(f"  {label} (Enter={default}): ").strip()
        try: return cast(v) if v else default
        except: return default

    # Саадын тоо, хурд, radar — нэг удаа асуух
    n_obs   = _ask("Саадын тоо",   CFG["num_obstacles"],    int)
    max_spd = _ask("Дроны хурд",   CFG["max_speed"],         float)
    rad_ang = _ask("Radar өнцөг°", RADAR["half_angle_deg"],  float)
    rad_len = _ask("Radar урт м",  RADAR["length"],           float)

    # ── ШИНЭ СААДТАЙ ДАВТАЛТ (HTML-ийн "Шинэ саад" товчтой ижил) ──
    run_num = 0
    while True:
        run_num += 1
        print(f"\n{'─'*62}")
        print(f"  ▶  Ажиллуулалт #{run_num}")
        print(f"{'─'*62}")

        _run_once(n_obs, max_spd, rad_ang, rad_len)

        print(f"\n{'─'*62}")
        ans = input("  🔄  Шинэ санамсаргүй саадтай дахин ажиллуулах уу?\n"
                    "      Enter = тийм  |  n = гарах : ").strip().lower()
        if ans == "n":
            break

    print("\n🎉  Дууслаа!")


def _try_gif(sim, obstacles, buildings, path, cfg):
    ans=input("\n  GIF хадгалах уу? (y/n, Enter=y): ").strip().lower()
    if ans!="n":
        try: _animate(sim,obstacles,buildings,path,cfg,save_gif=True)
        except Exception as e: print(f"  ❌  GIF алдаа: {e}"); traceback.print_exc()


if __name__=="__main__":
    main()