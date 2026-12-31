import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize
# particle-count slider + click-to-add particles
from collections import deque
from matplotlib.collections import LineCollection
from matplotlib.widgets import Slider
import warnings

#constants
g = 1
M = 500
dt = 0.01
particles = 15625
eh = 2.0
r_p = 3 * eh #photon ring radius
r_inner = 3.0 #inner spawn radius of particles   
r_outer = 10.0 #outer spawn radius of particles
r_color = 17.0 #radius used only for the colour scale
thickness = 0.05 #thickness of disk
restore_force = 0.05 #force to pull particles back to the disk plane (xy plane)

#camera state
cam = {
    "elev": np.radians(30),
    "azim": np.radians(45),
    "drag": False,
    "px":   0.0,
    "py":   0.0,
}

#projection helper
def project(pos, elev, azim):
    # Orthographic 3-D → 2-D projection
    ca, sa = np.cos(azim), np.sin(azim)
    ce, se = np.cos(elev), np.sin(elev)
    x1 =  ca * pos[:, 0] + sa * pos[:, 1]
    y1 = -sa * pos[:, 0] + ca * pos[:, 1]
    z1 =  pos[:, 2]
    sx =  x1
    sy =  ce * z1 - se * y1
    d  =  se * z1 + ce * y1   # depth: + = closer to camera
    return sx, sy, d

#simulation class
class BlackHoleSimulation:
    def __init__(self, n):
        self.n = n
        self.pos = np.zeros((n, 3))
        self.vel = np.zeros((n, 3))
        self._spawn(np.arange(n))

    def _spawn(self, idx):
        k = int(idx.sum()) if idx.dtype == bool else len(idx)
        r = np.random.uniform(r_inner, r_outer, k)
        theta = np.random.uniform(0, 2 * np.pi, k)
        self.pos[idx, 0] = r * np.cos(theta)
        self.pos[idx, 1] = r * np.sin(theta)
        self.pos[idx, 2] = np.random.normal(0, thickness, k)
        v = np.sqrt(g * M / r) * np.random.uniform(0.90, 1.05, k)
        self.vel[idx, 0] = -self.pos[idx, 1] / r * v
        self.vel[idx, 1] =  self.pos[idx, 0] / r * v
        self.vel[idx, 2] = 0.0

    def step(self):
        r3 = np.linalg.norm(self.pos, axis=1)
        rs = r3 + 1e-8
        acc = -(g * M / rs ** 3)[:, None] * self.pos
        acc[:, 2] -= restore_force * self.pos[:, 2]
        self.vel += acc * dt
        self.vel *= (1.0 - 0.006 * np.exp(-r3 / 5.0))[:, None]
        self.pos += self.vel * dt
        eaten = r3 < eh
        if eaten.any():
            self._spawn(eaten)

    def colors(self):
        rxy = np.linalg.norm(self.pos[:, :2], axis=1)
        rnorm = 1.0 - np.clip((rxy - eh) / (r_color - eh), 0, 1)
        spd = np.linalg.norm(self.vel, axis=1)
        spd /= np.percentile(spd, 95) + 1e-8
        return np.clip(0.55 * np.clip(spd, 0, 1) + 0.45 * rnorm, 0, 1)

sim = BlackHoleSimulation(particles)

#figure setup
fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor("black")
ax.set_facecolor("black")
ax.set_aspect("equal")
ax.set_xlim(-22, 22)
ax.set_ylim(-10, 10)
ax.axis("off")

fig.text(0.5, 0.02,
         "Left-drag: rotate   |   Scroll: zoom",
         ha="center", va="bottom",
         color="#888888", fontsize=9)

#background stars
rng = np.random.default_rng(42)
s3d = np.column_stack([rng.uniform(-22, 22, 2000),
                        rng.uniform(-22, 22, 2000),
                        rng.uniform( -8,  8, 2000)])
star_scat = ax.scatter([], [], s=0.2, c="white", alpha=0.4, zorder=0)

#photon ring
phi = np.linspace(0, 2 * np.pi, 400)
ring3d = np.column_stack([r_p * np.cos(phi),
                          r_p * np.sin(phi),
                          np.zeros(400)])
ring_line, = ax.plot([], [], color="orange", alpha=0.45, lw=1.0, zorder=2)

#particle scattering
scat_back = ax.scatter([], [], s=1.5, c=[], cmap="inferno",
                        vmin=0, vmax=1, linewidths=0, zorder=1)
scat_front = ax.scatter([], [], s=1.5, c=[], cmap="inferno",
                        vmin=0, vmax=1, linewidths=0, zorder=3)


#black hole circle + glow
bh_circle = patches.Circle((0, 0), radius=eh * 0.97,
                            color="black", zorder=2, antialiased=True)
glow = patches.Circle((0, 0), radius=eh * 1.3,
                            color="none",
                            ec=(0.6, 0.8, 1.0, 0.15),
                            linewidth=5, zorder=2)
ax.add_patch(bh_circle)
ax.add_patch(glow)


# redraw function
def redraw_scene(pos, col, elev, azim):
    """Re-project and update every artist for current camera angles."""

    # stars
    sx, sy, _ = project(s3d, elev, azim)
    star_scat.set_offsets(np.c_[sx, sy])

    # photon ring
    rx, ry, _ = project(ring3d, elev, azim)
    ring_line.set_data(rx, ry)

    # particles
    px, py, dep = project(pos, elev, azim)
    bk = dep <  0
    fr = dep >= 0

    scat_back.set_offsets (np.c_[px[bk],  py[bk]])
    scat_back.set_array   (col[bk] if bk.any()  else np.array([]))
    scat_front.set_offsets(np.c_[px[fr],  py[fr]])
    scat_front.set_array  (col[fr] if fr.any() else np.array([]))

# first draw
redraw_scene(sim.pos, sim.colors(), cam["elev"], cam["azim"])


#mouse interaction
def on_press(event):
    if event.button == 1 and event.inaxes == ax:
        cam["drag"] = True
        cam["px"]   = event.xdata
        cam["py"]   = event.ydata

def on_release(event):
    cam["drag"] = False

def on_move(event):
    if not cam["drag"] or event.inaxes != ax:
        return
    if event.xdata is None or event.ydata is None:
        return

    dx = event.xdata - cam["px"]
    dy = event.ydata - cam["py"]
    cam["px"] = event.xdata
    cam["py"] = event.ydata

    # sensitivity: scale by current view width
    xlim = ax.get_xlim()
    scale = (xlim[1] - xlim[0]) / 60.0

    cam["azim"] -= dx * 0.08 / scale
    cam["elev"]  = np.clip(cam["elev"] + dy * 0.05 / scale,
                           np.radians(-89), np.radians(89))

    redraw_scene(sim.pos, sim.colors(), cam["elev"], cam["azim"])
    fig.canvas.draw_idle()

def on_scroll(event):
    if event.inaxes != ax:
        return
    factor = 0.9 if event.button == "up" else 1.1
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xmid = (xlim[0] + xlim[1]) / 2
    ymid = (ylim[0] + ylim[1]) / 2
    xhalf = (xlim[1] - xlim[0]) / 2 * factor
    yhalf = (ylim[1] - ylim[0]) / 2 * factor
    ax.set_xlim(xmid - xhalf, xmid + xhalf)
    ax.set_ylim(ymid - yhalf, ymid + yhalf)
    fig.canvas.draw_idle()

fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("button_release_event", on_release)
fig.canvas.mpl_connect("motion_notify_event", on_move)
fig.canvas.mpl_connect("scroll_event", on_scroll)

#the slider has its own axes, which tight_layout() skips (harmless warning)
warnings.filterwarnings("ignore", message=".*not compatible with tight_layout")

MAX_PARTICLES     = 15625 # upper limit (more than this lags)
DEFAULT_PARTICLES = 7500 # slider start position
CLICK_SPEED       = 0.90 # fraction of circular orbit speed for clicked particles
MAX_TRACKED       = 10 # how many clicked particles stay highlighted
TRAIL_LENGTH      = 400 # simulation steps remembered per trail
CLICK_TOLERANCE   = 5 # pixels; more movement than this counts as a drag

tracked   = {} # particle index : deque of recent 3-D positions
press_pix = {"x": None, "y": None}

# changing the particle count
def set_particle_count(n):
    #Grow or shrink the simulation arrays to exactly n particles.
    old = sim.n
    if n > old:
        sim.pos = np.vstack([sim.pos, np.zeros((n - old, 3))])
        sim.vel = np.vstack([sim.vel, np.zeros((n - old, 3))])
        sim.n   = n
        sim._spawn(np.arange(old, n))   
    elif n < old:
        sim.pos = sim.pos[:n].copy()    
        sim.vel = sim.vel[:n].copy()
        sim.n   = n
        for i in [i for i in tracked if i >= n]:
            del tracked[i]

#  np.percentile fails on an empty array, so guard the 0-particle case
_base_colors = sim.colors
def safe_colors():
    return _base_colors() if sim.n else np.empty(0)
sim.colors = safe_colors

# trail of clicked particles on every physics step
_base_step = sim.step
def tracked_step():
    #step() respawns particles that are inside eh BEFORE the update,
    for i in [i for i in tracked if np.linalg.norm(sim.pos[i]) < eh]:
        del tracked[i]
    _base_step()
    for i, trail in tracked.items():
        trail.append(sim.pos[i].copy())
sim.step = tracked_step


trail_lines = LineCollection([], colors="cyan", linewidths=1.0, alpha=0.7, zorder=4)
ax.add_collection(trail_lines)
tracked_dots = ax.scatter([], [], s=28, c="cyan", edgecolors="white",
                          linewidths=0.8, zorder=5)

def screen_coords(points, elev, azim):
    # hide (NaN) the ones behind the black hole.
    sx, sy, d = project(points, elev, azim)
    xy = np.column_stack([sx, sy])
    xy[(d < 0) & (sx**2 + sy**2 < (0.97 * eh)**2)] = np.nan
    return xy

def draw_tracked(elev, azim):
    trail_lines.set_segments([screen_coords(np.array(t), elev, azim)
                              for t in tracked.values()])
    heads = np.array([sim.pos[i] for i in tracked]).reshape(-1, 3)
    tracked_dots.set_offsets(screen_coords(heads, elev, azim))

_base_redraw = redraw_scene
def redraw_scene(pos, col, elev, azim):
    _base_redraw(pos, col, elev, azim)
    draw_tracked(elev, azim)

#notification
notice = fig.text(0.5, 0.93, "Cannot introduce more particles",
                  ha="center", va="center", color="white", fontsize=10,
                  bbox=dict(boxstyle="round,pad=0.5", fc="#7a1f1f", ec="#ff6b6b"),
                  visible=False)

def hide_notice():
    notice.set_visible(False)
    fig.canvas.draw_idle()

notice_timer = fig.canvas.new_timer(interval=2000)
notice_timer.single_shot = True
notice_timer.add_callback(hide_notice)

def show_notice():
    notice.set_visible(True)
    notice_timer.stop()     
    notice_timer.start()
    fig.canvas.draw_idle()

# slider
slider_ax = fig.add_axes([0.25, 0.085, 0.50, 0.025], facecolor="#222222")
count_slider = Slider(slider_ax, "Particles", 0, MAX_PARTICLES,
                      valinit=DEFAULT_PARTICLES, valstep=1,
                      valfmt="%d", color="orange", track_color="#333333")
count_slider.label.set_color("white")
count_slider.valtext.set_color("white")

def on_slider(value):
    set_particle_count(int(value))
    redraw_scene(sim.pos, sim.colors(), cam["elev"], cam["azim"])
    fig.canvas.draw_idle()

count_slider.on_changed(on_slider)

fig.text(0.5, 0.047, "Left-click: add a particle",
         ha="center", va="bottom", color="#888888", fontsize=9)

# click-to-add
def screen_to_disk(sx, sy, elev, azim):
    """Inverse of project() for a point on the disk plane (z = 0)."""
    se = np.sin(elev)
    if abs(se) < 0.1:                
        se = 0.1 if se >= 0 else -0.1
    x1, y1 = sx, -sy / se
    ca, sa = np.cos(azim), np.sin(azim)
    return ca * x1 - sa * y1, sa * x1 + ca * y1

def add_particle(sx, sy):
    if sim.n >= MAX_PARTICLES:
        show_notice()
        return

    x, y  = screen_to_disk(sx, sy, cam["elev"], cam["azim"])
    theta = np.arctan2(y, x)
    r     = np.clip(np.hypot(x, y), eh + 0.5, r_outer)  #keep outside the horizon
    v     = CLICK_SPEED * np.sqrt(g * M / r)

    i = sim.n  #index of the new particle
    set_particle_count(i + 1)
    sim.pos[i] = (r * np.cos(theta), r * np.sin(theta), 0.0)
    sim.vel[i] = (-v * np.sin(theta), v * np.cos(theta), 0.0)

    tracked[i] = deque([sim.pos[i].copy()], maxlen=TRAIL_LENGTH)
    if len(tracked) > MAX_TRACKED:   
        del tracked[next(iter(tracked))]

    count_slider.set_val(sim.n)     

def on_click_start(event):
    if event.button == 1 and event.inaxes == ax:
        press_pix["x"], press_pix["y"] = event.x, event.y
    else:
        press_pix["x"] = None

def on_click_end(event):
    if event.button != 1 or press_pix["x"] is None:
        return
    moved = np.hypot(event.x - press_pix["x"], event.y - press_pix["y"])
    press_pix["x"] = None
    toolbar_busy = bool(getattr(fig.canvas.toolbar, "mode", ""))  # pan/zoom tool on
    if moved <= CLICK_TOLERANCE and event.inaxes == ax and not toolbar_busy:
        add_particle(event.xdata, event.ydata)

fig.canvas.mpl_connect("button_press_event", on_click_start)
fig.canvas.mpl_connect("button_release_event", on_click_end)

set_particle_count(DEFAULT_PARTICLES)
redraw_scene(sim.pos, sim.colors(), cam["elev"], cam["azim"])

#animation loop
def animate(_frame):
    sim.step()
    redraw_scene(sim.pos, sim.colors(), cam["elev"], cam["azim"])
    return scat_back, scat_front, ring_line, star_scat

ani = FuncAnimation(fig, animate, frames=500, interval=12, blit=False)

plt.tight_layout(pad=0)
plt.show()
