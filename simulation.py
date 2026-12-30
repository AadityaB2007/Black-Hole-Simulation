import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize

#constants
g = 1
M = 500
dt = 0.01
particles = 15625
eh = 2.0
r_p = 3 * eh #photon ring radius
r_inner = 3.0   #inner spawn radius of particles   
r_outer = 17.0  #outer spawn radius of particles
thickness = 0.05    #thickness of disk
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
    """Orthographic 3-D → 2-D projection."""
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
        self.n   = n
        self.pos = np.zeros((n, 3))
        self.vel = np.zeros((n, 3))
        self._spawn(np.arange(n))

    def _spawn(self, idx):
        k     = int(idx.sum()) if idx.dtype == bool else len(idx)
        r     = np.random.uniform(r_inner, r_outer, k)
        theta = np.random.uniform(0, 2 * np.pi, k)
        self.pos[idx, 0] = r * np.cos(theta)
        self.pos[idx, 1] = r * np.sin(theta)
        self.pos[idx, 2] = np.random.normal(0, thickness, k)
        v = np.sqrt(g * M / r) * np.random.uniform(0.90, 1.05, k)
        self.vel[idx, 0] = -self.pos[idx, 1] / r * v
        self.vel[idx, 1] =  self.pos[idx, 0] / r * v
        self.vel[idx, 2] = 0.0

    def step(self):
        r3  = np.linalg.norm(self.pos, axis=1)
        rs  = r3 + 1e-8
        acc = -(g * M / rs ** 3)[:, None] * self.pos
        acc[:, 2] -= restore_force * self.pos[:, 2]
        self.vel += acc * dt
        self.vel *= (1.0 - 0.006 * np.exp(-r3 / 5.0))[:, None]
        self.pos += self.vel * dt
        eaten = r3 < eh
        if eaten.any():
            self._spawn(eaten)

    def colors(self):
        rxy   = np.linalg.norm(self.pos[:, :2], axis=1)
        rnorm = 1.0 - np.clip((rxy - eh) / (r_outer - eh), 0, 1)
        spd   = np.linalg.norm(self.vel, axis=1)
        spd  /= np.percentile(spd, 95) + 1e-8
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

# instruction label
fig.text(0.5, 0.02,
         "Left-drag: rotate   |   Scroll: zoom",
         ha="center", va="bottom",
         color="#888888", fontsize=9)

#background stars
rng   = np.random.default_rng(42)
s3d   = np.column_stack([rng.uniform(-22, 22, 2000),
                         rng.uniform(-22, 22, 2000),
                         rng.uniform( -8,  8, 2000)])
star_scat = ax.scatter([], [], s=0.2, c="white", alpha=0.4, zorder=0)

#photon ring
phi    = np.linspace(0, 2 * np.pi, 400)
ring3d = np.column_stack([r_p * np.cos(phi),
                          r_p * np.sin(phi),
                          np.zeros(400)])
ring_line, = ax.plot([], [], color="orange", alpha=0.45, lw=1.0, zorder=2)

#particle scattering
scat_back  = ax.scatter([], [], s=1.5, c=[], cmap="inferno",
                        vmin=0, vmax=1, linewidths=0, zorder=1)
scat_front = ax.scatter([], [], s=1.5, c=[], cmap="inferno",
                        vmin=0, vmax=1, linewidths=0, zorder=3)


#black hole circle + glow
bh_circle = patches.Circle((0, 0), radius=eh * 0.97,
                            color="black", zorder=2, antialiased=True)
glow      = patches.Circle((0, 0), radius=eh * 1.3,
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
    bk  = dep <  0
    fr  = dep >= 0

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
    xlim  = ax.get_xlim()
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
    xlim   = ax.get_xlim()
    ylim   = ax.get_ylim()
    xmid   = (xlim[0] + xlim[1]) / 2
    ymid   = (ylim[0] + ylim[1]) / 2
    xhalf  = (xlim[1] - xlim[0]) / 2 * factor
    yhalf  = (ylim[1] - ylim[0]) / 2 * factor
    ax.set_xlim(xmid - xhalf, xmid + xhalf)
    ax.set_ylim(ymid - yhalf, ymid + yhalf)
    fig.canvas.draw_idle()

fig.canvas.mpl_connect("button_press_event",   on_press)
fig.canvas.mpl_connect("button_release_event", on_release)
fig.canvas.mpl_connect("motion_notify_event",  on_move)
fig.canvas.mpl_connect("scroll_event",         on_scroll)


#animation loop
def animate(_frame):
    sim.step()
    redraw_scene(sim.pos, sim.colors(), cam["elev"], cam["azim"])
    return scat_back, scat_front, ring_line, star_scat

ani = FuncAnimation(fig, animate, frames=500, interval=12, blit=False)

plt.tight_layout(pad=0)
plt.show()