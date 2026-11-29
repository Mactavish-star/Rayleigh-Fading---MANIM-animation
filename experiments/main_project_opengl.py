"""
Rayleigh fading channel  -  OpenGL-optimised version
====================================================

Render (preview window):
    manim -pql --renderer=opengl main_project_opengl.py Main_Video
Render (movie file, 1080p60):
    manim -qh  --renderer=opengl main_project_opengl.py Main_Video
    (on older Manim versions add  --write_to_movie  to get a file in OpenGL mode)

Why this is much faster than the old version
--------------------------------------------
* The Monte-Carlo loop used ~60 `.animate` copies per scenario (x 140 scenarios).
  It is now ONE ValueTracker + ONE updater: the whole 2-D simulation is driven
  by a single `play()` call.
* All 10 000 channel realisations are generated in one vectorised numba kernel
  (a few ms) instead of 1 250 python `RayleighChannel` objects + 1 250 `Dot`s.
* The I/Q cloud is a single `DotCloud` (one draw call) instead of thousands of
  `Dot` VMobjects, and it is driven by the same tracker.
* The 3-D Gaussian is an `OpenGLSurface` (one shaded mesh, height-coloured on
  the GPU) instead of the 1 000-polygon `Surface`.
* The wave packet re-uses one VMobject instead of building a new one per frame.
"""

from manim import *

config.renderer = "opengl"          # (the CLI flag --renderer=opengl does the same)

from manim.opengl import *          # DotCloud, OpenGLSurface, OpenGLImageMobject
from pathlib import Path

import numpy as np
from numba import njit, prange
from PIL import Image

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
N_PATHS = 20                 # scattering paths per realisation
N_SCEN_SIM = 120             # scenarios shown with the full geometry
N_SCEN_TOTAL = 10_000        # scenarios in the final I/Q cloud
RANDOM_SEED = 10             # scenario n uses seed RANDOM_SEED + (n - 1)

FC = 2.4e9                   # carrier frequency
C = 3e8                      # speed of light
LAMBDA = C / FC              # wavelength

TX_POS = np.array([-6.0, 0.0, 0.0])
RX_POS = np.array([6.0, 0.0, 0.0])

# Image of the urban environment.  Its size is set explicitly (the OpenGL
# image mobject has a different default size than the Cairo one).
IMAGE_PATH = Path("./image_reference/urban-negative.jpg")
urban_img_array = np.array(Image.open(IMAGE_PATH).convert("RGBA"))
ENV_W = 12.0
ENV_H = ENV_W * urban_img_array.shape[0] / urban_img_array.shape[1]
if ENV_H > 6.4:              # keep it inside the 8-unit-high frame
    ENV_W *= 6.4 / ENV_H
    ENV_H = 6.4

# Scattering region = the image area
X_BOUND = (-ENV_W / 2, ENV_W / 2)
Y_BOUND = (-ENV_H / 2, ENV_H / 2)

# "Shrink the environment to the right" transition (same numbers as before)
NEW_SCALE = 5.5 / 12.0
NEW_CENTER = np.array([3.25, 0.0, 0.0])


def project_xy(p):
    """Map full-size environment coordinates to the shrunken one (any (...,3) array)."""
    p = np.array(p, dtype=float, copy=True)
    p[..., 0] = NEW_CENTER[0] + NEW_SCALE * p[..., 0]
    p[..., 1] = NEW_SCALE * p[..., 1]
    return p


# ----------------------------------------------------------------------
# Channel model
# ----------------------------------------------------------------------
class RayleighChannel:
    """Reference (single-realisation) implementation, unchanged in behaviour."""

    def __init__(self, tx_position, rx_position, n_paths, carrier_frequency, seed=0):
        self.tx = np.array(tx_position)
        self.rx = np.array(rx_position)
        self.n_paths = n_paths
        self.fc = carrier_frequency
        self.c = C
        self.wavelength = self.c / self.fc
        self.rng = np.random.default_rng(seed)

        self.scatterers = []
        self.path_lengths = []
        self.delays = []
        self.phases = []
        self.amplitudes = []
        self.path_coefficients = []
        self.h = 0j

    def generate_scatterers(self):
        for _ in range(self.n_paths):
            x = self.rng.uniform(*X_BOUND)
            y = self.rng.uniform(*Y_BOUND)
            self.scatterers.append(np.array([x, y, 0]))
        return self.scatterers

    def calculate_path_length(self):
        self.path_lengths = [
            np.linalg.norm(self.tx - s) + np.linalg.norm(s - self.rx)
            for s in self.scatterers
        ]
        return self.path_lengths

    def calculate_delays(self):
        self.delays = [d / self.c for d in self.path_lengths]
        return self.delays

    def calculate_phases(self):
        self.phases = [-2 * np.pi * d / self.wavelength for d in self.path_lengths]
        return self.phases

    def calculate_amplitudes(self):
        self.amplitudes = [1.0 / d for d in self.path_lengths]
        return self.amplitudes

    def calculate_path_coefficients(self):
        self.path_coefficients = [
            a * np.exp(1j * p) for a, p in zip(self.amplitudes, self.phases)
        ]
        return self.path_coefficients

    def calculate_channels(self):
        self.h = sum(self.path_coefficients)
        return self.h

    def simulate(self):
        self.generate_scatterers()
        self.calculate_path_length()
        self.calculate_delays()
        self.calculate_phases()
        self.calculate_amplitudes()
        self.calculate_path_coefficients()
        self.calculate_channels()
        return self.h


def scenario_scatterers(n_scen, n_paths=N_PATHS, seed0=RANDOM_SEED):
    """Scatterer coordinates of many scenarios; scenario s uses seed0 + s.

    Draws the numbers in exactly the same order as RayleighChannel, so
    scenario 0 is identical to RayleighChannel(..., seed=seed0).
    """
    xs = np.empty((n_scen, n_paths))
    ys = np.empty((n_scen, n_paths))
    for s in range(n_scen):
        u = np.random.default_rng(seed0 + s).uniform(size=2 * n_paths)
        xs[s] = X_BOUND[0] + (X_BOUND[1] - X_BOUND[0]) * u[0::2]
        ys[s] = Y_BOUND[0] + (Y_BOUND[1] - Y_BOUND[0]) * u[1::2]
    return xs, ys


@njit(parallel=True, cache=True)
def channel_gain_batch(xs, ys, tx, rx, wavelength):
    """h = sum_i a_i exp(j phi_i) for every scenario (rows of xs / ys)."""
    n_scen, n_paths = xs.shape
    out = np.empty(n_scen, dtype=np.complex128)
    for s in prange(n_scen):
        acc = 0j
        for k in range(n_paths):
            d1 = np.sqrt((xs[s, k] - tx[0]) ** 2 + (ys[s, k] - tx[1]) ** 2)
            d2 = np.sqrt((xs[s, k] - rx[0]) ** 2 + (ys[s, k] - rx[1]) ** 2)
            d = d1 + d2
            phase = -2.0 * np.pi * d / wavelength
            acc += (1.0 / d) * (np.cos(phase) + 1j * np.sin(phase))
        out[s] = acc
    return out


# ---- whole dataset, computed once -------------------------------------
SCEN_X, SCEN_Y = scenario_scatterers(N_SCEN_TOTAL)
H_RAW = channel_gain_batch(SCEN_X, SCEN_Y, TX_POS[:2], RX_POS[:2], LAMBDA)

# sanity check: batch kernel == reference class
_ref = RayleighChannel(TX_POS, RX_POS, N_PATHS, FC, RANDOM_SEED)
assert np.isclose(_ref.simulate(), H_RAW[0]), "batch kernel disagrees with RayleighChannel"

# Normalise so that E|h|^2 = 1  ->  the cloud fits nicely in [-3, 3]^2
H_UNIT = H_RAW / np.sqrt(np.mean(np.abs(H_RAW) ** 2))
SIGMA = float(np.sqrt(np.mean(np.abs(H_UNIT) ** 2) / 2))       # std of Re(h) and Im(h)
Z_PEAK = 1.0 / (2 * np.pi * SIGMA ** 2)                         # peak of the 2-D Gaussian


def gauss_pdf(x, y):
    return np.exp(-(x ** 2 + y ** 2) / (2 * SIGMA ** 2)) / (2 * np.pi * SIGMA ** 2)


def rayleigh_pdf(r):
    return (r / SIGMA ** 2) * np.exp(-(r ** 2) / (2 * SIGMA ** 2))


PDF_Z = gauss_pdf(H_UNIT.real, H_UNIT.imag)                     # height of every sample

# Scatterers of the scenarios that are shown with geometry (projected)
SIM_P = project_xy(
    np.stack([SCEN_X[:N_SCEN_SIM], SCEN_Y[:N_SCEN_SIM], np.zeros((N_SCEN_SIM, N_PATHS))], axis=-1)
)

# ---- colours for the I/Q cloud ----------------------------------------
HEAT_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
HEAT_MANIM = [BLUE_E, BLUE_C, TEAL_C, YELLOW_C, ORANGE]
HEAT_RGB = np.array([color_to_rgb(c) for c in HEAT_MANIM])


def heat(t):
    t = np.clip(t, 0, 1)
    return np.stack([np.interp(t, HEAT_STOPS, HEAT_RGB[:, i]) for i in range(3)], axis=1)


_flat = np.array(color_to_rgb(BLUE_C))
RGBA_FLAT = np.hstack([np.tile(_flat, (N_SCEN_TOTAL, 1)), np.ones((N_SCEN_TOTAL, 1))])
RGBA_HEAT = np.hstack([heat(PDF_Z / Z_PEAK), np.ones((N_SCEN_TOTAL, 1))])


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def frame_points(ax, h, z=None):
    """Vectorised  (Re, Im[, z])  ->  scene coordinates for a 2-D or 3-D Axes."""
    h = np.asarray(h)
    o = np.asarray(ax.c2p(0, 0, 0), dtype=float)
    ex = np.asarray(ax.c2p(1, 0, 0), dtype=float) - o
    ey = np.asarray(ax.c2p(0, 1, 0), dtype=float) - o
    pts = o[None, :] + h.real[:, None] * ex[None, :] + h.imag[:, None] * ey[None, :]
    if z is not None and hasattr(ax, "z_axis"):
        ez = np.asarray(ax.c2p(0, 0, 1), dtype=float) - o
        pts = pts + np.asarray(z)[:, None] * ez[None, :]
    return pts


def fix_in_frame(scene, *mobs):
    """HUD elements that must ignore the 3-D camera (applied to every submobject)."""
    for m in mobs:
        for sub in m.get_family():
            sub.fix_in_frame()
    scene.add(*mobs)


def billboard(label, center=None):
    """Make a label always face the camera while staying at its 3-D position."""
    c = tuple(label.get_center() if center is None else center)
    for sub in label.get_family():
        sub.fix_orientation()
        sub.fixed_orientation_center = c
    return label


def simulate_wave_packet(
    scene,
    tx_pos,
    rx_pos,
    amplitude=0.30,
    wavelength=0.45,
    packet_width=0.65,
    duration=4.0,
    color=WHITE,
    num_points=500,
):
    """A Gaussian wave packet travelling along the LOS (one reused VMobject)."""
    tx = np.array(tx_pos, dtype=float)
    rx = np.array(rx_pos, dtype=float)
    displacement = rx - tx
    distance = np.linalg.norm(displacement)
    if distance == 0:
        raise ValueError("TX_POS and RX_POS must be different.")
    if wavelength <= 0 or packet_width <= 0 or duration <= 0:
        raise ValueError("wavelength, packet_width, and duration must be positive.")

    direction = displacement / distance
    transverse = np.array([-direction[1], direction[0], 0.0])
    k = 2 * np.pi / wavelength

    s_values = np.linspace(0, distance, num_points)
    base = tx[None, :] + s_values[:, None] * direction[None, :]
    centre = ValueTracker(0.0)

    line = VMobject()

    def update_line(m):
        c = centre.get_value()
        env = np.exp(-0.5 * ((s_values - c) / packet_width) ** 2)
        offsets = amplitude * env * np.cos(k * (s_values - c))
        m.set_points_as_corners(base + offsets[:, None] * transverse[None, :])

    update_line(line)
    line.set_stroke(color=color, width=3)
    line.add_updater(update_line)
    scene.add(line)

    scene.play(centre.animate.set_value(distance), run_time=duration, rate_func=linear)
    line.clear_updaters()
    scene.play(FadeOut(line), run_time=0.1)


# ======================================================================
# The video
# ======================================================================
class Main_Video(ThreeDScene):
    def construct(self):
        # ------------------------------------------------------------------
        # Objects
        # ------------------------------------------------------------------
        title = Text("How a Rayleigh Fading Channel Works", font_size=48)

        los = DashedLine(TX_POS, RX_POS, dash_length=0.25)
        los_label = Text("Direct LOS Path", font_size=20).next_to(los, UP)

        tx = Dot(TX_POS, radius=0.12, color=BLUE)
        rx = Dot(RX_POS, radius=0.12, color=BLUE)
        tx_label = Text("TX", font_size=24).next_to(tx, DOWN)
        rx_label = Text("RX", font_size=24).next_to(rx, DOWN)

        obstacles = OpenGLImageMobject(urban_img_array, width=ENV_W, height=ENV_H)
        obstacles.move_to(ORIGIN)
        obstacle_label = Text("Environment with Obstacles to direct LOS", font_size=32)
        obstacle_label.next_to(obstacles, UP)

        P0 = np.array(_ref.scatterers)                      # scenario 1 (full size)
        sc_dots = VGroup(*[Dot(p, radius=0.06) for p in P0])
        tx_lines = VGroup(*[Line(TX_POS, p, stroke_width=2, stroke_opacity=0.4) for p in P0])
        rx_lines = VGroup(*[Line(p, RX_POS, stroke_width=2, stroke_opacity=0.4) for p in P0])

        distance_text = Text("Each path possibly has a different distance", font_size=20)
        distance_text.next_to(obstacles, DOWN)

        # ------------------------------------------------------------------
        # Act 1 - title, TX / RX, line of sight
        # ------------------------------------------------------------------
        self.play(Write(title), run_time=1)
        self.wait(2)
        self.play(title.animate.to_edge(UP).scale(0.5), run_time=0.4)

        self.play(FadeIn(tx), Write(tx_label), FadeIn(rx), Write(rx_label))
        self.wait(1)
        self.play(Create(los))
        simulate_wave_packet(
            self, TX_POS, RX_POS, duration=2, packet_width=0.2, amplitude=0.15, wavelength=0.2
        )
        self.play(Write(los_label))
        self.wait(1)
        self.play(FadeOut(title), run_time=0.5)
        self.play(Unwrite(los_label), FadeOut(los), run_time=0.5)

        # ------------------------------------------------------------------
        # Act 2 - dense environment and multipath
        # ------------------------------------------------------------------
        self.play(FadeIn(obstacles), run_time=1)
        self.play(Write(obstacle_label), run_time=0.5)

        i = 0
        self.play(Create(tx_lines[i]), run_time=0.3)
        self.play(FadeIn(sc_dots[i]), run_time=0.2)
        self.play(Create(rx_lines[i]), run_time=0.3)
        ray_label = MathTex(
            r"\text{The Received Signal: }",
            f"h_{i+1} = a_{i+1} e^{{j\\phi_{i+1}}}",
            font_size=30,
        ).next_to(obstacles, DOWN)
        self.play(Write(ray_label))

        for _ in range(5):
            i += 1
            self.play(Create(tx_lines[i]), run_time=0.3)
            self.play(FadeIn(sc_dots[i]), run_time=0.2)
            self.play(Create(rx_lines[i]), run_time=0.3)
            new_label = MathTex(
                r"\text{The Received Signal: }",
                f"h = \\sum_{{i=1}}^{{{i+1}}} a_i e^{{j\\phi_i}}",
                font_size=30,
            ).next_to(obstacles, DOWN)
            self.play(Transform(ray_label, new_label), run_time=0.5)
        self.wait(2)

        final_label = MathTex(
            r"\text{The Received Signal: }",
            f"h = \\sum_{{i=1}}^{{{N_PATHS}}} a_i e^{{j\\phi_i}}",
            font_size=30,
        ).next_to(obstacles, DOWN)

        rest = range(i + 1, N_PATHS)
        self.play(LaggedStart(*[Create(tx_lines[k]) for k in rest], lag_ratio=0.05), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(sc_dots[k]) for k in rest], lag_ratio=0.05), run_time=0.4)
        self.play(LaggedStart(*[Create(rx_lines[k]) for k in rest], lag_ratio=0.05), run_time=0.8)
        self.play(Transform(ray_label, final_label))
        self.wait(2)
        self.play(FadeOut(ray_label))
        self.play(Write(distance_text))
        self.wait(2)
        self.play(FadeOut(distance_text), FadeOut(obstacle_label))

        # ------------------------------------------------------------------
        # Shrink the environment to the right (one play, 3 * N_PATHS + 5 anims)
        # ------------------------------------------------------------------
        TX_NEW, RX_NEW = project_xy(TX_POS), project_xy(RX_POS)
        shrink = [
            tx.animate.move_to(TX_NEW).scale(NEW_SCALE),
            rx.animate.move_to(RX_NEW).scale(NEW_SCALE),
            tx_label.animate.scale(NEW_SCALE).next_to(TX_NEW, DOWN, buff=0.15),
            rx_label.animate.scale(NEW_SCALE).next_to(RX_NEW, DOWN, buff=0.15),
            obstacles.animate.move_to(NEW_CENTER).scale(NEW_SCALE),
        ]
        for k in range(N_PATHS):
            p = SIM_P[0, k]
            shrink += [
                sc_dots[k].animate.move_to(p).scale(NEW_SCALE),
                tx_lines[k].animate.put_start_and_end_on(TX_NEW, p),
                rx_lines[k].animate.put_start_and_end_on(p, RX_NEW),
            ]
        self.play(*shrink, run_time=2.0)

        # ------------------------------------------------------------------
        # Act 3 - Monte-Carlo: the channel changes, h moves on the I/Q plane
        # ------------------------------------------------------------------
        env_label = Text("Simulation Environment", font_size=25, color=GREEN).next_to(obstacles, DOWN * 1.2)
        self.play(Write(env_label), run_time=0.5)

        scenario_label = Text("Scenario", font_size=36, color=YELLOW).to_corner(UL)
        scenario_num = Integer(1, font_size=44, color=YELLOW).next_to(scenario_label, RIGHT, buff=0.2)
        paths_text = Text(f"Number of paths (reflected): N = {N_PATHS}", font_size=24)
        paths_text.next_to(scenario_label, DOWN, aligned_edge=LEFT)
        math_eq1 = MathTex(
            f"h = \\sum_{{i=1}}^{{N}} a_i e^{{-j\\theta_i}} = X + jY \\;\\; (N = {N_PATHS})", font_size=30
        )
        math_eq1.next_to(paths_text, DOWN, buff=0.35).align_to(scenario_label, LEFT)

        iq_axes = Axes(
            x_range=[-3, 3, 1], y_range=[-3, 3, 1], x_length=4, y_length=4,
            axis_config={"include_tip": False},
        ).to_corner(DL)
        iq_labels = iq_axes.get_axis_labels(
            x_label=MathTex(r"\text{Re}(h)", font_size=20),
            y_label=MathTex(r"\text{Im}(h)", font_size=20),
        )
        iq_heading = Text("Phasor Plot for h", font_size=24).next_to(iq_axes, UP, buff=0.15)
        iq_group = VGroup(iq_axes, iq_labels, iq_heading)

        self.play(Write(scenario_label), Write(scenario_num), Write(paths_text))
        self.play(Write(math_eq1))
        self.play(Create(iq_group))

        # --- state shared by every updater --------------------------------
        n_tr = ValueTracker(1.0)          # continuous scenario number 1 ... N_SCEN_TOTAL
        lift_tr = ValueTracker(0.0)       # 0 = flat I/Q plane, 1 = dots sit on the Gaussian
        heat_tr = ValueTracker(0.0)       # 0 = blue dots,      1 = height-coloured dots
        plot_axes = {"ax": iq_axes}       # swapped for the 3-D axes later

        cloud = DotCloud(color=BLUE_C, stroke_width=3.5, radius=0.001)
        cloud.set_points(np.zeros((0, 3)))

        def cloud_updater(m):
            k = int(np.clip(n_tr.get_value(), 1, N_SCEN_TOTAL))
            lift = lift_tr.get_value()
            z = lift * (PDF_Z[:k] + 0.006 * Z_PEAK)
            m.set_points(frame_points(plot_axes["ax"], H_UNIT[:k], z))
            c = heat_tr.get_value()
            m.rgbas = (1 - c) * RGBA_FLAT[:k] + c * RGBA_HEAT[:k]

        cloud.add_updater(cloud_updater)
        cloud_updater(cloud)
        self.add(cloud)

        def counter_updater(m):
            v = int(n_tr.get_value())
            if v != m.get_value():
                m.set_value(v)

        scenario_num.add_updater(counter_updater)

        # one updater moves every scatterer + ray for the current scenario
        def sim_state(_):
            n = n_tr.get_value()
            i0 = int(np.clip(np.floor(n) - 1, 0, N_SCEN_SIM - 2))
            f = smoothstep(n - 1 - i0)
            P = (1 - f) * SIM_P[i0] + f * SIM_P[i0 + 1]
            for k in range(N_PATHS):
                sc_dots[k].move_to(P[k])
                tx_lines[k].put_start_and_end_on(TX_NEW, P[k])
                rx_lines[k].put_start_and_end_on(P[k], RX_NEW)

        n_tr.add_updater(sim_state)
        self.add(n_tr)

        self.wait(1)
        # slow at first, accelerating: scenario number grows like t^2.3
        self.play(
            n_tr.animate.set_value(N_SCEN_SIM),
            run_time=9.0,
            rate_func=lambda a: a ** 2.3,
        )
        n_tr.remove_updater(sim_state)
        self.wait(0.5)

        # ------------------------------------------------------------------
        # Hide the simulation, enlarge the I/Q plot, then 10 000 scenarios
        # ------------------------------------------------------------------
        self.play(
            FadeOut(tx), FadeOut(rx), Unwrite(tx_label), Unwrite(rx_label),
            FadeOut(sc_dots), FadeOut(tx_lines), FadeOut(rx_lines),
            FadeOut(obstacles), FadeOut(env_label),
            run_time=1.5,
        )
        self.play(iq_group.animate.move_to(RIGHT * 1.2 + DOWN * 0.2).scale(1.4), run_time=1.0)

        self.play(
            n_tr.animate.set_value(N_SCEN_TOTAL),
            run_time=5.0,
            rate_func=ease_in_quad,
        )
        scenario_num.remove_updater(counter_updater)
        scenario_num.set_value(N_SCEN_TOTAL)
        self.wait(1)

        # ------------------------------------------------------------------
        # Act 4 - the 3-D story
        # ------------------------------------------------------------------
        self.play(FadeOut(VGroup(scenario_label, scenario_num, paths_text, math_eq1)), run_time=0.8)

        # --- HUD text (fixed in frame, so it ignores the camera) ----------
        hud_title = Text("Rayleigh Channel Formation", font_size=28, color=YELLOW)
        step1 = MathTex(r"\text{1. Central Limit Theorem: } X,\,Y \sim \mathcal{N}(0,\sigma^2)", font_size=22)
        step2 = MathTex(
            r"\text{2. Joint Gaussian: } p(x,y)=\frac{1}{2\pi\sigma^2}e^{-\frac{x^2+y^2}{2\sigma^2}}",
            font_size=22,
        )
        step3 = MathTex(r"\text{3. Envelope } |h|=\sqrt{X^2+Y^2}\;\Rightarrow\;\text{Rayleigh}", font_size=22)
        step3b = MathTex(
            r"f(r)=\frac{r}{\sigma^2}e^{-\frac{r^2}{2\sigma^2}},\quad r\ge 0", font_size=24, color=GREEN_B
        )
        hud = VGroup(hud_title, step1, step2, step3, step3b)
        hud.arrange(DOWN, aligned_edge=LEFT, buff=0.28).to_corner(UL, buff=0.4)
        fix_in_frame(self, hud)
        self.remove(*hud)

        self.play(Write(hud_title), run_time=0.8)
        self.play(Write(step1), run_time=1.2)
        self.wait(0.5)

        # --- 3-D axes + floor grid, lined up exactly with the 2-D plot ----
        x_len = iq_axes.x_axis.width
        y_len = iq_axes.y_axis.height
        z_len = 0.55 * x_len
        z_max = float(np.ceil(Z_PEAK * 1.15 * 10) / 10)
        axes3 = ThreeDAxes(
            x_range=[-3, 3, 1], y_range=[-3, 3, 1], z_range=[0, z_max, z_max / 4],
            x_length=x_len, y_length=y_len, z_length=z_len * z_max / z_max,
            axis_config={"include_tip": False},
        )
        axes3.shift(np.asarray(iq_axes.c2p(0, 0)) - np.asarray(axes3.c2p(0, 0, 0)))
        floor = NumberPlane(
            x_range=[-3, 3, 1], y_range=[-3, 3, 1], x_length=x_len, y_length=y_len,
            background_line_style={"stroke_color": BLUE_D, "stroke_opacity": 0.35, "stroke_width": 1},
            axis_config={"stroke_opacity": 0.0},
        )
        floor.shift(np.asarray(iq_axes.c2p(0, 0)) - np.asarray(floor.c2p(0, 0)))

        lab_re = billboard(MathTex(r"\text{Re}(h)", font_size=26).move_to(axes3.c2p(3.5, 0, 0)))
        lab_im = billboard(MathTex(r"\text{Im}(h)", font_size=26).move_to(axes3.c2p(0, 3.5, 0)))
        lab_z = billboard(MathTex(r"p(x,y)", font_size=26).move_to(axes3.c2p(0, 0, z_max * 1.12)))

        plot_axes["ax"] = axes3         # the cloud now follows the 3-D axes
        for m in axes3.get_family():
            m.apply_depth_test()
        cloud.apply_depth_test()

        centre3d = np.asarray(axes3.c2p(0, 0, Z_PEAK * 0.45))
        self.play(
            FadeOut(iq_axes), FadeOut(iq_labels), FadeOut(iq_heading),
            FadeIn(floor), Create(axes3),
            FadeIn(lab_re), FadeIn(lab_im),
            run_time=1.2,
        )
        self.move_camera(
            phi=62 * DEGREES, theta=-55 * DEGREES, zoom=1.05, frame_center=centre3d, run_time=3.0
        )

        # --- the dots lift onto the Gaussian density ----------------------
        self.play(Write(step2), FadeIn(lab_z), run_time=1.0)
        self.play(
            lift_tr.animate.set_value(1.0),
            heat_tr.animate.set_value(1.0),
            run_time=3.5,
            rate_func=smooth,
        )

        surface = OpenGLSurface(
            lambda u, v: axes3.c2p(u, v, gauss_pdf(u, v)),
            u_range=[-3, 3], v_range=[-3, 3], resolution=(61, 61),
            axes=axes3,
            colorscale=[(c, float(p * Z_PEAK)) for c, p in zip(HEAT_MANIM, HEAT_STOPS)],
            opacity=0.9, gloss=0.35, shadow=0.35,
        )
        self.play(FadeIn(surface), run_time=2.0)

        self.begin_ambient_camera_rotation(rate=0.10)
        self.wait(2)

        # --- the ring: why the envelope is Rayleigh -----------------------
        # HUD plot (bottom right): Rayleigh pdf traced out while the ring grows
        pdf_axes = Axes(
            x_range=[0, 3, 1], y_range=[0, 1.0, 0.25], x_length=3.8, y_length=2.2,
            axis_config={"include_tip": False, "font_size": 16},
        ).to_corner(DR, buff=0.6)
        pdf_xl = MathTex(r"r=|h|", font_size=22).next_to(pdf_axes.x_axis, DR, buff=0.1)
        pdf_yl = MathTex(r"f(r)", font_size=22).next_to(pdf_axes.y_axis, UP, buff=0.1)
        pdf_full = pdf_axes.plot(rayleigh_pdf, x_range=[0, 3], color=GREEN_B, stroke_width=4)
        pdf_trace = pdf_full.copy()
        pdf_dot = Dot(radius=0.06, color=YELLOW)

        # histogram of the real |h| samples, for the comparison at the end
        n_bins = 30
        dens, edges = np.histogram(np.abs(H_UNIT), bins=n_bins, range=(0, 3), density=True)
        bin_w = pdf_axes.c2p(3 / n_bins, 0)[0] - pdf_axes.c2p(0, 0)[0]
        bars = VGroup(*[
            Rectangle(
                width=bin_w, height=max(pdf_axes.c2p(0, d)[1] - pdf_axes.c2p(0, 0)[1], 1e-3),
                stroke_width=0.5, stroke_color=WHITE, fill_color=BLUE_C, fill_opacity=0.45,
            ).move_to(pdf_axes.c2p(0.5 * (edges[j] + edges[j + 1]), 0), aligned_edge=DOWN)
            for j, d in enumerate(dens)
        ])

        r_tr = ValueTracker(0.02)

        def trace_updater(m):
            a = np.clip(r_tr.get_value() / 3.0, 1e-3, 1.0)
            m.pointwise_become_partial(pdf_full, 0, a)

        def dot_updater(m):
            r = r_tr.get_value()
            m.move_to(pdf_axes.c2p(r, rayleigh_pdf(r)))

        pdf_trace.add_updater(trace_updater)
        pdf_dot.add_updater(dot_updater)
        trace_updater(pdf_trace)
        dot_updater(pdf_dot)

        theta_ring = np.linspace(0, TAU, 181)
        ring = VMobject()
        ring_floor = VMobject()

        def ring_updater(m):
            r = r_tr.get_value()
            h = r * np.exp(1j * theta_ring)
            m.set_points_as_corners(frame_points(axes3, h, np.full_like(theta_ring, gauss_pdf(r, 0) + 0.01)))

        def ring_floor_updater(m):
            r = r_tr.get_value()
            h = r * np.exp(1j * theta_ring)
            m.set_points_as_corners(frame_points(axes3, h, np.full_like(theta_ring, 0.003)))

        ring.set_stroke(YELLOW, 6)
        ring_floor.set_stroke(WHITE, 3, opacity=0.6)
        ring.add_updater(ring_updater)
        ring_floor.add_updater(ring_floor_updater)
        ring_updater(ring)
        ring_floor_updater(ring_floor)
        for m in ring.get_family() + ring_floor.get_family():
            m.apply_depth_test()

        pdf_hud = VGroup(pdf_axes, pdf_xl, pdf_yl, pdf_trace, pdf_dot)
        fix_in_frame(self, pdf_hud)
        self.remove(*pdf_hud)

        self.play(Write(step3), Write(step3b), run_time=2.0)
        self.play(FadeIn(pdf_axes), FadeIn(pdf_xl), FadeIn(pdf_yl), FadeIn(ring), FadeIn(ring_floor), run_time=1.0)
        self.add(pdf_trace, pdf_dot)
        self.play(
            r_tr.animate.set_value(3.0),
            run_time=7.0,
            rate_func=smooth,
        )
        self.wait(0.5)

        # compare with the real samples
        fix_in_frame(self, bars)
        self.remove(bars)
        self.play(FadeOut(pdf_dot), FadeIn(bars), run_time=1.5)
        self.wait(4)
        self.stop_ambient_camera_rotation()
        self.wait(1)
