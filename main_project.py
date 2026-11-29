from manim import *
from PIL import Image
import numpy as np
import colorsys
from numba import njit, prange
from contextlib import nullcontext

from narration import NarratedScene, remaining_time

#Image loader using the PIL and manim
urban_img = Image.open("./image_reference/urban-negative.jpg").convert("RGBA")
urban_img_array = np.array(urban_img)

# pixel_height,pixel_width,channels = urban_img.shape()
# aspect_ratio = pixel_height / pixel_width

obstacles = ImageMobject(urban_img_array).scale(3)
img_width = obstacles.width
img_height = obstacles.height

# Configuration Settings

N_PATHS = 20

# Carrier frequency
FC = 2.4e9

# Speed of light
C = 3e8

# Wavelength
LAMBDA = C / FC

# Positions in Manim coordinates
TX_POS = np.array([-6.0, 0.0, 0.0])
RX_POS = np.array([6.0, 0.0, 0.0])

# Random seed so that the same simulation can be reproduced
RANDOM_SEED = 10

# Dimensions of the scattering points
centre = [0,0] #selecting the origin
x_axis_sctr = [centre[0] - img_width/2, centre[1] + img_width/2]
y_axis_sctr = [centre[0] - img_height/2, centre[1] + img_height/2]

# --------------------------------------------------
# Visual style settings
# --------------------------------------------------
# The first N_HIGHLIGHT reflected paths (1 + 5 intermediate) are drawn thick
N_HIGHLIGHT = 6
HIGHLIGHT_COLORS = [YELLOW, ORANGE, PINK, TEAL, GREEN, PURPLE_A]

# Colours used consistently for the parts of h
AMP_COLOR = YELLOW
H_R_COLOR = ORANGE
H_I_COLOR = TEAL

# Monte Carlo settings
MC_PHASE1_END = 140          # realizations animated one by one
MC_MAX_REALIZATIONS = 10000  # final number of realizations
MC_PHASE2_STEP = 8           # sub-sampling of dots in the fast phase


def vibrant_color(n, saturation=0.85, value=1.0):
    """Distinct, saturated colour for index n (golden-ratio hue stepping)."""
    hue = (n * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
    return "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255))


def path_style(k):
    """Return (color, stroke_width, stroke_opacity, dot_radius) for path k.

    First N_HIGHLIGHT paths: thick and bright. Remaining paths: thin and faint.
    """
    if k < N_HIGHLIGHT:
        return HIGHLIGHT_COLORS[k % len(HIGHLIGHT_COLORS)], 5.0, 1.0, 0.09
    return vibrant_color(k, saturation=0.35, value=0.95), 1.2, 0.35, 0.045


# Setting the Class to compute the scattering space and region
class RayleighChannel:

    #Initialize function
    def __init__(self,tx_position,rx_position,n_paths,carrier_frequency,seed=0):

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

    # generate scatterers

    def generate_scatterers(self):

        self.x_bound = [x_axis_sctr[0],x_axis_sctr[1]]
        self.y_bound = [y_axis_sctr[0],y_axis_sctr[1]]

        for _ in range(self.n_paths):
            x = self.rng.uniform(self.x_bound[0],self.x_bound[1])
            y = self.rng.uniform(self.y_bound[0],self.y_bound[1])

            point = np.array([x,y,0])
            self.scatterers.append(point)

        return self.scatterers

    def calculate_path_length(self):

        self.path_lengths = []

        for scatterer in self.scatterers:
            d1 = np.linalg.norm(self.tx - scatterer)
            d2 = np.linalg.norm(scatterer - self.rx)
            self.path_lengths.append(d1 + d2)

        return self.path_lengths

    def calculate_delays(self):
        self.delays = [(distance/self.c) for distance in self.path_lengths]
        return self.delays

    def calculate_phases(self):
        self.phases = [(-2 * np.pi * distance / self.wavelength) for distance in self.path_lengths]
        return self.phases

    def calculate_amplitudes(self):
        self.amplitudes = [(1.0 / distance) for distance in self.path_lengths]
        return self.amplitudes

    def calculate_path_coefficients(self):
        self.path_coefficients = []

        for amplitude,phase in zip(self.amplitudes,self.phases):
            h1 = amplitude * np.exp(1j * phase)
            self.path_coefficients.append(h1)

        return self.path_coefficients

    def calculate_channels(self):
        self.h = sum(self.path_coefficients)
        return self.h

    # Run the entire simulation

    def simulate(self):
        self.generate_scatterers()
        self.calculate_path_length()
        self.calculate_delays()
        self.calculate_phases()
        self.calculate_amplitudes()
        self.calculate_path_coefficients()
        self.calculate_channels()

        return self.h

"""
Making a function which can simlulate a wave packet moving through
"""

def simulate_wave_packet(
    scene,
    TX_POS,
    RX_POS,
    amplitude=0.30,
    wavelength=0.45,
    packet_width=0.65,
    duration=4.0,
    color=WHITE,
    num_points=800,
):
    """
    Animate a disturbance travelling along the LOS line itself.

    The line is straight ahead of and behind the disturbance.
    Only the region occupied by the wave packet is displaced.
    """

    tx = np.array(TX_POS, dtype=float)
    rx = np.array(RX_POS, dtype=float)

    displacement = rx - tx
    distance = np.linalg.norm(displacement)

    if distance == 0:
        raise ValueError("TX_POS and RX_POS must be different.")

    if wavelength <= 0 or packet_width <= 0 or duration <= 0:
        raise ValueError(
            "wavelength, packet_width, and duration must be positive."
        )

    # Direction along TX -> RX
    direction = displacement / distance

    # Direction perpendicular to the LOS
    transverse = np.array([
        -direction[1],
         direction[0],
         0.0
    ])

    # Carrier wave number
    k = 2 * np.pi / wavelength

    # Position of the disturbance centre along the LOS
    packet_center = ValueTracker(0.0)

    # Fixed points along the original LOS
    s_values = np.linspace(0, distance, num_points)

    def update_line():

        center = packet_center.get_value()

        # Gaussian envelope moving along the LOS
        envelope = np.exp(
            -0.5 * ((s_values - center) / packet_width) ** 2
        )

        # Sinusoidal disturbance
        carrier = np.cos(k * (s_values - center))

        # Local displacement of the original line
        offsets = amplitude * envelope * carrier

        # Displace each point perpendicular to the LOS
        points = (
            tx[None, :]
            + s_values[:, None] * direction[None, :]
            + offsets[:, None] * transverse[None, :]
        )

        line = VMobject()
        line.set_points_as_corners(points)
        line.set_stroke(color=color, width=3)

        return line

    # The entire LOS is represented by this single dynamic object.
    los_line = always_redraw(update_line)

    scene.add(los_line)

    # Move the disturbance from TX to RX.
    scene.play(
        packet_center.animate.set_value(distance),
        run_time=duration,
        rate_func=linear,
    )

    # Restore the exact straight LOS after the packet arrives.
    scene.play(FadeOut(los_line),run_time=0.1)

#Starting to create objects for doing the animations
#Title
title = Text("How a Rayleigh Fading Channel Works", font_size=48)

#Create a Channel Model
channel = RayleighChannel(
    TX_POS,
    RX_POS,
    N_PATHS,
    FC,
    RANDOM_SEED
)

channel.simulate()

#Create a reference Dashed line
los = DashedLine(TX_POS,RX_POS,dash_length=0.15)
los_label = Text("Direct LOS Path",font_size=20)
los_label.next_to(los,UP)

# Channel gain of the LOS path: h = a_1 e^{j phi_1}
los_gain = MathTex(r"h", r"=", r"a_1", r"\,e^{j\phi_1}", font_size=42)
los_gain[2].set_color(AMP_COLOR)
los_gain_caption = Text("Channel gain of the direct LOS path", font_size=20, color=GREY_A)
los_gain_group = VGroup(los_gain, los_gain_caption).arrange(DOWN, buff=0.15)

# Side note: what a_i is
amp_formula = MathTex(r"a_i", r"=", r"\frac{\alpha(r,\theta,\phi)}{r}", font_size=36)
amp_formula[0].set_color(AMP_COLOR)
amp_caption = Text("r : distance travelled along the path", font_size=18, color=GREY_A)
amp_content = VGroup(amp_formula, amp_caption).arrange(DOWN, buff=0.15)
amp_box = VGroup(
    BackgroundRectangle(amp_content, fill_opacity=0.85, buff=0.2),
    SurroundingRectangle(amp_content, color=AMP_COLOR, buff=0.2, stroke_width=2.5),
    amp_content,
).set_z_index(20)  # stays above the city image later on

# h on the left, a_i definition on the side, both just below the LOS line
gain_row = VGroup(los_gain_group, amp_box).arrange(RIGHT, buff=1.0).next_to(los, DOWN, buff=0.8)

#Create a transmitter
tx = Dot(TX_POS, radius=0.12, color=BLUE)
tx_label = Text("TX", font_size=24)
tx_label.next_to(tx,DOWN)

#Create a Receiver
rx = Dot(RX_POS,radius=0.12,color=BLUE)
rx_label = Text("RX",font_size=24)
rx_label.next_to(rx,DOWN)

#Urban Environment Region
obstacles.move_to(ORIGIN)
obstacle_label = Text("Environment with Obstacles to direct LOS",font_size=32)
obstacle_label.next_to(obstacles,UP)

#Scatterers (as computed by the Rayleigh Channel)
Scatterer_points = VGroup()

#iterate through every point randomized and add it to the Vgroup
for k, point in enumerate(channel.scatterers):
    col, _, opac, rad = path_style(k)
    dot = Dot(point, radius=rad, color=col, fill_opacity=max(opac, 0.6))
    dot.set_z_index(3 if k < N_HIGHLIGHT else 1)
    Scatterer_points.add(dot)

Scatterer_label = Text(f"{N_PATHS} scattering points assumed", font_size=16)
Scatterer_label.to_edge(DOWN) #move to the upper right corner of the region of scattering

#Multipath Rays
tx_to_sctr = VGroup()
sctr_to_rx = VGroup()

#Create all sorts of vectors from here (first paths thick, rest thin)
for k, scatterer in enumerate(channel.scatterers):
    col, width, opac, _ = path_style(k)
    z = 2 if k < N_HIGHLIGHT else 0
    ray1 = Line(TX_POS, scatterer, color=col, stroke_width=width, stroke_opacity=opac).set_z_index(z)
    ray2 = Line(scatterer, RX_POS, color=col, stroke_width=width, stroke_opacity=opac).set_z_index(z)
    tx_to_sctr.add(ray1)
    sctr_to_rx.add(ray2)

print("TX to scatterers:", len(channel.scatterers))
print("Scatterers to RX:", len(sctr_to_rx))

#Showing the path length label
distance_text = Text("Each path possibly has a different distance",font_size=20)
distance_text.next_to(obstacles,DOWN)


# --------------------------------------------------
# Reusable animation helpers
# --------------------------------------------------
def show_los_gain(scene):
    """Show h = a_1 e^{j phi_1} for the LOS path, with the a_i definition on the side."""
    scene.play(Write(los_gain), FadeIn(los_gain_caption, shift=UP * 0.2), run_time=1.2)
    scene.play(FadeIn(amp_box, shift=LEFT * 0.3), run_time=0.8)
    scene.wait(2)


def received_signal_tex(n_terms):
    """'The Received Signal' label for the first n_terms reflected paths."""
    if n_terms == 1:
        body = r"h = a_1\, e^{j\phi_1}"
    else:
        body = rf"h = \sum_{{i=1}}^{{{n_terms}}} a_i\, e^{{j\phi_i}}"
    return MathTex(
        r"\text{The Received Signal: }", body, font_size=30
    ).next_to(obstacles, DOWN)


def animate_reflected_paths(scene, narrate=None):
    """Draw the first N_HIGHLIGHT paths one by one (thick), then the rest (thin).

    narrate: optional scene.narrate, so each stage is spoken as it plays.
    Returns the received-signal label that is left on screen.
    """
    cue = narrate if narrate is not None else (lambda key: nullcontext())

    # First reflected path
    i = 0
    with cue("first_path"):
        scene.play(Create(tx_to_sctr[i]), run_time=0.3)
        scene.play(FadeIn(Scatterer_points[i], scale=1.5), run_time=0.2)
        scene.play(Create(sctr_to_rx[i]), run_time=0.3)
        ray_label = received_signal_tex(1)
        scene.play(Write(ray_label))

    # Next highlighted paths
    with cue("more_paths"):
        for _ in range(N_HIGHLIGHT - 1):
            i += 1
            scene.play(Create(tx_to_sctr[i]), run_time=0.3)
            scene.play(FadeIn(Scatterer_points[i], scale=1.5), run_time=0.2)
            scene.play(Create(sctr_to_rx[i]), run_time=0.3)
            scene.play(Transform(ray_label, received_signal_tex(i + 1)), run_time=0.5)
        scene.wait(1)

    with cue("all_paths"):
        _draw_remaining_paths(scene, ray_label)
    scene.wait(1)
    return ray_label


def _draw_remaining_paths(scene, ray_label):
    """Add the faint paths, then highlight all of them together."""
    rest = range(N_HIGHLIGHT, N_PATHS)

    # Soften the background so the thin paths read as "the rest of the crowd"
    scene.play(obstacles.animate.set_opacity(0.35), run_time=0.6)

    scene.play(LaggedStart(*[Create(tx_to_sctr[k]) for k in rest], lag_ratio=0.05), run_time=0.8)
    scene.play(LaggedStart(*[FadeIn(Scatterer_points[k]) for k in rest], lag_ratio=0.05), run_time=0.4)
    scene.play(LaggedStart(*[Create(sctr_to_rx[k]) for k in rest], lag_ratio=0.05), run_time=0.8)

    # Now that all paths are present, highlight ALL of them (background stays dim)
    upgrade = []
    for k in range(N_PATHS):
        col = HIGHLIGHT_COLORS[k] if k < N_HIGHLIGHT else vibrant_color(k)
        for line in (tx_to_sctr[k], sctr_to_rx[k]):
            line.set_z_index(2)
            upgrade.append(line.animate.set_stroke(color=col, width=3.8, opacity=1.0))
        dot = Scatterer_points[k]
        dot.set_z_index(3)
        if k >= N_HIGHLIGHT:
            upgrade.append(dot.animate.scale(0.08 / 0.045).set_fill(col, opacity=1.0))
    scene.play(*upgrade, run_time=0.8)

    all_lines = [tx_to_sctr[k] for k in range(N_PATHS)] + [sctr_to_rx[k] for k in range(N_PATHS)]
    scene.play(
        *[ShowPassingFlash(line.copy().set_stroke(WHITE, width=7, opacity=1), time_width=0.6)
          for line in all_lines],
        *[Indicate(Scatterer_points[k], scale_factor=1.5, color=WHITE)
          for k in range(N_PATHS)],
        run_time=1.2,
    )

    scene.play(Transform(ray_label, received_signal_tex(N_PATHS)))


def build_formula_panel():
    """Boxed formula panel shown next to the phasor plot."""
    eq_sum = MathTex(
        r"h", r"=", r"\sum_{i=1}^{N} a_i\, e^{j\phi_i}", r"=",
        r"h_R", r"+", r"j\,h_I",
        font_size=30,
    )
    eq_sum[4].set_color(H_R_COLOR)
    eq_sum[6].set_color(H_I_COLOR)

    eq_amp = MathTex(
        r"a_i", r"=", r"\frac{\alpha(r_i,\theta_i,\phi_i)}{r_i}",
        font_size=26,
    )
    eq_amp[0].set_color(AMP_COLOR)

    eq_dist = MathTex(
        r"h_R", r",\ ", r"h_I",
        r"\sim \mathcal{N}\!\left(0,\ \frac{\sigma^2}{2}\right)",
        font_size=28,
    )
    eq_dist[0].set_color(H_R_COLOR)
    eq_dist[2].set_color(H_I_COLOR)

    content = VGroup(eq_sum, eq_amp, eq_dist).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
    bg = BackgroundRectangle(content, fill_opacity=0.9, buff=0.2)
    frame = SurroundingRectangle(content, color=YELLOW, buff=0.2, stroke_width=2.5)
    return VGroup(bg, frame, content)


def fit_within(mob, max_width, max_height):
    """Shrink mob (never enlarge) so it fits inside max_width x max_height."""
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    if mob.height > max_height:
        mob.scale_to_fit_height(max_height)
    return mob


def log_meter_color(v):
    """Colour for a log10 value v in [0, 4] (blue -> red)."""
    stops = [BLUE, TEAL, GREEN, YELLOW, RED]
    t = float(np.clip(v / 4.0, 0.0, 1.0)) * (len(stops) - 1)
    idx = min(int(t), len(stops) - 2)
    return interpolate_color(stops[idx], stops[idx + 1], t - idx)


#Starting the animation sequence

class Title_Intro(Scene):
    def construct(self):
        self.play(Write(title),run_time=1)
        self.wait(3)
        self.play(title.animate.to_edge(UP).scale(0.5), run_time=0.1)

class Set_RX_TX(Scene):
    def construct(self):
        self.play(Write(title),run_time=1)
        self.wait(3)
        self.play(title.animate.to_edge(UP).scale(0.5), run_time=0.1)

        self.play(
            FadeIn(tx),
            Write(tx_label),
            FadeIn(rx),
            Write(rx_label)
        )
        self.wait(1)
        self.play(Create(los))

        simulate_wave_packet(
            self,
            TX_POS,
            RX_POS,
            duration=2,
            packet_width=0.2,
            amplitude=0.15,
            wavelength=0.2
        )
        self.play(Write(los_label))
        show_los_gain(self)

        self.wait(1)
        self.play(FadeOut(title),run_time=0.5)
        self.play(Unwrite(los_label), FadeOut(los_gain_group), FadeOut(amp_box), run_time=0.4)
        self.play(FadeOut(los),run_time=0.5)

class Obstacles(Scene):
    def construct(self):
        self.add(
            rx,
            rx_label,
            tx,
            tx_label
        )

        self.play(FadeIn(obstacles),run_time=1)
        self.play(Write(obstacle_label),run_time=0.5)

        ray_label = animate_reflected_paths(self)

        self.play(FadeOut(ray_label))
        self.play(Write(distance_text))
        self.wait(2)

        self.play(
            FadeOut(distance_text),
            FadeOut(tx_to_sctr),
            FadeOut(sctr_to_rx),
            FadeOut(Scatterer_points),
            FadeOut(obstacles),
            FadeOut(obstacle_label),
            FadeOut(rx),
            FadeOut(rx_label),
            FadeOut(tx),
            FadeOut(tx_label)
        )

class ComplexPlaneAnalysis(Scene):

  def construct(self):
    num_realizations = 1000
    h_samples = []

    for realization in range(num_realizations):
    # Instantiate channel with a different seed per realization/time step
        channel_ = RayleighChannel(
            TX_POS, RX_POS, N_PATHS, FC, seed=RANDOM_SEED + realization
        )
        h_total = channel_.simulate()  # Returns self.h = sum(self.path_coefficients)
        h_samples.append(h_total)
    h_samples = np.array(h_samples)


    real_coeff = h_samples.real
    imag_coeff = h_samples.imag

    # Calculate radial distances (r = sqrt(Re^2 + Im^2)) from origin
    radii = np.hypot(real_coeff, imag_coeff)

    x_max = np.max(np.abs(real_coeff)) * 1.2
    y_max = np.max(np.abs(imag_coeff)) * 1.2
    num_label = 4

    x_step = x_max / num_label
    y_step = y_max / num_label

    axes = Axes(
        x_range=[-x_max, x_max, x_step],
        y_range=[-y_max, y_max, y_step],
        x_length=6,
        y_length=6,
        axis_config={"include_numbers": False},
    )
    labels = axes.get_axis_labels(x_label="Re", y_label="Im")

    self.play(Create(axes), Write(labels))

    origin_point = axes.c2p(0, 0)

    # Standard deviation sigma for Gaussian radial decay
    sigma = np.std(radii) if np.std(radii) > 0 else np.max(radii) / 2.0

    lines = VGroup()
    dots = VGroup()

    # Pre-generate all lines and dots with Gaussian radial color mapping
    for x, y, r in zip(real_coeff, imag_coeff, radii):
      target_point = axes.c2p(x, y)

      # 2D Radial Gaussian density function: exp(-0.5 * (r / sigma)^2)
      # gaussian_val is 1.0 at origin and decays towards 0.0 at outer radii
      gaussian_val = np.exp(-0.5 * (r / sigma) ** 2)

      # High Gaussian density (center) -> RED, Low density (outer tail) -> BLUE
      dot_color = interpolate_color(BLUE, RED, gaussian_val)

      line = Line(start=origin_point, end=target_point, color=dot_color)
      dot = Dot(point=target_point, color=dot_color)

      lines.add(line)
      dots.add(dot)

    # 1. Extend lines outward from origin to target points (lag_ratio = 0.05)
    self.play(
        AnimationGroup(*[Create(line) for line in lines], lag_ratio=0.05),
        run_time=2.0,
    )

    # 3. Retract lines from origin to dots while fading in dots (lag_ratio = 0.05)
    self.play(
        AnimationGroup(
            *[
                AnimationGroup(
                    Uncreate(rl), FadeIn(dot, scale=0.6), lag_ratio=0.1
                )
                for rl, dot in zip(lines, dots)
            ],
            lag_ratio=0.05,
        ),
        run_time=2.0,
    )

    self.wait(2)

# --------------------------------------------------
# Layout of the Monte Carlo / phasor stage (frame is ~14.2 x 8 units)
#   LEFT column : headings, formula panel, shrunken environment, derivation
#   RIGHT side  : phasor plot (fixed size), later the 3D bell in the same spot
# --------------------------------------------------
LEFT_COL_LEFT = -6.85
LEFT_COL_RIGHT = -1.75
LEFT_COL_WIDTH = LEFT_COL_RIGHT - LEFT_COL_LEFT   # 5.1 units
RIGHT_CENTER_X = 2.7

# Environment shrinks into the bottom of the left column
ENV_SCALE = 0.41
ENV_CENTER = np.array([(LEFT_COL_LEFT + LEFT_COL_RIGHT) / 2.0, -2.1, 0.0])

# Phasor plot: one fixed size for the whole stage (never rescaled)
IQ_SIZE = 5.8
IQ_CENTER = np.array([RIGHT_CENTER_X, -0.95, 0.0])

# 3D view: where the bell's base centre should appear on screen
CAM_PHI = 68 * DEGREES
CAM_THETA = -45 * DEGREES
CAM_ZOOM = 0.85
BELL_SCREEN_POS = np.array([RIGHT_CENTER_X, -1.2, 0.0])
BELL_SPIN_RATE = 0.25  # rad/s, about the bell's own vertical (Z) axis


#Projection for point
@njit(parallel=True, fastmath=True)
def project_points_batch_numba(pts, scale, x_center, y_center):
  """Numba JIT-compiled parallel batch projection function.

  Uniformly scales X and Y and moves the result to (x_center, y_center).

  Parameters
  ----------
  pts : np.ndarray
      Array of coordinates with shape (N, 3) or (N, 2).
  scale : float
      Uniform scale factor for X and Y dimensions.
  x_center, y_center : float
      Target centre of the projected environment.

  Returns
  -------
  np.ndarray
      Projected array of points with shape (N, D).
  """
  n_points = pts.shape[0]
  dim = pts.shape[1]

  out = np.empty((n_points, dim), dtype=np.float64)

  for i in prange(n_points):
    out[i, 0] = x_center + scale * pts[i, 0]
    out[i, 1] = y_center + scale * pts[i, 1]
    if dim > 2:
      out[i, 2] = pts[i, 2]

  return out

@njit(fastmath=True)
def project_point_numba(point, scale, x_center, y_center):
  """Projects a single 3D vector (for TX / RX / scatterer positions)."""
  return np.array(
      [
          x_center + scale * point[0],
          y_center + scale * point[1],
          point[2] if len(point) > 2 else 0.0,
      ],
      dtype=np.float64,
  )


def project_to_env(pts):
    """Batch projection into the environment slot (for apply_points_function)."""
    return project_points_batch_numba(
        np.asarray(pts, dtype=np.float64), ENV_SCALE, ENV_CENTER[0], ENV_CENTER[1]
    )


def project_point_to_env(point):
    return project_point_numba(
        np.asarray(point, dtype=np.float64), ENV_SCALE, ENV_CENTER[0], ENV_CENTER[1]
    )


def world_point_for_screen(screen_point, phi, theta, zoom, gamma=0.0):
    """World point that the ThreeDCamera (frame centre at ORIGIN) shows at screen_point.

    Uses the same rotation as manim's ThreeDCamera; the point lies on the focal
    plane, so perspective does not change where it lands.
    """
    rot = (
        rotation_matrix(gamma, OUT)
        @ rotation_matrix(-phi, RIGHT)
        @ rotation_matrix(-theta - PI / 2, OUT)
    )
    offset = np.array([screen_point[0], screen_point[1], 0.0]) / zoom
    return rot.T @ offset


class Main_Video(NarratedScene, ThreeDScene):
    def construct(self):
        """
        Create an Introduction to the video
        Title: Rayleigh Fading Channel
        Prepare for the next slide transition
        """
        self.setup_narration()  # recordings are read from the audio folder
        #Title Page
        with self.narrate("title"):
            self.play(Write(title),run_time=1)
            self.wait(1)

        #Prepare for next scene's by transition
        self.play(title.animate.to_edge(UP).scale(0.5), run_time=0.1)

        """
        Scene 1:
        Consider Transmitter and Receiver where they send and receive signals
        """

        #Sequence for playing the scene 1
        with self.narrate("tx_rx"):
            self.play(
                FadeIn(tx),
                Write(tx_label),
                FadeIn(rx),
                Write(rx_label)
            )
            self.wait(1)
            self.play(Create(los))

            simulate_wave_packet(
                self,
                TX_POS,
                RX_POS,
                duration=2,
                packet_width=0.2,
                amplitude=0.15,
                wavelength=0.2
            )
        with self.narrate("los_gain"):
            self.play(Write(los_label))

            # Channel gain of the LOS path + definition of a_i on the side
            show_los_gain(self)

        #Preparation for the transition to the next scene
        self.play(
            FadeOut(title),
            Unwrite(los_label),
            FadeOut(los),
            FadeOut(los_gain_group),
            run_time=0.6,
        )
        # Keep the a_i definition visible in the corner for the reflected paths
        self.play(amp_box.animate.scale(0.75).to_corner(DR, buff=0.3), run_time=0.6)

        """
        Setting a dense environment. Here in this case is a city environment in middle of Transmitter and Receiver.
        You will expect a lot of obstacles in middle of it.
        """

        with self.narrate("city"):
            self.play(FadeIn(obstacles),run_time=1)
            self.play(Write(obstacle_label),run_time=0.5)

        # First 6 paths one by one, then the rest; finally all 20 highlighted
        ray_label = animate_reflected_paths(self, narrate=self.narrate)

        with self.narrate("distance"):
            self.play(FadeOut(ray_label))
            self.play(Write(distance_text))
            self.wait(1)

        self.play(
            FadeOut(distance_text),
            FadeOut(obstacle_label),
            FadeOut(amp_box),
        )

        # --------------------------------------------------
        # ENVIRONMENT SLIDES INTO THE BOTTOM OF THE LEFT COLUMN
        # --------------------------------------------------
        tx_pos_new = project_point_to_env(TX_POS)
        rx_pos_new = project_point_to_env(RX_POS)

        # Colour of realization 1: environment and its phasor dot share it
        c_first = vibrant_color(1)

        target_sctr_positions = [
            project_point_to_env(dot.get_center()) for dot in Scatterer_points
        ]

        line_animations = []
        for k in range(len(Scatterer_points)):
            target_pos = target_sctr_positions[k]
            line_animations.append(
                tx_to_sctr[k].animate.put_start_and_end_on(tx_pos_new, target_pos)
                .set_stroke(color=c_first, width=1.8, opacity=0.9)
            )
            line_animations.append(
                sctr_to_rx[k].animate.put_start_and_end_on(target_pos, rx_pos_new)
                .set_stroke(color=c_first, width=1.8, opacity=0.9)
            )

        # Animate everything at once (no updaters: they fight with .animate)
        self.play(
            rx.animate.move_to(rx_pos_new).scale(ENV_SCALE),
            tx.animate.move_to(tx_pos_new).scale(ENV_SCALE),
            rx_label.animate.scale(ENV_SCALE).next_to(rx_pos_new, DOWN, buff=0.1),
            tx_label.animate.scale(ENV_SCALE).next_to(tx_pos_new, DOWN, buff=0.1),
            Scatterer_points.animate.apply_points_function_about_point(
                project_to_env, about_point=ORIGIN
            ).set_fill(c_first, opacity=1.0),
            obstacles.animate.move_to(ENV_CENTER).scale(ENV_SCALE).set_opacity(0.7),
            *line_animations,
            run_time=2.0,
        )

        environment_label = Text(
            "Environment with reflected signal", font_size=24, color=GREEN
        )
        fit_within(environment_label, LEFT_COL_WIDTH, 0.5)
        environment_label.next_to(obstacles, DOWN, buff=0.2).set_x(ENV_CENTER[0])
        self.play(Write(environment_label), run_time=0.5)

        # --------------------------------------------------
        # LEFT COLUMN: heading, paths count, formula panel (sized to fit)
        # --------------------------------------------------
        mc_heading = Text("Monte Carlo Simulation", font_size=32, color=YELLOW)
        fit_within(mc_heading, LEFT_COL_WIDTH, 0.7)
        mc_heading.to_corner(UL, buff=0.35)

        paths_text = Text(f"Reflected paths per realization: N = {N_PATHS}", font_size=20)
        fit_within(paths_text, LEFT_COL_WIDTH, 0.4)
        paths_text.next_to(mc_heading, DOWN, aligned_edge=LEFT, buff=0.15)

        formula_panel = build_formula_panel()
        panel_top = paths_text.get_bottom()[1] - 0.25
        panel_floor = obstacles.get_top()[1] + 0.3   # stay clear of the environment
        fit_within(formula_panel, LEFT_COL_WIDTH, panel_top - panel_floor)
        formula_panel.next_to(paths_text, DOWN, aligned_edge=LEFT, buff=0.25)

        # --------------------------------------------------
        # TOP RIGHT: LOG-SCALE REALIZATION METER (exponential growth)
        # --------------------------------------------------
        mc_log = ValueTracker(0.0)  # log10(number of realizations)

        log_axis = NumberLine(
            x_range=[0, 4, 1], length=3.6, include_tip=False,
            tick_size=0.07, stroke_width=2,
        )
        log_ticks = VGroup(*[
            MathTex(f"10^{{{p}}}", font_size=20).next_to(log_axis.n2p(p), DOWN, buff=0.12)
            for p in range(5)
        ])
        log_title = Text(
            "Realizations (log scale)", font_size=18, color=GREY_A
        ).next_to(log_axis, UP, buff=0.15)
        log_group = VGroup(log_title, log_axis, log_ticks)
        log_group.to_edge(UP, buff=0.3).set_x(RIGHT_CENTER_X - 0.6)

        def make_mc_meter():
            v = mc_log.get_value()
            end = max(v, 0.02)
            col = log_meter_color(v)
            bar = Line(log_axis.n2p(0), log_axis.n2p(end))
            bar.set_stroke(color=[BLUE, col], width=8)
            marker = Dot(log_axis.n2p(end), radius=0.08, color=col)
            n_real = int(round(10 ** v))
            counter = Text(f"N = {n_real:,}", font_size=24).next_to(log_axis, RIGHT, buff=0.3)
            return VGroup(bar, marker, counter)

        mc_meter = always_redraw(make_mc_meter)

        # --------------------------------------------------
        # RIGHT: PHASOR (I/Q) PLOT, fixed size for the whole stage
        # --------------------------------------------------
        iq_axes = Axes(
            x_range=[-3, 3, 1],
            y_range=[-3, 3, 1],
            x_length=IQ_SIZE,
            y_length=IQ_SIZE,
            axis_config={"include_tip": False}
        )
        iq_axes.shift(IQ_CENTER - iq_axes.c2p(0, 0))

        iq_labels = iq_axes.get_axis_labels(
            x_label=MathTex(r"h_R = \text{Re}(h)", font_size=22, color=H_R_COLOR),
            y_label=MathTex(r"h_I = \text{Im}(h)", font_size=22, color=H_I_COLOR),
        )
        iq_plot_heading = Text("Phasor Plot for h", font_size=24)
        iq_plot_heading.next_to(iq_axes, UP, buff=0.3).align_to(iq_axes, LEFT)
        iq_group = VGroup(iq_axes, iq_labels, iq_plot_heading)

        # E[|h|^2] = sum(a_i^2) for random phases, so dividing by its square
        # root gives h a typical magnitude of ~1, which fits the [-3, 3] axes.
        H_NORM = np.sqrt(np.sum(np.square(channel.amplitudes)))

        def h_norm_coords(h):
            return h.real / H_NORM, h.imag / H_NORM

        def h_to_point(h):
            return iq_axes.c2p(*h_norm_coords(h))

        def make_phasor(point, color):
            return Arrow(
                iq_axes.c2p(0, 0), point, buff=0, color=color, stroke_width=3,
                max_tip_length_to_length_ratio=0.2,
                max_stroke_width_to_length_ratio=10,
            ).set_z_index(9)

        # Realization 1 (the channel already shown on screen)
        pt_first = h_to_point(channel.h)
        h_dot_current = Dot(pt_first, radius=0.05, color=c_first).set_z_index(10)

        # Phasor arrow + ring mark the CURRENT realization, in its colour
        phasor_arrow = make_phasor(pt_first, c_first)
        current_ring = Circle(radius=0.14, color=c_first, stroke_width=3).move_to(pt_first).set_z_index(11)

        # One container for every h dot, and their normalised (h_R, h_I) values
        h_dots = VGroup(h_dot_current)
        h_coords = [h_norm_coords(channel.h)]
        self.add(h_dots)

        with self.narrate("mc_setup"):
            self.play(Write(mc_heading), Write(paths_text))
            self.play(FadeIn(formula_panel, shift=UP * 0.2))
            self.play(Create(log_group), FadeIn(mc_meter))
            self.play(Create(iq_group))
            self.play(
                FadeIn(h_dot_current, scale=2),
                GrowArrow(phasor_arrow),
                Create(current_ring),
        )

        # --------------------------------------------------
        # MONTE CARLO LOOP: realizations 2 to 140, one by one.
        # Environment rays/scatterers and the new phasor dot share one colour.
        # --------------------------------------------------
        # Base schedule: 0.3 s per realization, halving every 10 steps
        MIN_STEP = 1.0 / config.frame_rate  # never shorter than one frame
        step_times = []
        step = 0.3
        for n in range(2, MC_PHASE1_END + 1):
            step_times.append(step)
            if n % 10 == 0:
                step = max(step * 0.5, MIN_STEP)

        with self.narrate("mc_loop") as tracker:
            # Stretch (never shrink) the schedule so the loop fills the narration
            stretch = max(1.0, 0.9 * remaining_time(tracker) / sum(step_times))
            for n in range(2, MC_PHASE1_END + 1):
                new_channel = RayleighChannel(
                    TX_POS, RX_POS, N_PATHS, FC, seed=RANDOM_SEED + n
                )
                new_channel.simulate()
                c = vibrant_color(n)

                frame_animations = [mc_log.animate.set_value(np.log10(n))]

                for k, s in enumerate(new_channel.scatterers):
                    t_pos = project_point_to_env(s)
                    frame_animations.append(Scatterer_points[k].animate.move_to(t_pos).set_fill(c, opacity=1.0))
                    frame_animations.append(tx_to_sctr[k].animate.put_start_and_end_on(tx_pos_new, t_pos).set_stroke(color=c))
                    frame_animations.append(sctr_to_rx[k].animate.put_start_and_end_on(t_pos, rx_pos_new).set_stroke(color=c))

                pt = h_to_point(new_channel.h)
                h_dot_new = Dot(pt, radius=0.045, color=c).set_z_index(10)
                h_dots.add(h_dot_new)
                h_coords.append(h_norm_coords(new_channel.h))
                frame_animations += [
                    FadeIn(h_dot_new, scale=2),
                    Transform(phasor_arrow, make_phasor(pt, c)),
                    current_ring.animate.move_to(pt).set_stroke(color=c),
                ]

                self.play(*frame_animations, run_time=step_times[n - 2] * stretch)

            self.wait(1)

        # --------------------------------------------------
        # ENVIRONMENT FADES; PHASOR PLOT STAYS EXACTLY WHERE IT IS
        # --------------------------------------------------
        left_hud = VGroup(paths_text, formula_panel)

        with self.narrate("mc_bursts") as tracker:
            self.play(
                FadeOut(tx),
                FadeOut(rx),
                Unwrite(tx_label),
                Unwrite(rx_label),
                FadeOut(Scatterer_points),
                FadeOut(tx_to_sctr),
                FadeOut(sctr_to_rx),
                FadeOut(obstacles),
                FadeOut(environment_label),
                FadeOut(phasor_arrow),
                FadeOut(current_ring),
                run_time=1.5)

            legend = Text(
                "Each dot = one realization of h\nColour = realization index",
                font_size=20, color=GREY_A, line_spacing=0.8,
            )
            fit_within(legend, LEFT_COL_WIDTH, 1.0)
            legend.next_to(formula_panel, DOWN, aligned_edge=LEFT, buff=0.5)
            self.play(FadeIn(legend, shift=UP * 0.2), run_time=0.6)

            # --------------------------------------------------
            # REMAINING REALIZATIONS (sub-sampled)
            # --------------------------------------------------
            phase2 = []  # (realization index, dot)
            for n in range(MC_PHASE1_END + 1, MC_MAX_REALIZATIONS + 1, MC_PHASE2_STEP):
                ch = RayleighChannel(TX_POS, RX_POS, N_PATHS, FC, seed=RANDOM_SEED + n)
                ch.simulate()
                dot = Dot(h_to_point(ch.h), radius=0.035, color=vibrant_color(n)).set_z_index(10)
                phase2.append((n, dot))
                h_coords.append(h_norm_coords(ch.h))

            # --------------------------------------------------
            # EXPONENTIAL GROWTH: realizations DOUBLE in every burst
            #    140 -> 280 -> 560 -> 1120 -> 2240 -> 4480 -> 10000
            # --------------------------------------------------
            edges = [MC_PHASE1_END]
            while edges[-1] < MC_MAX_REALIZATIONS:
                nxt = edges[-1] * 2
                if nxt * 2 > MC_MAX_REALIZATIONS:
                    nxt = MC_MAX_REALIZATIONS
                edges.append(nxt)

            burst_time = max(0.8, 0.9 * remaining_time(tracker) / max(len(edges) - 1, 1))

            for lo, hi in zip(edges[:-1], edges[1:]):
                batch = [d for n, d in phase2 if lo < n <= hi]
                factor = hi / lo
                factor_str = f"{factor:g}" if float(factor).is_integer() else f"{factor:.1f}"
                factor_tag = MathTex(rf"\times {factor_str}", font_size=30, color=YELLOW)
                factor_tag.next_to(log_axis, RIGHT, buff=0.3).shift(UP * 0.45)

                burst = [
                    mc_log.animate(rate_func=linear).set_value(np.log10(hi)),
                    FadeIn(factor_tag, shift=UP * 0.25, rate_func=there_and_back),
                ]
                if batch:
                    burst.append(LaggedStart(
                        *[FadeIn(d, scale=1.8) for d in batch],
                        lag_ratio=min(0.05, 3.0 / len(batch)),
                    ))
                self.play(*burst, run_time=burst_time)
                self.remove(factor_tag)
                h_dots.add(*batch)  # keeps the same order as h_coords

            self.wait(1)

        # --------------------------------------------------
        # 3D: CAMERA TILTS, PLOT GLIDES SO THE BELL STAYS ON THE RIGHT
        # --------------------------------------------------
        mc_meter.clear_updaters()
        self.play(FadeOut(log_group), FadeOut(mc_meter), FadeOut(legend), run_time=0.6)

        # Left column stays flat on screen
        self.add_fixed_in_frame_mobjects(mc_heading, left_hud)

        # World point that the tilted camera shows at BELL_SCREEN_POS
        bell_world = world_point_for_screen(BELL_SCREEN_POS, CAM_PHI, CAM_THETA, CAM_ZOOM)
        iq_world = VGroup(iq_group, h_dots)

        with self.narrate("bell"):
            self.move_camera(
                phi=CAM_PHI,
                theta=CAM_THETA,
                zoom=CAM_ZOOM,
                added_anims=[iq_world.animate.shift(bell_world - iq_axes.c2p(0, 0))],
                run_time=2.5,
            )

            # --------------------------------------------------
            # 3D AXES & GAUSSIAN PDF SURFACE (same scale as the phasor plot)
            # --------------------------------------------------
            iq_unit = np.linalg.norm(iq_axes.c2p(1, 0) - iq_axes.c2p(0, 0))

            # Empirical E[|h|^2] of the plotted (normalised) samples = sigma^2
            coords = np.array(h_coords)
            sigma2 = float(np.mean(coords[:, 0] ** 2 + coords[:, 1] ** 2))

            def gaussian_pdf(u, v):
                # h_R, h_I ~ N(0, sigma^2/2) -> p = 1/(pi sigma^2) exp(-(u^2+v^2)/sigma^2)
                return np.exp(-(u ** 2 + v ** 2) / sigma2) / (np.pi * sigma2)

            pdf_peak = 1.0 / (np.pi * sigma2)
            z_max = 1.25 * pdf_peak

            axes_3d = ThreeDAxes(
                x_range=[-3, 3, 1],
                y_range=[-3, 3, 1],
                z_range=[0, z_max, z_max / 4],
                x_length=6 * iq_unit,
                y_length=6 * iq_unit,
                z_length=3.2,
            )
            axes_3d.shift(iq_axes.c2p(0, 0) - axes_3d.c2p(0, 0, 0))

            gaussian_surface = Surface(
                lambda u, v: axes_3d.c2p(u, v, gaussian_pdf(u, v)),
                u_range=[-3, 3],
                v_range=[-3, 3],
                resolution=(40, 40),
            )
            # Height-based colour map: deep purple tails -> red peak
            gaussian_surface.set_fill_by_value(
                axes=axes_3d,
                colorscale=[
                    (PURPLE_E, 0.0),
                    (BLUE, 0.15 * pdf_peak),
                    (TEAL, 0.35 * pdf_peak),
                    (GREEN, 0.55 * pdf_peak),
                    (YELLOW, 0.75 * pdf_peak),
                    (ORANGE, 0.9 * pdf_peak),
                    (RED, pdf_peak),
                ],
                axis=2,
            )
            gaussian_surface.set_fill(opacity=0.6)
            gaussian_surface.set_stroke(WHITE, width=0.25, opacity=0.25)

            # --------------------------------------------------
            # 3D AXIS LABELS: follow the spinning axes, always face the camera
            # --------------------------------------------------
            z_label = MathTex(r"p(", r"h_R", r",\,", r"h_I", r")", font_size=30)
            z_label[1].set_color(H_R_COLOR)
            z_label[3].set_color(H_I_COLOR)
            axis_labels_3d = VGroup(
                MathTex(r"h_R", font_size=34, color=H_R_COLOR),
                MathTex(r"h_I", font_size=34, color=H_I_COLOR),
                z_label,
            )
            bell_origin = axes_3d.c2p(0, 0, 0)  # the spin keeps this point fixed

            def place_axis_labels(group):
                axes_list = (axes_3d.x_axis, axes_3d.y_axis, axes_3d.z_axis)
                for label, axis in zip(group, axes_list):
                    end = axis.get_end()
                    label.move_to(end + 0.45 * normalize(end - bell_origin))

            place_axis_labels(axis_labels_3d)
            # Register each label separately so each keeps its own centre
            self.add_fixed_orientation_mobjects(*axis_labels_3d)
            self.remove(*axis_labels_3d)
            axis_labels_3d.add_updater(place_axis_labels)

            self.play(
                FadeOut(iq_group),  # removes 2D axes, leaves the dots
                Create(axes_3d),
                Create(gaussian_surface),
                FadeIn(axis_labels_3d),
                run_time=2.5
            )

            # Lift every phasor point onto the bell so the samples sit on the PDF
            h_dots.generate_target()
            for dot_t, (x, y) in zip(h_dots.target, h_coords):
                dot_t.scale(0.85)
                dot_t.move_to(axes_3d.c2p(x, y, gaussian_pdf(x, y) + 0.004))
            self.play(MoveToTarget(h_dots), run_time=2.5)

        # --------------------------------------------------
        # SPIN THE BELL ABOUT ITS OWN Z AXIS (camera / view stays fixed)
        # --------------------------------------------------
        bell_group = VGroup(axes_3d, gaussian_surface, h_dots)
        bell_axis_point = axes_3d.c2p(0, 0, 0)

        def spin_bell(mob, dt):
            mob.rotate(BELL_SPIN_RATE * dt, axis=OUT, about_point=bell_axis_point)

        # Register the group itself so its updater runs every frame
        self.remove(axes_3d, gaussian_surface, h_dots)
        self.add(bell_group)
        bell_group.add_updater(spin_bell)
        self.wait(2)

        # --------------------------------------------------
        # LEFT COLUMN: STEP-BY-STEP DERIVATION (sized to fit the column)
        # --------------------------------------------------
        summary_title = Text("Rayleigh Channel Distribution", font_size=30, color=YELLOW)

        def derivation_step(label, *formulas, color=WHITE):
            # Tex (not Text) so inline maths like $\vartheta$ renders with LaTeX
            text = Tex(label, font_size=26, color=GREY_A)
            maths = VGroup(*[MathTex(f, font_size=26, color=color) for f in formulas])
            maths.arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            group = VGroup(text, maths).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            maths.shift(RIGHT * 0.3)
            return group

        steps = [
            derivation_step(
                r"1. Sum of $N$ random phasors",
                r"h=\sum_{i=1}^{N} a_i\, e^{j\phi_i} = h_R + j\,h_I",
            ),
            derivation_step(
                r"2. Central Limit Theorem ($N$ large, phases uniform)",
                r"h_R,\ h_I \sim \mathcal{N}\!\left(0,\tfrac{\sigma^2}{2}\right)\ \text{i.i.d.}",
            ),
            derivation_step(
                r"3. Joint 2D Gaussian (the bell)",
                r"p(h_R,h_I)=\frac{1}{\pi\sigma^2}\,e^{-\frac{h_R^2+h_I^2}{\sigma^2}}",
            ),
            derivation_step(
                r"4. Polar form (Jacobian $|J| = \rho$)",
                r"h_R=\rho\cos\vartheta,\quad h_I=\rho\sin\vartheta",
                r"\Rightarrow\ p(\rho,\vartheta)=\frac{\rho}{\pi\sigma^2}\,e^{-\rho^2/\sigma^2}",
            ),
            derivation_step(
                r"5. Integrate over $\vartheta \in [0, 2\pi)$, with $\rho = |h|$",
                r"f_{|h|}(\rho) = \frac{2\rho}{\sigma^2}\, e^{-\frac{\rho^2}{\sigma^2}},\quad \rho \ge 0",
                color=GREEN_B,
            ),
        ]

        conclusion = VGroup(summary_title, *steps).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        fit_within(conclusion, LEFT_COL_WIDTH, 7.3)
        conclusion.to_corner(UL, buff=0.35)

        # Lock to frame without prematurely adding to scene
        self.add_fixed_in_frame_mobjects(summary_title, *steps)
        self.remove(summary_title, *steps)

        with self.narrate("derive_intro"):
            self.play(
                FadeOut(left_hud),
                FadeOut(mc_heading),
                Write(summary_title),
                run_time=1.2
            )
        for k, step in enumerate(steps, start=1):
            with self.narrate(f"step_{k}"):
                self.play(Write(step), run_time=1.5)

        with self.narrate("outro"):
            self.wait(2)
        self.wait(2)
        bell_group.remove_updater(spin_bell)
        axis_labels_3d.remove_updater(place_axis_labels)
