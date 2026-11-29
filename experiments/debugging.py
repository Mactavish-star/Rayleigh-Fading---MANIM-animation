from manim import *
from PIL import Image
import numpy as np
from numba import njit, prange
from random import randint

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
for point in channel.scatterers:
    dot = Dot(point,radius=0.06)
    Scatterer_points.add(dot)

Scatterer_label = Text(f"{N_PATHS} scattering points assumed", font_size=16)
Scatterer_label.to_edge(DOWN) #move to the upper right corner of the region of scattering

#Multipath Rays
tx_to_sctr = VGroup()
sctr_to_rx = VGroup()

#Create all sorts of vectors from here
for scatterer in channel.scatterers:
    ray1 = Line(TX_POS,scatterer,stroke_width=2,stroke_opacity=0.4)
    ray2 = Line(scatterer,RX_POS,stroke_width=2,stroke_opacity=0.4)
    tx_to_sctr.add(ray1)
    sctr_to_rx.add(ray2)

print("TX to scatterers:", len(channel.scatterers))
print("Scatterers to RX:", len(sctr_to_rx))

#Showing the path length label
distance_text = Text("Each path possibly has a different distance",font_size=20)
distance_text.next_to(obstacles,DOWN)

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

        self.wait(1)
        self.play(FadeOut(title),run_time=0.5)
        self.play(Unwrite(los_label),run_time=0.2)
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

        #Time to put the scattering points here

        # First Scattered Ray here
        i = 0
        self.play(Create(tx_to_sctr[i]),run_time=0.3)
        self.play(FadeIn(Scatterer_points[i]),run_time=0.2)
        self.play(Create(sctr_to_rx[i]),run_time=0.3)
        ray_label = MathTex(
            r"\text{The Received Signal: }",
            f"h_{i+1} = a_{i+1} e^{{j\\phi_{i+1}}}",
            font_size=30
        ).next_to(obstacles,DOWN)
        self.play(Write(ray_label))

        # More scattered rays
        intermediate_n = 5
        for j in range(intermediate_n):
            i += 1
            self.play(Create(tx_to_sctr[i]),run_time=0.3)
            self.play(FadeIn(Scatterer_points[i]),run_time=0.2)
            self.play(Create(sctr_to_rx[i]),run_time=0.3)
            new_label = MathTex(
                r"\text{The Received Signal: }",
                f"h = \\sum_{{i=1}}^{{{i+1}}} a_i e^{{j\\phi_i}}",
                font_size=30
            ).next_to(obstacles,DOWN)
            self.play(Transform(ray_label,new_label),run_time = 0.5)

        self.wait(3)

        remaining_scatter_points = VGroup(*[Scatterer_points[k] for k in range(i+1,N_PATHS)])
        remaining_tx_lines = VGroup(*[tx_to_sctr[k] for k in range(i+1,N_PATHS)])
        remaining_rx_lines = VGroup(*[sctr_to_rx[k] for k in range(i+1,N_PATHS)])

        final_label = MathTex(
                r"\text{The Received Signal: }",
                f"h = \\sum_{{i=1}}^{{{N_PATHS}}} a_i e^{{j\\phi_i}}",
                font_size=30
            ).next_to(obstacles,DOWN)

        # animate all 97 remaining paths
        self.play(
            LaggedStart(*[Create(line) for line in remaining_tx_lines],lag_ratio=0.05),
            LaggedStart(*[FadeIn(pt) for pt in remaining_scatter_points],lag_ratio=0.05),
            LaggedStart(*[Create(line) for line in remaining_rx_lines],lag_ratio=0.05),
            run_time = 2.0
        )
        self.play(Transform(new_label,final_label))
        i = N_PATHS-1

        self.wait(3)
        self.remove(ray_label)
        self.remove(new_label)
        self.play(FadeOut(final_label))
        self.play(Write(distance_text))
        self.wait(2)

        self.play(
            FadeOut(distance_text),
            FadeOut(tx_to_sctr),
            FadeOut(sctr_to_rx),
            FadeOut(Scatterer_points),
            FadeOut(Scatterer_label),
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

_DEFAULT_SCALE = 5.5 / 12.0  # 0.4583333333333333
_DEFAULT_X_CENTER = 3.25  # (0.5 + 6.0) / 2.0

#Projection for point
NEW_SCALE = 0.4583333333333333
NEW_CENTER = np.array([3.25,0.0,0.0])  # must match x_center used by the projection helpers
@njit(parallel=True, fastmath=True)
def project_points_batch_numba(pts, scale=0.4583333333333333, x_center=3.25):
  """Numba JIT-compiled parallel batch projection function.

  Uniformly scales X and Y dimensions and shifts X to target bounds.
  Compatible with Manim's `vgroup.apply_points_function()` and NumPy point
  clouds.

  Parameters
  ----------
  pts : np.ndarray
      Array of coordinates with shape (N, 3) or (N, 2).
  scale : float
      Uniform scale factor for X and Y dimensions (default: 5.5 / 12.0).
  x_center : float
      Target X center offset (default: 3.25).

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
    out[i, 1] = scale * pts[i, 1]
    if dim > 2:
      out[i, 2] = pts[i, 2]

  return out

@njit(fastmath=True)
def project_point_numba(point, scale=0.4583333333333333, x_center=3.25):
  """Projects a single 3D vector (for TX / RX positions)."""
  return np.array(
      [
          x_center + scale * point[0],
          scale * point[1],
          point[2] if len(point) > 2 else 0.0,
      ],
      dtype=np.float64,
  )


class Scene1(ThreeDScene):
    def construct(self):
        """
        Create an Introduction to the video
        Title: Rayleigh Fading Channel
        Prepare for the next slide transition
        """
        #Title Page
        self.play(Write(title),run_time=1)
        self.wait(3)

        #Prepare for next scene's by transition
        self.play(title.animate.to_edge(UP).scale(0.5), run_time=0.1)

        """
        Scene 1:
        Consider Transmitter and Receiver where they send and receive signals
        """

        #Sequence for playing the scene 1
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

        #Preparation for the transition to the next scene
        self.wait(1)
        self.play(FadeOut(title),run_time=0.5)
        self.play(Unwrite(los_label),FadeOut(los),run_time=0.5)

        """
        Setting a dense environment. Here in this case is a city environment in middle of Transmitter and Receiver.
        You will expect a lot of obstacles in middle of it.
        """

        self.play(FadeIn(obstacles),run_time=1)
        self.play(Write(obstacle_label),run_time=0.5)

        #Time to put the scattering points here

        # First Scattered Ray here
        i = 0
        self.play(Create(tx_to_sctr[i]),run_time=0.3)
        self.play(FadeIn(Scatterer_points[i]),run_time=0.2)
        self.play(Create(sctr_to_rx[i]),run_time=0.3)
        ray_label = MathTex(
            r"\text{The Received Signal: }",
            f"h_{i+1} = a_{i+1} e^{{j\\phi_{i+1}}}",
            font_size=30
        ).next_to(obstacles,DOWN)
        self.play(Write(ray_label))

        # More scattered rays
        intermediate_n = 5
        for j in range(intermediate_n):
            i += 1
            self.play(Create(tx_to_sctr[i]),run_time=0.3)
            self.play(FadeIn(Scatterer_points[i]),run_time=0.2)
            self.play(Create(sctr_to_rx[i]),run_time=0.3)
            new_label = MathTex(
                r"\text{The Received Signal: }",
                f"h = \\sum_{{i=1}}^{{{i+1}}} a_i e^{{j\\phi_i}}",
                font_size=30
            ).next_to(obstacles,DOWN)
            self.play(Transform(ray_label,new_label),run_time = 0.5)

        self.wait(3)

        remaining_scatter_points = VGroup(*[Scatterer_points[k] for k in range(i+1,N_PATHS)])
        remaining_tx_lines = VGroup(*[tx_to_sctr[k] for k in range(i+1,N_PATHS)])
        remaining_rx_lines = VGroup(*[sctr_to_rx[k] for k in range(i+1,N_PATHS)])

        final_label = MathTex(
                r"\text{The Received Signal: }",
                f"h = \\sum_{{i=1}}^{{{N_PATHS}}} a_i e^{{j\\phi_i}}",
                font_size=30
            ).next_to(obstacles,DOWN)

        # animate all 97 remaining paths
        self.play(
            LaggedStart(*[Create(line) for line in remaining_tx_lines],lag_ratio=0.05),run_time=(2*(2/5)))
        self.play(
            LaggedStart(*[FadeIn(pt) for pt in remaining_scatter_points],lag_ratio=0.05),run_time=(2*(1/5)))
        self.play(
            LaggedStart(*[Create(line) for line in remaining_rx_lines],lag_ratio=0.05),run_time=(2*(2/5)))
        
        # ray_label is the object actually on screen, so transform *it*
        self.play(Transform(ray_label, final_label))
        i = N_PATHS-1

        self.wait(3)
        self.play(FadeOut(ray_label))
        self.play(Write(distance_text))
        self.wait(2)

        self.play(
            FadeOut(distance_text),
            FadeOut(obstacle_label)
        )

        tx_pos_new = np.array([0.5, 0.0, 0.0])
        rx_pos_new = np.array([6.0, 0.0, 0.0])

        # 1. Pre-calculate the projected position of each scatterer
        target_sctr_positions = [
            project_point_numba(dot.get_center()) for dot in Scatterer_points
        ]

        # 2. Line animations for tx -> scatterer and scatterer -> rx
        line_animations = []
        for k in range(len(Scatterer_points)):
            target_pos = target_sctr_positions[k]
            line_animations.append(
                tx_to_sctr[k].animate.put_start_and_end_on(tx_pos_new, target_pos)
            )
            line_animations.append(
                sctr_to_rx[k].animate.put_start_and_end_on(target_pos, rx_pos_new)
            )

        # 3. Animate everything at once (no updaters: they fight with .animate)
        self.play(
            rx.animate.move_to(rx_pos_new).scale(NEW_SCALE),
            tx.animate.move_to(tx_pos_new).scale(NEW_SCALE),
            rx_label.animate.scale(NEW_SCALE).next_to(rx_pos_new, DOWN, buff=0.15),
            tx_label.animate.scale(NEW_SCALE).next_to(tx_pos_new, DOWN, buff=0.15),
            Scatterer_points.animate.apply_points_function_about_point(
                project_points_batch_numba, about_point=ORIGIN
            ),
            obstacles.animate.move_to(NEW_CENTER).scale(NEW_SCALE),
            *line_animations,
            run_time=2.0,
        )

        """
        Transitioning to next scene, which is adding h to the scenarios
        """
        environment_label = Text("Simulation Environment",font_size=25,color=GREEN).next_to(obstacles,DOWN*1.2)
        self.play(Write(environment_label),run_time = 0.5)
        SCENARIO = 1
        scenario_text = Text(f"Scenario {SCENARIO}", font_size=36, color=YELLOW).to_corner(UL)
        paths_text = Text(f"Number of paths (reflected): N = {N_PATHS}", font_size=24).next_to(scenario_text, DOWN, aligned_edge=LEFT)

        math_eq1 = MathTex(f"h = \\sum_{{i=1}}^{{N}} a_i e^{{-j\\theta_i}} = X + jY (N = {N_PATHS})",font_size=30).next_to(paths_text, DOWN*0.4, buff=0.5).align_to(scenario_text, LEFT)

        # --------------------------------------------------
        # I/Q PLANE ON THE BOTTOM LEFT
        # --------------------------------------------------
        iq_axes = Axes(
            x_range=[-3, 3, 1],
            y_range=[-3, 3, 1],
            x_length=4,
            y_length=4,
            axis_config={"include_tip": False}
        ).to_corner(DL)

        iq_labels = iq_axes.get_axis_labels(
            x_label=MathTex(r"\text{Re}(h)", font_size=20),
            y_label=MathTex(r"\text{Im}(h)", font_size=20),
        )
        iq_plot_heading = Text("Phasor Plot for h",font_size=24).next_to(math_eq1,DOWN*0.8).align_to(scenario_text,LEFT)
        iq_group = VGroup(iq_axes, iq_labels, iq_plot_heading)

        # E[|h|^2] = sum(a_i^2) for random phases, so dividing by its square
        # root gives h a typical magnitude of ~1, which fits the [-3, 3] axes.
        # (Dividing by sqrt(N_PATHS) was far too small: a_i ~ 1/distance.)
        H_NORM = np.sqrt(np.sum(np.square(channel.amplitudes)))

        def h_to_point(h):
            return iq_axes.c2p(h.real / H_NORM, h.imag / H_NORM)

        # Scenario 1 dot (the channel already shown on screen)
        h_dot_current = Dot(
            h_to_point(channel.h), radius=0.04, color=BLUE
        ).set_z_index(10)

        # One container for every h dot (handy for the next scene)
        h_dots = VGroup(h_dot_current)
        self.add(h_dots)

        self.play(Write(scenario_text), Write(paths_text))
        self.play(Write(math_eq1))
        self.play(Create(iq_group))
        self.play(FadeIn(h_dot_current))

        # --------------------------------------------------
        # MONTE CARLO LOOP: scenarios 2 to 50 (single loop)
        # --------------------------------------------------
        STEP_TIME = 0.3  # seconds per scenario, tweak to taste

        for n in range(2, 141):
            # A. New channel; simulate() fills in scatterers and h
            new_channel = RayleighChannel(
                TX_POS, RX_POS, N_PATHS, FC, seed=RANDOM_SEED + n
            )
            new_channel.simulate()

            frame_animations = []

            # B. Scenario counter
            new_scenario_text = Text(
                f"Scenario {n}", font_size=36, color=YELLOW
            ).to_corner(UL)
            frame_animations.append(Transform(scenario_text, new_scenario_text))

            # C. Move scatterers and both ray segments to the new positions
            for k, s in enumerate(new_channel.scatterers):
                t_pos = project_point_numba(np.asarray(s, dtype=np.float64))
                frame_animations.append(Scatterer_points[k].animate.move_to(t_pos))
                frame_animations.append(tx_to_sctr[k].animate.put_start_and_end_on(tx_pos_new, t_pos))
                frame_animations.append(sctr_to_rx[k].animate.put_start_and_end_on(t_pos, rx_pos_new))

            # D. New point on the I/Q plane
            h_dot_new = Dot(
                h_to_point(new_channel.h), radius=0.04, color=BLUE
            ).set_z_index(10)
            h_dots.add(h_dot_new)  # container is already in the scene
            frame_animations.append(FadeIn(h_dot_new))

            self.play(*frame_animations, run_time=STEP_TIME)

            if n%10==0:
                STEP_TIME *= 0.5

        self.wait(1)

        # --------------------------------------------------
        # 1. FADE OUT SIMULATION & CENTER/ENLARGE I/Q PLOT
        # --------------------------------------------------
        # Group all right-side simulation elements for fadeout

        # Reposition left-side equations to fit cleanly in the UL corner
        left_hud = VGroup(paths_text, math_eq1)
        
        # Combine I/Q plot components and dots into a single VGroup
        iq_full = VGroup(iq_group, h_dots)

        # Simultaneously fade out simulation, re-align left math, and move/scale I/Q plot
        self.play(
            FadeOut(tx),
            FadeOut(rx),
            Unwrite(tx_label),
            Unwrite(rx_label),
            FadeOut(Scatterer_points),
            FadeOut(tx_to_sctr),
            FadeOut(sctr_to_rx),
            FadeOut(obstacles),
            FadeOut(environment_label),run_time=1.5)
        self.play(
            left_hud.animate.shift(DOWN * 0.9),
            iq_full.animate.move_to(RIGHT * 1.2).scale(1.4),
            run_time=1.0
        )

        # --------------------------------------------------
        # 2. GENERATE SCENARIOS USING RayleighChannel
        # --------------------------------------------------
        extra_dots = VGroup()
        
        # Step through scenario seeds up to 5000 using your RayleighChannel class
        for n in range(141, 10001, 8):
            ch = RayleighChannel(TX_POS, RX_POS, N_PATHS, FC, seed=RANDOM_SEED + n)
            ch.simulate()
            
            # Map exact simulated channel phasor to I/Q plane coordinates
            dot_pt = h_to_point(ch.h)
            extra_dots.add(Dot(dot_pt, radius=0.035, color=BLUE).set_z_index(10))

        # --------------------------------------------------
        # 3. SKYROCKET COUNTER TO 5000 (IN 3 SECONDS)
        # --------------------------------------------------
        scenario_tracker = ValueTracker(140)

        # Frame-by-frame text update callback
        def update_scenario_counter(m):
            val = int(scenario_tracker.get_value())
            m.become(Text(f"Scenario {val}", font_size=36, color=YELLOW).to_corner(UL))

        scenario_text.add_updater(update_scenario_counter)

        # Animate scenario counter explosion and stream in Rayleigh dots synchronously
        self.play(
            scenario_tracker.animate.set_value(10000),
            LaggedStartMap(FadeIn, extra_dots, lag_ratio=0.002),
            run_time=5.0,
            rate_func=linear
        )

        # Clean up updater and register all generated dots into h_dots container
        scenario_text.remove_updater(update_scenario_counter)
        h_dots.add(*extra_dots)

        self.wait(1)

        # --------------------------------------------------
        # 1. LOCK HUD ELEMENTS TO SCREEN & SETUP 3D CAMERA
        # --------------------------------------------------
        # Lock existing text to screen before moving camera so they don't distort
        self.add_fixed_in_frame_mobjects(scenario_text, left_hud)

        self.move_camera(
            phi=68 * DEGREES, 
            theta=-45 * DEGREES, 
            zoom=0.85, 
            run_time=2.5
        )

        # --------------------------------------------------
        # 2. CONSTRUCT 3D AXES & GAUSSIAN PDF SURFACE
        # --------------------------------------------------
        axes_3d = ThreeDAxes(
            x_range=[-3, 3, 1],
            y_range=[-3, 3, 1],
            z_range=[0, 0.6, 0.1],
            x_length=6.0,
            y_length=6.0,
            z_length=2.8,
        ).move_to(iq_full.get_center())

        sigma = 0.75
        gaussian_surface = Surface(
            lambda u, v: axes_3d.c2p(
                u, v, 
                (1.0 / (2 * np.pi * sigma**2)) * np.exp(-(u**2 + v**2) / (2 * sigma**2))
            ),
            u_range=[-3, 3],
            v_range=[-3, 3],
            resolution=(32, 32)
        )
        gaussian_surface.set_style(fill_opacity=0.65, stroke_color=TEAL_A, stroke_width=0.3)
        gaussian_surface.set_fill_by_checkerboard(BLUE_C, BLUE_E, opacity=0.65)

        # Fade out 2D axes while creating 3D axes to prevent visual clashing
        self.play(
            FadeOut(iq_group), # Removes 2D axes, leaves the dots
            Create(axes_3d),
            Create(gaussian_surface),
            run_time=2.5
        )

        self.begin_ambient_camera_rotation(rate=0.10)
        self.wait(2)

        # --------------------------------------------------
        # 3. FINAL CONCLUSION STATEMENTS & THEORY PROOF
        # --------------------------------------------------
        summary_title = Text("Rayleigh Channel Formation", font_size=28, color=YELLOW)
        step1 = MathTex(r"\text{1. Central Limit Theorem: } X, Y \sim \mathcal{N}\left(0, \sigma^2\right)", font_size=20)
        step2 = MathTex(r"\text{2. Joint 2D Gaussian: } p(x,y) = \frac{1}{2\pi\sigma^2}e^{-\frac{x^2+y^2}{2\sigma^2}}", font_size=20)
        step3 = MathTex(r"\text{3. Envelope } |h| = \sqrt{X^2 + Y^2} \implies \text{Rayleigh PDF:}", font_size=20)
        rayleigh_pdf = MathTex(r"f(|h|) = \frac{|h|}{\sigma^2} e^{-\frac{|h|^2}{2\sigma^2}}, \quad |h| \ge 0", font_size=22, color=GREEN_B)

        conclusion_hud = VGroup(
            summary_title, step1, step2, step3, rayleigh_pdf
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_corner(UL).shift(RIGHT * 0.2)

        # Lock to frame without prematurely adding to scene
        self.add_fixed_in_frame_mobjects(*conclusion_hud)
        self.remove(*conclusion_hud)

        self.play(
            FadeOut(left_hud),
            FadeOut(scenario_text),
            Write(summary_title),
            run_time=1.2
        )
        self.play(Write(step1), run_time=1.5)
        self.play(Write(step2), run_time=1.5)
        self.play(Write(step3), Write(rayleigh_pdf), run_time=2.0)

        self.wait(5)
        self.stop_ambient_camera_rotation()