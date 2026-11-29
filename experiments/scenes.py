from manim import *
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

N_PATHS = 100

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


# ============================================================
# CHANNEL MODEL
# ============================================================

class RayleighChannel:

    def __init__(
        self,
        tx_position,
        rx_position,
        n_paths,
        carrier_frequency,
        seed=0
    ):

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


    # --------------------------------------------------------
    # Generate scatterers
    # --------------------------------------------------------

    def generate_scatterers(self):

        self.scatterers = []

        for _ in range(self.n_paths):

            x = self.rng.uniform(-3.5, 3.5)
            y = self.rng.uniform(-3.0, 3.0)

            point = np.array([x, y, 0.0])

            self.scatterers.append(point)

        return self.scatterers


    # --------------------------------------------------------
    # Calculate total path length
    #
    # TX -> scatterer -> RX
    # --------------------------------------------------------

    def calculate_path_lengths(self):

        self.path_lengths = []

        for scatterer in self.scatterers:

            d1 = np.linalg.norm(
                self.tx - scatterer
            )

            d2 = np.linalg.norm(
                scatterer - self.rx
            )

            total_distance = d1 + d2

            self.path_lengths.append(total_distance)

        return self.path_lengths


    # --------------------------------------------------------
    # Propagation delay
    # --------------------------------------------------------

    def calculate_delays(self):

        self.delays = []

        for distance in self.path_lengths:

            delay = distance / self.c

            self.delays.append(delay)

        return self.delays


    # --------------------------------------------------------
    # Calculate phase
    #
    # phi = -2*pi*d/lambda
    # --------------------------------------------------------

    def calculate_phases(self):
        self.phases = []
        for distance in self.path_lengths:
            phase = -2 * np.pi * distance / self.wavelength
            self.phases.append(phase)

        return self.phases


    # --------------------------------------------------------
    # Amplitude model
    #
    # Simplified distance attenuation
    # --------------------------------------------------------

    def calculate_amplitudes(self):
        self.amplitudes = []
        for distance in self.path_lengths:
            amplitude = 1.0 / distance
            self.amplitudes.append(amplitude)
        return self.amplitudes

    # --------------------------------------------------------
    # Complex path coefficients
    #
    # h_i = a_i exp(j phi_i)
    # --------------------------------------------------------

    def calculate_path_coefficients(self):

        self.path_coefficients = []

        for amplitude, phase in zip(
            self.amplitudes,
            self.phases
        ):

            h_i = (
                amplitude
                * np.exp(1j * phase)
            )

            self.path_coefficients.append(h_i)

        return self.path_coefficients


    # --------------------------------------------------------
    # Total channel coefficient
    #
    # h = sum(h_i)
    # --------------------------------------------------------

    def calculate_channel(self):

        self.h = sum(
            self.path_coefficients
        )

        return self.h


    # --------------------------------------------------------
    # Run entire calculation
    # --------------------------------------------------------

    def simulate(self):

        self.generate_scatterers()

        self.calculate_path_lengths()

        self.calculate_delays()

        self.calculate_phases()

        self.calculate_amplitudes()

        self.calculate_path_coefficients()

        self.calculate_channel()

        return self.h


# ============================================================
# MANIM SCENE
# ============================================================

class RayleighChannelBuild(Scene):

    def construct(self):

        # ----------------------------------------------------
        # TITLE
        # ----------------------------------------------------

        title = Text("Building a Rayleigh Fading Channel", font_size=64)
        self.play(Write(title), run_time = 1)
        self.wait(3)

        self.play(title.animate.to_edge(UP).scale(0.5),run_time = 0.1)

        # ----------------------------------------------------
        # CREATE CHANNEL MODEL
        # ----------------------------------------------------

        channel = RayleighChannel(
            TX_POS,
            RX_POS,
            N_PATHS,
            FC,
            RANDOM_SEED
        )

        channel.simulate()

        # ----------------------------------------------------
        # TRANSMITTER
        # ----------------------------------------------------

        tx = Dot(TX_POS, radius=0.12, color=BLUE)

        tx_label = Text("TX", font_size=24)

        tx_label.next_to(tx, DOWN)

        # ----------------------------------------------------
        # RECEIVER
        # ----------------------------------------------------

        rx = Dot(RX_POS, radius=0.12, color=GREEN)

        rx_label = Text("RX", font_size=24)

        rx_label.next_to(rx, DOWN)

        self.play(
            FadeIn(tx),
            Write(tx_label),
            FadeIn(rx),
            Write(rx_label)
        )

        self.wait(1)

        # ====================================================
        # DIRECT PATH
        # ====================================================

        los = DashedLine(
            TX_POS,
            RX_POS,
            dash_length=0.15
        )

        los_label = Text(
            "Direct LOS path",
            font_size=20
        )

        los_label.next_to(
            los,
            UP
        )

        self.play(
            Create(los),
            Write(los_label)
        )

        self.wait(1)

        # ====================================================
        # OBSTACLES / SCATTERING REGION
        # ====================================================

        region = Rectangle(
            width=7,
            height=6,
            stroke_opacity=0.3
        )

        region.move_to(
            ORIGIN
        )

        region_label = Text(
            "Scattering region",
            font_size=20
        )

        region_label.next_to(
            region,
            UP
        )

        #remove the title so that it wouldn't be an hassle
        self.play(Unwrite(title))

        self.play(
            Create(region),
            Write(region_label)
        )

        self.wait(3)

        # ====================================================
        # BLOCK LOS
        # ====================================================

        obstacle = ImageMobject("./image_reference/urban-negative.jpg").scale(2.5)

        obstacle.move_to(
            ORIGIN
        )

        obstacle_label = Text(
            "City environment",
            font_size=20
        )

        obstacle_label.next_to(
            obstacle,
            UP
        )

        self.play(
            FadeIn(obstacle),
            Write(obstacle_label)
        )

        self.wait(2)

        self.play(
            los.animate.set_opacity(0.1),
            los_label.animate.set_opacity(0.2)
        )

        self.wait(3)

        # ====================================================
        # SCATTERERS
        # ====================================================

        scatterer_dots = VGroup()

        for point in channel.scatterers:

            dot = Dot(
                point,
                radius=0.06
            )

            scatterer_dots.add(dot)

        scatterer_label = Text(
            f"{N_PATHS} scattering paths",
            font_size=20
        )

        scatterer_label.to_corner(
            UR
        )

        self.play(
            LaggedStart(
                *[
                    FadeIn(dot)
                    for dot in scatterer_dots
                ],
                lag_ratio=0.05
            ),
            Write(scatterer_label)
        )

        self.wait(1)

        # ====================================================
        # MULTIPATH RAYS
        # ====================================================

        paths_tx_sctr = VGroup()
        paths_sctr_rx = VGroup()

        for scatterer in channel.scatterers:

            ray1 = Line(
                TX_POS,
                scatterer,
                stroke_width=2
            )

            ray2 = Line(
                scatterer,
                RX_POS,
                stroke_width=2
            )

            paths_tx_sctr.add(ray1)
            paths_sctr_rx.add(ray2)

        self.play(
            LaggedStart(
                *[
                    Create(path_i)
                    for path_i in paths_tx_sctr
                ],
                lag_ratio=0.05
            ),
            run_time=2
        )

        self.play(
            LaggedStart(
                *[
                    Create(path_j)
                    for path_j in paths_sctr_rx
                ],
                lag_ratio=0.05
            ),
            run_time=2
        )

        self.wait(1)

        # ====================================================
        # SHOW PATH LENGTH
        # ====================================================

        distance_text = Text(
            "Each path has a different distance",
            font_size=22
        )

        distance_text.to_edge(
            DOWN
        )

        self.play(
            Write(distance_text)
        )

        self.wait(2)

        # ====================================================
        # MOVE TO PHASOR VIEW
        # ====================================================

        self.play(
            FadeOut(region),
            FadeOut(region_label),
            FadeOut(obstacle),
            FadeOut(obstacle_label),
            FadeOut(paths_sctr_rx),
            FadeOut(paths_tx_sctr),
            FadeOut(scatterer_dots),
            FadeOut(scatterer_label),
            FadeOut(distance_text),
            FadeOut(los),
            FadeOut(los_label)
        )

        # ====================================================
        # PHASOR PLANE
        # ====================================================

        axes = Axes(
            x_range=[-2, 2, 0.5],
            y_range=[-2, 2, 0.5],
            x_length=7,
            y_length=7,
            axis_config={
                "include_numbers": True
            }
        )

        axes_labels = VGroup(
            Text("I", font_size=24).next_to(
                axes.x_axis,
                RIGHT
            ),

            Text("Q", font_size=24).next_to(
                axes.y_axis,
                UP
            )
        )

        self.play(
            Create(axes),
            Write(axes_labels)
        )

        self.wait(1)

        # ====================================================
        # SCALE PHASORS FOR VISUALIZATION
        # ====================================================

        scale = 500

        phasors = []

        for h_i in channel.path_coefficients:

            x = h_i.real * scale
            y = h_i.imag * scale

            vector = Arrow(
                axes.c2p(0, 0),
                axes.c2p(x, y),
                buff=0,
                stroke_width=2
            )

            phasors.append(vector)

        # ====================================================
        # SHOW PHASORS
        # ====================================================

        self.play(
            LaggedStart(
                *[
                    Create(vector)
                    for vector in phasors
                ],
                lag_ratio=0.05
            ),
            run_time=4
        )

        self.wait(1)

        # ====================================================
        # RESULTANT VECTOR
        # ====================================================

        h = channel.h

        hx = h.real * scale
        hy = h.imag * scale

        resultant = Arrow(
            axes.c2p(0, 0),
            axes.c2p(hx, hy),
            buff=0,
            stroke_width=6
        )

        resultant_label = Text(
            "Total channel h",
            font_size=24
        )

        resultant_label.next_to(
            resultant,
            UP
        )

        self.play(
            Create(resultant),
            Write(resultant_label)
        )

        self.wait(2)

        # ====================================================
        # SHOW MATHEMATICAL MODEL
        # ====================================================

        equation = MathTex(
            r"h = \sum_{i=1}^{N} a_i e^{j\phi_i}"
        )

        equation.to_edge(
            DOWN
        )

        self.play(
            Write(equation)
        )

        self.wait(3)

        # ====================================================
        # I/Q
        # ====================================================

        iq_equation = MathTex(
            r"h = I + jQ"
        )

        iq_equation.to_corner(
            UL
        )

        self.play(
            Write(iq_equation)
        )

        self.wait(2)

        # ====================================================
        # MAGNITUDE
        # ====================================================

        magnitude = MathTex(
            r"|h| = \sqrt{I^2+Q^2}"
        )

        magnitude.to_corner(
            UR
        )

        self.play(
            Write(magnitude)
        )

        self.wait(3)