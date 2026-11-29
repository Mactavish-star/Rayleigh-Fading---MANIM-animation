from manim import *
import numpy as np
import random
import math

# ============================================================
# CITYSCAPE RAYLEIGH FADING DEMO
# Manim Community v0.21+
#
# No MathTex/Tex is used, so this scene does not require LaTeX.
# Run:
#   manim -pql scenes.py CityscapeRayleighChannel
# ============================================================

# ----------------------- CONFIGURATION -----------------------
FC = 2.4e9
C0 = 3.0e8
WAVELENGTH = C0 / FC
N_DIFFUSE_PATHS = 12
RANDOM_SEED = 10

# Scene-coordinate positions. The city ground is approximately y=-2.65.
TX_POS = np.array([-6.35, -2.15, 0.0])
RX_POS = np.array([ 6.35, -2.15, 0.0])

# Building footprints in the same Manim coordinate system.
# Each polygon is ordered around its perimeter.
CITY_POLYGONS = [
    # left low narrow buildings
    [(-5.15, -2.65), (-5.15, -1.05), (-4.68, -0.83), (-4.68, -2.65)],
    [(-4.55, -2.65), (-4.55, -0.72), (-3.72, -0.35), (-3.72, -2.65)],
    # tall tower with peaked roof
    [(-3.35, -2.65), (-3.35,  1.85), (-2.25,  2.85), (-1.05,  1.95), (-1.05, -2.65)],
    # small foreground block
    [(-1.00, -2.65), (-1.00, -0.15), (0.05, 0.18), (0.05, -2.65)],
    # central medium building
    [(0.25, -2.65), (0.25, 0.75), (1.25, 1.18), (2.05, 0.72), (2.05, -2.65)],
    # right high-rise
    [(2.15, -2.65), (2.15, 1.20), (3.00, 1.62), (3.00, 1.30),
     (3.85, 1.05), (3.85, -2.65)],
    # right slim building
    [(4.05, -2.65), (4.05, 0.75), (4.85, 0.48), (4.85, -2.65)],
]

# Extra line-art details are decorative; polygons above are the collision geometry.
BUILDING_COLOR = GREY_B
RAY_COLOR = BLUE_B
REFLECTION_COLOR = YELLOW
DIFFUSE_COLOR = TEAL_A


def xy(point):
    """Return a 2-D coordinate tuple."""
    return (float(point[0]), float(point[1]))


def point_in_polygon(point, polygon):
    """Ray-casting point-in-polygon test (2-D)."""
    x, y = point[0], point[1]
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crosses = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-15) + xi
        )
        if crosses:
            inside = not inside
        j = i
    return inside


def segment_is_clear(p1, p2, polygons, samples=100, ignore_polygon=None):
    """
    Check the interior of a segment against polygon interiors.
    Endpoints are excluded so a valid reflection can touch its wall.
    This is a practical 2-D visibility test for the animation, not a
    precision CAD collision kernel.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    for k, polygon in enumerate(polygons):
        if ignore_polygon is not None and k == ignore_polygon:
            # Still test other obstacles. The reflection point lies on the
            # ignored building's boundary; its two legs are checked against
            # the remaining buildings.
            continue
        for t in np.linspace(0.01, 0.99, samples):
            p = p1 + t * (p2 - p1)
            if point_in_polygon(p[:2], polygon):
                return False
    return True


def point_on_segment_line_intersection(p1, p2, q1, q2):
    """Return intersection point of segments p1-p2 and q1-q2, or None."""
    p1 = np.asarray(p1, dtype=float)[:2]
    p2 = np.asarray(p2, dtype=float)[:2]
    q1 = np.asarray(q1, dtype=float)[:2]
    q2 = np.asarray(q2, dtype=float)[:2]
    r = p2 - p1
    s = q2 - q1
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-10:
        return None
    qp = q1 - p1
    t = (qp[0] * s[1] - qp[1] * s[0]) / denom
    u = (qp[0] * r[1] - qp[1] * r[0]) / denom
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return np.array([p1[0] + t * r[0], p1[1] + t * r[1], 0.0])
    return None


def vertical_wall_reflections(tx, rx, polygons):
    """
    Find single-bounce specular reflections from vertical polygon edges.
    Method of images: mirror RX across the candidate wall, intersect the
    straight TX-to-mirrored-RX line with that wall, then test visibility.
    """
    paths = []
    for poly_index, polygon in enumerate(polygons):
        n = len(polygon)
        for edge_index in range(n):
            a = np.array([*polygon[edge_index], 0.0])
            b = np.array([*polygon[(edge_index + 1) % n], 0.0])

            # Only near-vertical facade edges are considered in this first model.
            if abs(a[0] - b[0]) > 1e-5 or abs(a[1] - b[1]) < 0.15:
                continue

            wall_x = a[0]
            mirrored_rx = np.array([2 * wall_x - rx[0], rx[1], 0.0])
            hit = point_on_segment_line_intersection(tx, mirrored_rx, a, b)
            if hit is None:
                continue

            # Reflection must be between TX and the mirrored receiver and
            # lie on the finite wall segment.
            if np.linalg.norm(hit - tx) < 0.05 or np.linalg.norm(hit - rx) < 0.05:
                continue

            # Avoid counting the same wall/point more than once.
            duplicate = any(
                np.linalg.norm(existing["bounce"] - hit) < 0.08
                for existing in paths
            )
            if duplicate:
                continue

            # Check both legs against every *other* building. The target
            # wall is allowed to be touched at the reflection point.
            clear_1 = segment_is_clear(tx, hit, polygons)
            clear_2 = segment_is_clear(hit, rx, polygons)
            if not (clear_1 and clear_2):
                continue

            # Ensure each leg approaches/leaves the target facade from outside
            # rather than running through the target building's interior.
            eps = 0.025
            leg1_test = hit + eps * (tx - hit) / (np.linalg.norm(tx - hit) + 1e-12)
            leg2_test = hit + eps * (rx - hit) / (np.linalg.norm(rx - hit) + 1e-12)
            if point_in_polygon(leg1_test[:2], polygon) or point_in_polygon(leg2_test[:2], polygon):
                continue

            length = np.linalg.norm(tx - hit) + np.linalg.norm(rx - hit)
            paths.append({
                "bounce": hit,
                "length": float(length),
                "building": poly_index,
                "edge": edge_index,
                "kind": "reflection",
            })
    return paths


def generate_diffuse_paths(tx, rx, polygons, n_paths, seed=RANDOM_SEED):
    """
    Generate valid two-leg paths through candidate scatterers, rejecting
    points inside buildings and any Tx->scatterer or scatterer->Rx segment
    whose interior passes through a building.
    """
    rng = np.random.default_rng(seed)
    result = []
    attempts = 0
    max_attempts = 200000

    while len(result) < n_paths and attempts < max_attempts:
        attempts += 1
        candidate = np.array([
            rng.uniform(-5.7, 5.7),
            rng.uniform(-1.65, 2.65),
            0.0,
        ])
        if any(point_in_polygon(candidate[:2], poly) for poly in polygons):
            continue
        if not segment_is_clear(tx, candidate, polygons):
            continue
        if not segment_is_clear(candidate, rx, polygons):
            continue

        d1 = np.linalg.norm(candidate - tx)
        d2 = np.linalg.norm(rx - candidate)
        result.append({
            "scatterer": candidate,
            "length": float(d1 + d2),
            "kind": "diffuse",
        })

    return result


class CityscapeRayleighChannel(Scene):
    def construct(self):
        random.seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

        title = Text("Rayleigh Fading in an Obstructed City", font_size=30)
        title.to_edge(UP, buff=0.22)
        subtitle = Text(
            "Geometry-aware multipath: visible reflections + clear scatter paths",
            font_size=16,
            color=GREY_A,
        ).next_to(title, DOWN, buff=0.08)
        self.play(FadeIn(title), FadeIn(subtitle), run_time=0.8)

        # ------------------- DRAW EDITABLE CITY -------------------
        ground = Line([-7.0, -2.65, 0], [7.0, -2.65, 0], color=GREY_B, stroke_width=2)
        self.play(Create(ground), run_time=0.4)

        building_groups = VGroup()
        for i, poly in enumerate(CITY_POLYGONS):
            outline = Polygon(
                *[np.array([x, y, 0.0]) for x, y in poly],
                color=BUILDING_COLOR,
                stroke_width=2.0,
                fill_opacity=0,
            )
            building_groups.add(outline)

            # Sparse facade details to echo the user's line-art city sketch.
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            detail_lines = VGroup()
            if xmax - xmin > 0.55 and ymax - ymin > 1.1:
                usable_top = ymax - 0.25
                usable_bottom = ymin + 0.35
                for yy in np.arange(usable_bottom, usable_top, 0.48):
                    # Draw only short facade strokes, kept inside the rough bounding box.
                    x_left = xmin + 0.16
                    x_right = xmax - 0.16
                    if x_right > x_left:
                        detail_lines.add(Line(
                            [x_left, yy, 0], [x_right, yy, 0],
                            color=GREY_B, stroke_width=1.0
                        ))
            if len(detail_lines) > 0:
                building_groups.add(detail_lines)

        self.play(Create(building_groups), run_time=1.8)

        # Small tree and bench, decorative and not part of obstacle geometry.
        trunk = Line([-6.05, -2.65, 0], [-6.05, -1.85, 0], color=GREY_B, stroke_width=2)
        tree_crown = VGroup(
            Arc(radius=0.28, start_angle=0, angle=PI, arc_center=[-6.05, -1.55, 0]),
            Arc(radius=0.28, start_angle=PI, angle=PI, arc_center=[-6.05, -1.55, 0]),
            Circle(radius=0.22, color=GREY_B).move_to([-6.27, -1.50, 0]),
            Circle(radius=0.24, color=GREY_B).move_to([-5.84, -1.48, 0]),
            Circle(radius=0.20, color=GREY_B).move_to([-6.05, -1.30, 0]),
        )
        tree_crown.set_stroke(GREY_B, width=1.5)
        bench = VGroup(
            Line([5.55, -2.22, 0], [6.35, -2.22, 0], color=GREY_B, stroke_width=2),
            Line([5.55, -2.02, 0], [6.35, -2.02, 0], color=GREY_B, stroke_width=2),
            Line([5.65, -2.02, 0], [5.65, -2.58, 0], color=GREY_B, stroke_width=2),
            Line([6.25, -2.02, 0], [6.25, -2.58, 0], color=GREY_B, stroke_width=2),
        )
        self.add(trunk, tree_crown, bench)

        # ------------------- TX / RX -------------------
        tx_dot = Dot(TX_POS, color=GREEN, radius=0.09)
        rx_dot = Dot(RX_POS, color=RED, radius=0.09)
        tx_label = Text("Tx", font_size=20, color=GREEN).next_to(tx_dot, DOWN, buff=0.06)
        rx_label = Text("Rx", font_size=20, color=RED).next_to(rx_dot, DOWN, buff=0.06)
        self.play(FadeIn(tx_dot), FadeIn(rx_dot), FadeIn(tx_label), FadeIn(rx_label))

        # ------------------- PATH GENERATION -------------------
        reflections = vertical_wall_reflections(TX_POS, RX_POS, CITY_POLYGONS)
        diffuse_paths = generate_diffuse_paths(
            TX_POS, RX_POS, CITY_POLYGONS, N_DIFFUSE_PATHS
        )

        # Direct LOS is drawn only if it is geometrically clear.
        los_clear = segment_is_clear(TX_POS, RX_POS, CITY_POLYGONS)
        if los_clear:
            los = DashedLine(TX_POS, RX_POS, color=GREY_A, dash_length=0.12)
            self.play(Create(los), run_time=0.5)
        else:
            blocked_los = DashedLine(TX_POS, RX_POS, color=RED_D, dash_length=0.12)
            self.play(Create(blocked_los), run_time=0.5)
            los_label = Text("LOS blocked", font_size=16, color=RED)
            los_label.to_edge(LEFT, buff=0.25).shift(UP * 0.6)
            self.play(FadeIn(los_label), run_time=0.25)

        # Draw only geometrically valid single-bounce facade reflections.
        reflection_lines = VGroup()
        reflection_dots = VGroup()
        for path in reflections:
            bounce = path["bounce"]
            reflection_lines.add(Line(TX_POS, bounce, color=REFLECTION_COLOR, stroke_width=2))
            reflection_lines.add(Line(bounce, RX_POS, color=REFLECTION_COLOR, stroke_width=2))
            reflection_dots.add(Dot(bounce, color=REFLECTION_COLOR, radius=0.055))

        if len(reflection_lines) > 0:
            self.play(Create(reflection_lines), FadeIn(reflection_dots), run_time=1.3)

        # Draw valid two-leg diffuse scatter paths, with scatterers as small dots.
        diffuse_lines = VGroup()
        scatterer_dots = VGroup()
        for path in diffuse_paths:
            s = path["scatterer"]
            diffuse_lines.add(Line(TX_POS, s, color=DIFFUSE_COLOR, stroke_width=1.0))
            diffuse_lines.add(Line(s, RX_POS, color=DIFFUSE_COLOR, stroke_width=1.0))
            scatterer_dots.add(Dot(s, color=DIFFUSE_COLOR, radius=0.035))

        if len(diffuse_lines) > 0:
            self.play(Create(diffuse_lines), FadeIn(scatterer_dots), run_time=1.4)

        # ------------------- CHANNEL COEFFICIENTS -------------------
        # Preserve the previous model's core calculation:
        # distance -> delay and phase -> complex coefficient -> coherent sum.
        # Reflection paths receive a simple reflection amplitude factor.
        all_paths = []

        for path in reflections:
            d = path["length"]
            delay = d / C0
            phase = -2 * np.pi * d / WAVELENGTH
            amp = 0.65 / max(d, 0.1)  # simple reflection loss + distance loss
            coeff = amp * np.exp(1j * phase)
            all_paths.append({
                "kind": "reflection",
                "length": d,
                "delay": delay,
                "phase": phase,
                "amplitude": amp,
                "coefficient": coeff,
            })

        for path in diffuse_paths:
            d = path["length"]
            delay = d / C0
            phase = -2 * np.pi * d / WAVELENGTH
            amp = 1.0 / max(d, 0.1)
            coeff = amp * np.exp(1j * phase)
            all_paths.append({
                "kind": "diffuse",
                "length": d,
                "delay": delay,
                "phase": phase,
                "amplitude": amp,
                "coefficient": coeff,
            })

        if not all_paths:
            message = Text(
                "No valid multipath paths found; adjust city geometry or endpoints.",
                font_size=18,
                color=RED,
            ).to_edge(DOWN, buff=0.25)
            self.play(FadeIn(message))
            self.wait(2)
            return

        h = sum(path["coefficient"] for path in all_paths)
        I = float(np.real(h))
        Q = float(np.imag(h))
        magnitude = float(abs(h))

        # A compact status panel: use Text rather than MathTex to avoid LaTeX dependency.
        status = VGroup(
            Text(f"Valid wall reflections: {len(reflections)}", font_size=16, color=YELLOW),
            Text(f"Valid diffuse paths: {len(diffuse_paths)}", font_size=16, color=TEAL_A),
            Text(f"Total valid paths: {len(all_paths)}", font_size=16),
            Text(f"h = I + jQ = {I:.4f} + j({Q:.4f})", font_size=16),
            Text(f"|h| = {magnitude:.4f}", font_size=16),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        status.to_corner(UR, buff=0.22).shift(DOWN * 0.75)
        status_background = BackgroundRectangle(status, fill_color=BLACK, fill_opacity=0.72, buff=0.12)
        self.play(FadeIn(status_background), FadeIn(status), run_time=0.7)

        # ------------------- PHASOR SUM -------------------
        phasor_title = Text("Complex channel coefficient: coherent phasor sum", font_size=23)
        phasor_title.to_edge(UP, buff=0.2)
        self.play(
            FadeOut(subtitle),
            FadeOut(status_background),
            FadeOut(status),
            FadeOut(reflection_lines),
            FadeOut(diffuse_lines),
            FadeOut(scatterer_dots),
            FadeOut(reflection_dots),
            FadeOut(ground),
            FadeOut(building_groups),
            FadeOut(trunk),
            FadeOut(tree_crown),
            FadeOut(bench),
            FadeOut(tx_dot),
            FadeOut(rx_dot),
            FadeOut(tx_label),
            FadeOut(rx_label),
            FadeOut(title),
            FadeIn(phasor_title),
            run_time=0.8,
        )

        axes = Axes(
            x_range=[-1, 1, 0.5],
            y_range=[-1, 1, 0.5],
            x_length=7.0,
            y_length=4.5,
            axis_config={"include_numbers": False, "color": GREY_B},
            tips=True,
        )
        axes_labels = VGroup(
            Text("I", font_size=20).next_to(axes.x_axis.get_end(), RIGHT, buff=0.12),
            Text("Q", font_size=20).next_to(axes.y_axis.get_end(), UP, buff=0.12),
        )
        self.play(Create(axes), FadeIn(axes_labels), run_time=0.7)

        # Scale all phasors so they fit the axes.
        max_component = max(
            [abs(np.real(p["coefficient"])) for p in all_paths]
            + [abs(np.imag(p["coefficient"])) for p in all_paths]
            + [magnitude, 0.01]
        )
        scale = 0.82 / max(max_component, 1e-8)

        phasors = VGroup()
        for path in all_paths:
            z = path["coefficient"]
            end = axes.c2p(float(np.real(z) * scale), float(np.imag(z) * scale))
            phasors.add(Arrow(
                axes.c2p(0, 0), end,
                buff=0,
                stroke_width=1.8,
                max_tip_length_to_length_ratio=0.12,
                color=YELLOW if path["kind"] == "reflection" else TEAL_A,
            ))

        resultant_end = axes.c2p(I * scale, Q * scale)
        resultant = Arrow(
            axes.c2p(0, 0), resultant_end,
            buff=0,
            color=RED,
            stroke_width=4,
            max_tip_length_to_length_ratio=0.12,
        )
        legend = VGroup(
            Text("Yellow: wall reflections", font_size=16, color=YELLOW),
            Text("Teal: diffuse paths", font_size=16, color=TEAL_A),
            Text("Red: resultant h", font_size=16, color=RED),
            Text(f"Delay = path length / c; phase = -2 pi d / lambda", font_size=16),
            Text(f"Number of paths = {len(all_paths)}", font_size=16),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        legend.to_edge(DOWN, buff=0.25)

        self.play(LaggedStart(*[GrowArrow(a) for a in phasors], lag_ratio=0.05), run_time=1.5)
        self.play(GrowArrow(resultant), FadeIn(legend), run_time=0.8)
        self.wait(3)
