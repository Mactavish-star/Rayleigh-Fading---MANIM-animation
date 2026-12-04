# Rayleigh Fading Manim Animation

This project is an animated video that explains Rayleigh fading, a basic idea in wireless communication. I built it in Python using the Manim library.

## What the video covers

- A transmitter sends a signal straight to a receiver along the direct line of sight.
- A city skyline is placed between them, so the signal reaches the receiver through many reflected paths instead.
- Each reflected path arrives with its own strength and phase, and the receiver sees the sum of all of them.
- A Monte Carlo simulation repeats this for thousands of random city layouts and plots each result on a phasor diagram.
- As the number of runs grows, the points form a Gaussian bell shape, shown in 3D.
- The video ends by walking through how this leads to the Rayleigh distribution for the signal strength.

## Files

- main_project.py contains the full animation. Main_Video is the scene for the complete video.
- image_reference holds the city skyline image used as the obstacle environment.
- start_video_render.bat is a shortcut for rendering on Windows.
- experiments holds earlier versions and test scripts.

## Requirements

- Python 3.9 or newer
- Manim Community Edition
- A LaTeX installation such as MiKTeX on Windows
- The Python packages numpy, numba and pillow

Install the packages with:

```
pip install manim numpy numba pillow
```

## How to render

Run these from the project folder.

For a quick low quality preview:

```
manim -pql --disable_caching main_project.py Main_Video
```

For the final high quality video:

```
manim -pqh --disable_caching main_project.py Main_Video
```

The finished video is saved in the media folder.

Rendering can take a while because Manim uses only one CPU core. Use the low quality option while making changes and switch to high quality only for the final version.

## Settings you can change

Near the top of main_project.py you can change the number of reflected paths, the carrier frequency, the random seed, and how many Monte Carlo runs are shown.

## Author

Badrinarayanan S, B.Tech Engineering Physics, IIT Tirupati