@echo off
echo Starting Manim render...

manim -pqh --disable_caching main_project.py Main_Video --fps 60

echo.
echo Render complete!
pause