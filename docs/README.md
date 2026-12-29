# The web demo

https://akileash.github.io/Soniq/ is this folder, served by GitHub Pages. It runs Soniq's real phone app on saved runs, so it needs no key, account or server.

**Saved from Cyberwave** (`saved/`): each run's report, exactly as Soniq posted it as an alert, the alert picture, and the rover's recorded positions, thinned to 10 a second.

**Not saved, so not shown as if it was:**
- The live camera while Soniq drives. The app shows its rings until the picture comes in.
- What YAMNet heard at each stop on the way, and the full direction scan behind each direction.
- The exact moment Soniq finished listening at each stop. `build.py` places it inside the time the rover stood still there.
- When the three older runs first heard the sound. The fire alarm run has that time.

**Changed for the replay:** the wait for the camera's words (20 to 28 seconds) is cut to 4, and an alert you play gets today's date.

**Simulated:** what the 16 microphones hear, as in Soniq itself.

**Drawn after:** `src/home.jpg` and `src/rover.png`, rendered from the same Cyberwave scene with the walls cut low and the ceiling lamps and upper cabinets left out. The rover is drawn 2.5 times bigger.

After changing the phone app or the alerts, run `python3 docs/build.py`.
