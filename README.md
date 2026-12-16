# Soniq

Soniq (called EarBot until Dec 8, 2026) is a sound-seeking rover built for the Cyberwave Builders hackathon, Simulation Track.

A Waveshare UGV Beast rover carries a miniDSP UMA-16 16-microphone array. It works out which direction a speaker is in, drives there around an obstacle, and when it arrives its front camera frame goes to a vision-language model (VLM) that describes what it sees.

## What is real and what is synthetic

- **Synthetic:** all 16-microphone audio. The Cyberwave cloud simulator only provides one mono microphone stream, and per-channel array audio is an edge-device feature (Cyberwave docs). So the direction finding and the search path run on the box, on 16-channel audio generated from the real scene geometry (1/r spreading, propagation delay, added noise). Every script says so in its output.
- **Real Cyberwave simulation (MuJoCo):** the rover driving the path in the "EarBot Lab" scene, the front camera frame on arrival, the VLM description, and the arrival alert.
- The crate detour uses the crate position from the scene layout. It is not detected by a sensor.

## How it works

1. `scripts/export_path.py` runs the box-side search on synthetic audio: measure the bearing (SRP-PHAT, or the positional loudness gradient as a fallback), step 0.5 m, go around the crate on its south side, stop near the speaker. It writes `paths/soniq_path_srp.json` (or `paths/soniq_path_loudness.json`).
2. The Cyberwave workflow **Soniq Loudness Gradient Search** (`earbot/workflows/soniq-loudness-gradient-search`) drives that path:
   manual trigger (run param `path`) -> loop over path -> move waypoint `soniq-search-target` -> drive rover. Each drive step finishes only after the simulator reports the move completed.
3. When the loop is done: grab the rover front camera frame -> VLM (GPT-5.4 Nano) describes the view -> alert "Soniq arrived at loudness peak" with the description.

Exported workflow definitions are in `workflows/`. They are documentation snapshots (node ids replaced by readable names), not import files.

## Setup

```bash
pip install -r requirements.txt   # numpy only
```

Settings live in `config/soniq.json` (scene geometry, search step, Cyberwave names). Set `SONIQ_CONFIG` to point at another config file.

## Run the box-side part

```bash
python -m soniq.srp_phat --selftest        # SRP-PHAT on synthetic bearings
python -m soniq.loudness_gradient         # loudness-gradient checks and the search loop (synthetic)
python scripts/export_path.py srp         # write paths/soniq_path_srp.json
python scripts/export_path.py loudness    # write paths/soniq_path_loudness.json
python -m unittest discover -s tests -v   # offline tests
```

## Run it in Cyberwave

1. Open the workspace EarBot, scene **EarBot Lab**.
2. Activate the workflow **Soniq Loudness Gradient Search** (it is kept inactive between runs).
3. Start the simulation with the MuJoCo backend, with a short duration cap.
4. Trigger the workflow manually with run param `path` set to the `path` list from `paths/soniq_path_srp.json`. The drive takes about 20 s.
5. Check the alert "Soniq arrived at loudness peak" for the VLM description.
6. Stop the simulation and set the workflow back to inactive (it must be inactive before it can be edited).

## Verified results (Dec 9, Dec 11 and Dec 15, 2026)

- SRP-PHAT self-test on synthetic audio: 0.0 deg error at 6 bearings.
- Box-side search (synthetic): 9 moves, ends about 0.06 m from the speaker, around the crate.
- MuJoCo: all 9 drive steps succeed in about 18 to 20 s. On Dec 9 the rover ended about 0.18 m from the speaker.
- Dec 11: the arrival step works end to end. The VLM answered: "Directly ahead, I see a narrow passage opening up into a darker indoor area, with two gray supports framing a central corridor. A speaker is visible in the center of the view, mounted about 1-2 meters in front of me."

![Rover front camera after arrival](assets/dec11-arrival-front-camera.jpg)

The picture above was captured with the connector's frame capture just after that run. It is mostly filled by a large gray object close to the camera.

Dec 15: the floating rover was fixed. Cyberwave's drive holds the body at z 0.06 while driving, so the body offset (`base_footprint_joint` z) was changed from 0.023 to -0.017 m. One MuJoCo run checked it: the rover stayed on the floor (z 0.058-0.063), within 2 degrees of level, went around the crate smoothly, and stopped about 0.42 m from the speaker. A side effect is that the rover's saved start z snapped back to about 0.06. Its x, y and heading did not change.

The path used for that check has 9 points at z 0.06, and the last point is (1.713, -0.087). The path files in this repo still have z 0.02.

## Known limitations

- No 16-channel audio from the cloud simulator, so direction finding is synthetic (see above).
- The search is a precomputed path, not a live closed loop inside the simulator: Cyberwave does not run user code in cloud workflows, and there is no cloud node that turns audio into a loudness or bearing value.
- Cyberwave logged "pose unknown, following the goal directly", so its own obstacle avoidance was off. The crate detour comes from the box path.
- Model choice matters for the VLM node: Gemini 2.5 Flash and Gemini 3.6 Flash failed with "Model failed, retry", and GPT-5 Mini returned a 404 because the model is deprecated. GPT-5.4 Nano worked on Dec 11.
- Since Dec 15, the arrival camera description fails at the VLM node in about 0.1 s with "Model 'GPT-5.4 Nano' failed, retry". Claude Haiku 5.5 failed the same way. The camera frame is still captured, as a valid JPEG in the same format as Dec 12. The last success was Dec 12 at 05:31 UTC, and that call took 1.9 s. GPT-5.4 Nano still works in the model page Playground for text and for an uploaded image, so the fault is between the workflow node and the model call.
- `config/soniq.json` has `path_z_m` 0.02, and the path files here use z 0.02. The path verified on Dec 15 uses z 0.06.
- Failures: if the sound is lost or a move stalls, the workflow has no recovery branch yet. A stalled step was seen once in four runs on Dec 9.

## Layout

```
config/soniq.json          settings
soniq/srp_phat.py          SRP-PHAT direction finding, real UMA-16 mic positions
soniq/loudness_gradient.py synthetic audio, loudness-gradient bearings, box-side search
soniq/config.py            config loader
scripts/export_path.py     writes the path for the workflow run param
paths/                     exported paths (synthetic)
workflows/                 exported workflow definitions
assets/                    test chirp, arrival camera frame
tests/test_soniq.py        offline tests
```
