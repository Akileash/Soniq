# Soniq

Soniq (called EarBot until Dec 8, 2026) is a sound-seeking rover built for the Cyberwave Builders hackathon, Simulation Track.

A Waveshare UGV Beast rover carries a miniDSP UMA-16 16-microphone array. It works out which direction a speaker is in, drives there around the furniture, and when it arrives its front camera frame goes to a vision-language model (VLM) that describes what it sees.

## What is real and what is synthetic

- **Synthetic:** all 16-microphone audio. The Cyberwave cloud simulator only provides one mono microphone stream, and per-channel array audio is an edge-device feature (Cyberwave docs). So the direction finding and the search path run on the box, on 16-channel audio generated from the real scene geometry (1/r spreading, propagation delay, added noise). Every script says so in its output.
- **Synthetic sound:** the speaker plays a 1-2 kHz test chirp (`assets/chirp_1-2khz_4x.wav`), not a recorded drip.
- **Real Cyberwave simulation (MuJoCo):** the rover driving the path in the "EarBot Lab" scene, the front camera frame on arrival, the VLM description, and the arrival alert.
- The obstacle positions (ottoman, kitchen island, sink doors, drain pipe, puddle, dock) come from the scene layout in `soniq/scene.py`. They are not detected by a sensor. The puddle is a prop with no collision.

## The scene

Since Dec 16 the EarBot Lab scene is a small apartment. The rover starts on its charging dock by the sofa, an ottoman in the middle of the room is the obstacle (it was a plain crate before), and the sound comes from under the kitchen sink, where the island's cabinet door is open over a drain pipe and a blue puddle. The use case is a leak under the sink while nobody is home. The speaker, rover and ottoman did not move in the restyle.

![Apartment scene, overhead editor view](images/dec16-apartment-overhead-editor.png)

*Editor overhead of the apartment (Dec 16). Rover on its dock at left, ottoman in the middle, kitchen island with the open sink cabinet and puddle at right.*

![Box-side path plan](images/dec17-path-plan-topdown.png)

*The exported path drawn over the scene footprints. The bearing behind it comes from synthetic 16-mic audio. The orange band is the 0.25 m rover radius.*

![Arrival view, editor render](images/dec17-arrival-view-editor-render.png)

*Editor render from about where the rover's front camera sits at the stop point: open cabinet, drain pipe and puddle. This is a render, not a frame from the sim camera.*

## How it works

1. `scripts/export_path.py` runs the box-side search on synthetic audio: measure the bearing (SRP-PHAT, or the positional loudness gradient as a fallback), step 0.5 m, go around the ottoman on its south side, and stop 0.30 m short of the sound when the next step would cross the sink keep-out (island, sink doors, drain pipe, puddle). Every point and segment is checked against every obstacle in `soniq/scene.py`; if any comes too close, nothing is written. It writes `paths/soniq_path_srp.json` (or `paths/soniq_path_loudness.json`).
2. The Cyberwave workflow **Soniq Loudness Gradient Search** (`earbot/workflows/soniq-loudness-gradient-search`) drives that path:
   manual trigger (run param `path`) -> loop over path -> move waypoint `soniq-search-target` -> drive rover. Each drive step finishes only after the simulator reports the move completed.
3. When the loop is done: grab the rover front camera frame -> VLM (GPT-5.4 Nano) describes the view -> alert "Soniq arrived at loudness peak" with the description, labelled "synthetic bearing, real sim camera".

`python scripts/export_path.py srp` writes 9 points at z 0.06 ending at (1.713, -0.087), the same path that was driven and checked in MuJoCo on Dec 15 (`paths/soniq_path_verified_dec15.json`). It is also the workflow's default `path`. A test checks that the export still matches it.

**Why z 0.06:** Cyberwave's drive holds the rover base at z 0.06 while it drives, whatever z the path asks for (a run on Dec 16 with path z -0.037 still drove at exactly 0.060). With the body offset at -0.017 m that puts the tracks on the floor, so the path uses 0.06 (`scene.path_z_m` in `config/soniq.json`).

**Clearance rule:** the rover counts as a 0.25 m circle. Every path point and segment, start included, must stay at least 0.25 m from solid obstacles and 0.15 m from floor markings (the puddle). On the exported path the closest approaches are 0.38 m (ottoman), 0.40 m (open sink door) and 0.19 m (puddle edge).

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
4. Trigger the workflow manually **from the Cyberwave editor**. The default `path` param is already the verified path from `paths/soniq_path_srp.json`. The drive takes about 20 s.
   Runs started through an API service token (for example an AI connector) fail at the model call in about 0.1 s with "Model failed, retry"; runs started from the editor make the call fine (checked Dec 15-16).
5. Check the alert "Soniq arrived at loudness peak" for the VLM description.
6. Stop the simulation and set the workflow back to inactive (it must be inactive before it can be edited).

## Verified results (Dec 9 to Dec 17, 2026)

- SRP-PHAT self-test on synthetic audio: 0.0 deg error at 6 bearings.
- Box-side search (synthetic): 9 moves around the ottoman, stops 0.30 m short of the sound, in front of the sink.
- MuJoCo: all 9 drive steps succeed in about 18 to 20 s. On Dec 9 the rover ended about 0.18 m from the speaker.
- Dec 11: the arrival step works end to end. The VLM answered: "Directly ahead, I see a narrow passage opening up into a darker indoor area, with two gray supports framing a central corridor. A speaker is visible in the center of the view, mounted about 1-2 meters in front of me."

![Rover front camera after arrival](assets/dec11-arrival-front-camera.jpg)

The picture above was captured with the connector's frame capture just after that run. It is mostly filled by a large gray object close to the camera.

Dec 15: Cyberwave's drive holds the body at z 0.06 while driving, so the body offset (`base_footprint_joint` z) was changed from 0.023 to -0.017 m. One MuJoCo run checked it in the physics: the rover drove with its tracks on the floor (base z 0.058-0.063), within 2 degrees of level, went around the obstacle smoothly, and stopped about 0.42 m from the speaker, at about (1.598, -0.116). In the editor view, though, the rover is still drawn about 10 cm above the floor; see Known limitations.

Dec 15 (evening): a run started from the editor got the whole chain working again: drive, camera frame, GPT-5.4 Nano description, alert. That run was before the apartment restyle, so its description talks about a "boxy wall" and says no speaker is visible.

## Known limitations

- No 16-channel audio from the cloud simulator, so direction finding is synthetic (see above).
- The search is a precomputed path, not a live closed loop inside the simulator: Cyberwave does not run user code in cloud workflows, and there is no cloud node that turns audio into a loudness or bearing value.
- Cyberwave logged "pose unknown, following the goal directly", so its own obstacle avoidance was off. The crate detour comes from the box path.
- Model choice matters for the VLM node: Gemini 2.5 Flash and Gemini 3.6 Flash failed with "Model failed, retry", and GPT-5 Mini returned a 404 because the model is deprecated. GPT-5.4 Nano worked on Dec 11.
- The model call in the workflow only works when the run is started from the Cyberwave editor. Runs started through an API service token fail at the model node in about 0.1 s with "Model failed, retry", for every model tried, even text-only calls with no image. The camera frame is still captured.
- The editor view draws the rover body about 10 cm higher than MuJoCo holds it, so it can look like it floats. Physics telemetry shows the tracks on the floor and the body level. Changing the body offset or the visual pose did not move the drawing; this is asked in Cyberwave's #builders-faq.
- Failures: if the sound is lost or a move stalls, the workflow has no recovery branch yet. A stalled step was seen once in four runs on Dec 9.

## Layout

```
config/soniq.json          settings
soniq/srp_phat.py          SRP-PHAT direction finding, real UMA-16 mic positions
soniq/loudness_gradient.py synthetic audio, loudness-gradient bearings, box-side search
soniq/scene.py             obstacle footprints and the clearance check
soniq/config.py            config loader
scripts/export_path.py     writes the path for the workflow run param (refuses a path that breaks clearance)
scripts/plot_path_svg.py   draws the path plan over the scene footprints
paths/                     exported paths (synthetic)
workflows/                 exported workflow definitions
assets/                    test chirp, arrival camera frame
tests/test_soniq.py        offline tests
```
