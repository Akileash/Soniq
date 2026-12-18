# Soniq build log (Cyberwave Builders, Simulation Track; project formerly called EarBot, renamed Dec 8, 2026)

Goal: a robot that hears a sound (smoke alarm chirp, clap, dripping tap), works out where it came from, drives there, and describes what it finds. Due Dec 31, 2026 (demo video + repo).

## Nov 30, 2026: getting in and setting up
- Got selected for the Simulation Track, not the hardware track. Cyberwave had more applicants than robots, so the build moves into a digital twin. Upside: no hardware cost, and I can test as many times as I want. Downside: whatever I build has to be believable without a real robot.
- Credits: EUR 50 on signup, up to $50 more on request. The free Playground only does motion; the MuJoCo simulator (~0.6 credits/hour) is the only mode where mics and speakers actually work. So the plan is to do everything I can for free first and only spend credits on audio tests.
- Connected Cyberwave with a service token scoped to a separate EarBot workspace (Writer role, robot-dispatch access off). If the token ever leaked, the worst case is someone using EarBot credits, not my main workspace.

## Dec 1, 2026: first scene, then a rethink
- First pass: a 10 x 6 m room ("EarBot Lab"), a Unitree Go2 robot dog, one mic in front of it, and a speaker 4 m away with a clear path. Picked the Go2 because the docs say it has the best navigation support in the sim.
- Difficulty: tried a short walk test in the free Playground, but Cyberwave's own AI planner was out of quota on their end, and the direct control routes returned "unsupported." Didn't fake it by teleporting the robot. Workaround: jog it manually in the editor, or flag it in #builders-faq.
- Rethink: my original proposal was a wheeled rover (UGV Beast) with a 4-mic array, using time-difference direction finding (GCC-PHAT), steering toward the sound and re-measuring the bearing as it drives, then running a vision model on arrival. The Go2 didn't match that story, and one mic can't find a direction at all.
- Decision: since the sim frees me from buying real parts, I upgraded to the UGV Beast + miniDSP UMA-16 (16 mics), which is in Cyberwave's catalog. More mics means better direction finding than the 4-mic ReSpeaker I'd budgeted for.
- Open risk: the docs don't say whether the sim models sound arrival delay between mics. If it doesn't, time-difference direction finding won't work in sim. First credit-spending test should check whether different mics hear different timing or volume. Fallback: loudness-gradient search, and be upfront about it in the writeup.
- Swap done: UGV Beast rover + UMA-16 array mounted 0.2 m above the rover's base so it moves with it; all 16 channels at 48 kHz. Go2 and single mic removed; speaker still 4 m away. 0 credits.

- Dressed the room for realism (0 credits): work table and steel cabinet on the north wall, wood shelves on the west wall, a crate in the SE corner, and a 2x3 ceiling light array.
- Also placed one low crate just north of the rover-to-speaker line so later navigation tests have something to go around. The path and the south door are still clear. Catalog had no chair or traffic cone, so crates stood in for those.
  ![EarBot Lab, Dec 1](images/dec01-scene-isometric.png)
- First look in Playground (free): the rover tipped backward. The MuJoCo readiness check showed why: all four wheels had zero mass and the wheel joints had no drivers. Catalog assets aren't always physics-ready, so check before spending credits.
- Fix: ran Cyberwave's "Prepare simulation" (metal material, metered agent call off). It proposed 0.1 kg wheels with small inertia and passive wheel joints, borrowed from their UGV Beast demo. Accepted for simulation only; applies to the next MuJoCo run. One ~40 s bounded test, negligible credits.
- Quirk: in Playground the rover sometimes hovered slightly above the floor. Toggling Enable Physics off and on reset it and it settled onto the floor. No scene change needed.
  ![Rover in Playground, Dec 1](images/dec01-rover-playground-closeup.png)

## Dec 2, 2026: audio test attempt (blocked, 0 credits)
- Made a test chirp (1-2 kHz sweep, 0.5 s x4, 48 kHz mono): audio/chirp_1-2khz_4x.wav. Did NOT run the MuJoCo sim: the connector has no tool to attach a WAV to the speaker twin or to pull mic recordings. Docs say upload happens in the editor UI, and recordings come from the twin recordings widget/API.
- So still unknown whether the sim gives mics timing or level differences. No results faked. Next: upload the WAV in the editor (speaker twin), run ~2 min sim with REC on, then run GCC-PHAT on the 16 tracks here.
  ![Lab top view, Dec 2](images/dec02-lab-top-preview.png)

## Dec 4, 2026: direction-finding script ready (0 credits)
- Wrote doa/srp_phat.py: SRP-PHAT (pairwise GCC-PHAT summed over all 120 mic pairs) for the 16-mic array, numpy only. Takes one 16-channel WAV or 16 mono WAVs, prints the bearing, a peak-contrast score (near 0 means the sim gives no timing differences) and per-mic loudness (for the loudness-gradient fallback).
- Self-test on synthetic 1-2 kHz chirps with 20 dB noise at 6 bearings: 0.0 deg error on all six, about 40 s per run on the box. This only proves the math; real sim audio is still untested.
- Assumption to check: 4x4 grid at 42 mm pitch and row-major channel order. Confirm against the mic-array twin's positions before trusting bearings.

## Dec 7, 2026: mic geometry check (0 credits)
- Good thing I checked: the UMA-16 is 4x4 at 42 mm like I guessed, but the channels snake instead of going row by row. Put the real positions in srp_phat.py and the synthetic test still gets 0.0 deg.
- Still stuck on the same thing: nothing in the connector can put a WAV on the speaker or pull the mic recordings, so no real sim audio yet. Didn't burn credits recording silence.
- Cyberwave's own planner can plan the rover drive fine, so driving should work once audio is sorted.

## Dec 7, 2026 (late): first real sim audio run
- Uploaded the chirp to the speaker myself, then the bots ran a 3 minute MuJoCo sim and used Cyberwave's recorder workflow to record the mic array. Only cost a few hundredths of a credit.
- Annoying: the recording only stored channel 1 of the 16, and the connector has no way to download recordings, so I still don't know if the sim gives timing or loudness differences between mics.

## Dec 8, 2026: tried to get all 16 mics out of the sim
- Had Cyberwave's agent build a workflow that listens to mic 16 directly. The sim just sat on "loading" and nothing ran. Turns out (Cyberwave docs) per-channel mic streaming only exists on a real edge device, so the cloud sim only ever gives one mono mic.
- Decision: direction-finding runs on synthetic 16-mic audio made from the real scene layout (labelled synthetic), and the sim handles driving, camera and the VLM bit. Cost basically nothing.

## Dec 8, 2026 (evening): loudness-gradient fallback and first navigation loop
- Built the loudness-gradient fallback on the box with synthetic 16-mic audio. Comparing loudness across the 16 mics at one spot works when it's quiet (within about 1 deg) but gets shaky in noise (up to 14 deg off), because the whole array only spans about 0.29 dB. Sampling loudness at a few spots 0.3 m apart is much steadier (within 0.2 deg).
- The 8 PM run had Cyberwave's agent make a "Soniq Loudness Gradient Search" workflow, but it used a Code node that only runs on edge devices. I rewired it so the search path is computed on the box and the workflow just loops over that path and drives the rover to each point. It's still inactive and hasn't run in the sim.
- Started the navigation loop on the box (synthetic): the rover turns toward the bearing, steps 0.5 m, goes around the crate on the south side and stops about 0.06 m from the speaker. 0 credits.

## Dec 9, 2026: first real drive in the sim
- Ran the box-computed path through the Soniq workflow in MuJoCo and the rover actually drove all 9 points and stopped about 0.18 m from the speaker, sitting flat. Each drive step waits for the move to finish, which was the big unknown.
- Added the arrival bit (grab the front camera frame, ask a VLM what it sees, put it in the alert). The camera frame comes through fine but the model call keeps failing on both Gemini models I tried, so that's next session's problem.
- Lesson: a workflow has to be active to run but inactive to edit, so lots of toggling. Whole session cost about 0.05 credits.

## Dec 11, 2026: arrival VLM finally works, repo started
- The arrival description kept failing on the Gemini models, so I tried other ones. GPT-5 Mini is deprecated (404), but GPT-5.4 Nano worked: after driving the path it said a speaker is visible in the center, about 1-2 m ahead. Full chain now runs: drive, grab frame, describe, alert.
- Put everything into a clean repo on the box (/workspace/earbot-repo) with a config file, exported workflows, a README that says plainly what is synthetic, and 5 offline tests that pass.
- Cost about 0.05 credits.

## Dec 15, 2026: floating rover fixed, arrival description broken again
- The rover was floating while the workflow drove it. Cyberwave's drive holds the body at z 0.06, and the resting floor height is about -0.057 m, so it hovered about 12 cm and rocked. Driving a copy of the path at floor height changed nothing, so the scene and the path were not the cause.
- Fix: changed the body offset (`base_footprint_joint` z) from 0.023 to -0.017 m. One MuJoCo run checked it: on the floor (z 0.058-0.063), within 2 degrees of level, smooth crate detour, stops about 0.42 m from the speaker. Side effect: the rover's saved start z snapped back to about 0.06. x, y and heading stayed the same.
- The checked path has 9 points at z 0.06, last point (1.713, -0.087). `config/soniq.json` still says `path_z_m` 0.02.
- Still broken: the arrival camera description. Every run since Dec 15 fails at the VLM node in about 0.1 s with "Model 'GPT-5.4 Nano' failed, retry", and Claude Haiku 5.5 fails too. The camera frame is captured and is a valid JPEG, same format as Dec 12. Last success was Dec 12 at 05:31 UTC. GPT-5.4 Nano works in the model Playground, so the fault is between the workflow node and the model call.
- Drafted, still needs polish: demo shot list (about 90 s) and the submission write-up. The arrival description in the write-up stays a placeholder until the camera description works.

## Dec 17, 2026: repo caught up with the sim
- The repo path was stale (z 0.02, ending inside the puddle and too close to the open sink door). Now `export_path.py srp` writes the same 9 points at z 0.06 that actually drove in MuJoCo on Dec 15, and a test checks it stays that way. z is 0.06 because Cyberwave's drive holds the rover there no matter what z you send.
- The planner only knew about the ottoman. Added the kitchen island, sink doors, drain pipe and puddle, and the exporter now refuses any path that comes within 0.25 m of something solid (0.15 m for the puddle). 9 offline tests pass, 0 credits.
- Correction to Dec 15: "fixed" was only true in the physics. The editor still draws the rover about 10 cm up, which is with Cyberwave now. Also made a synthetic drip sound (not on the speaker yet).
