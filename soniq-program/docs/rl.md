# The learned planner (an experiment)

`SONIQ_PLANNER=rl` lets a small network, trained with reinforcement learning, pick where Soniq drives next. The default is `SONIQ_PLANNER=rules`, the way Soniq works today.

**What it changes:** only which spot to drive to, when to listen again, and when to stop. **What stays the same:** waiting for a sound, driving around furniture, naming the sound with YAMNet, turning to face it, the picture, the phone app, the reports.

**What it looks at:** how loud each stop was, which way the 16 mics heard the sound, how much of it was the new sound rather than the room's own hum, and the floor plan. It never gets the sound's position. In training, the score does use it. It trained in dry homes, so at a puddle the rules decide when it's close enough.

**Safety net:** it can only pick spots the floor plan says are free, and every drive goes through the same checks. If it gets stuck, the rules take over from where the rover stands, and the report says so (`planner_note`).

**Focused hearing:** comes with the learned planner. Soniq keeps the spectrum of the room and of the new sound, then listens for the direction only in the new sound's frequencies. `SONIQ_FOCUS=1` gives the rules the same ears.

## Tester homes

`soniq/backends/tester.py` makes random homes that are harder than the Soniq home: 2 to 5 rooms, shut doors that leak sound but block the rover, a second steady hum, and sounds that pause. All hearing there is synthetic.

## Train and compare

```bash
pip install torch numba                                   # training only; running Soniq needs neither
python3 training/train.py --out ckpt --minutes 25         # add --init FILE to carry on from a checkpoint
python3 training/export.py ckpt/last.pt soniq/rl/policy.npz
mkdir -p results
python3 training/evaluate.py --planner rl --cases 300 > results/final-rl.json
python3 training/evaluate.py --planner rules --cases 300 > results/final-rules.json
```

Training uses homes 0 to 3,999 and made-up sounds. The comparison uses homes from 1,000,000 on and the four demo sounds, none of which it trained on.

## Results (offline, synthetic hearing)

Measured on Dec 24 2026, before Soniq learned to keep off water. The 300 homes haven't been run again since.

| Test | Rules | Learned planner |
|---|---|---|
| 300 random homes it never saw: found the sound | 207 | 285 |
| The same homes: also faced it for the picture | 197 | 272 |
| Median stops, when found | 6 | 3 |
| Median drive, when found | 4.5 m | 5.7 m |
| The Soniq home, 32 runs: found and faced | 32 | 32 |
| The Soniq home: median stops per sound | 4 to 7 | 2 to 3 |

Focused hearing alone doesn't explain it: on 150 of those homes the plain rules found 99, the rules with focused hearing 102 and the learned planner 141.

In the Cyberwave sim, the whole program with `SONIQ_PLANNER=rl` reached all four sounds, one run each (Dec 24 2026).

All the tests pass with both planners. The two water sounds are now allowed a longer distance, because Soniq stops at the water's edge: with `SONIQ_PLANNER=rl` the rover's edge stays at least 16 cm from the puddles over the whole drive (24 offline runs).
