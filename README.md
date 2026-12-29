# Soniq

**A home robot that hears the house for people who can't.**

**[Try it in your browser](https://akileash.github.io/Soniq/)**: pick a sound and watch Soniq find it. Nothing to install. It replays saved Cyberwave runs.

A smoke alarm goes off in another room. If you're deaf or hard of hearing, you may never know. Soniq hears it, works out where it's coming from, drives there by itself, turns its camera to look, and shows you the picture on your phone.

![What Soniq's camera saw at each sound](images/soniq-close-ups.jpg)

*Soniq's own camera pictures from one full run in the Cyberwave simulation, Dec 24 2026. That was before it learned to keep off puddles, so it now takes the two water pictures from a little further back.*

## Why it's different

- **It isn't limited to a list of alarms.** Soniq follows any sound that stands out from the room, then names it with YAMNet, which knows 521 everyday sounds.
- **It finds the sound by hearing alone.** It compares 120 pairs of simulated microphones to work out where the sound comes from. Nobody tells it what is playing or where.
- **It learned to search.** A planner trained with reinforcement learning found the sound in 273 of 300 simulated homes it had never seen. Hand-written rules found 158.
- **It keeps itself dry.** Soniq plans around the puddles on its floor plan and stops at the water's edge. When it recognizes the sound of water that isn't on the plan, it keeps its distance. A quiet drip is often recognized only up close.
- **It tells you what to do.** The advice goes by the sound and by what the camera saw: get out for a smoke alarm, watch for broken glass, keep clear of water near plugs. The camera can only add a warning, never take one away.
- **It shows you, not just tells you.** You get a close-up, a short description and a map of how it got there.
- **It reaches your lock screen.** The alert can come as a phone notification, even while your phone is locked. It's an option you [switch on](soniq-program/README.md#alerts-on-your-lock-screen).

In the Cyberwave simulation it reached all four test sounds in each of its last three full runs: a fire alarm, a leak, a burst pipe and a crying baby.

## Try it

With Docker Desktop installed, and no account needed:

```bash
git clone https://github.com/Akileash/Soniq.git
cd Soniq/soniq-program
cp .env.example .env
docker compose up --build
```

Open http://localhost:8080 and pick a sound in the settings. Without a Cyberwave key it runs in an offline test home. The [full guide](soniq-program/README.md) covers the Cyberwave simulation, how it works and every result.

## What's real and what's simulated

- **Real Cyberwave simulation:** the physics, the driving and the camera.
- **Real code:** the sound naming, the direction finding, the search and the phone app.
- **Simulated:** how sound travels through the home, and the 16 microphone signals. Cyberwave's cloud simulation has one microphone, so Soniq works out what each of the 16 would hear from where the rover is.
- **Offline:** the 300-home comparison and the puddle tests ran in simulated homes, outside Cyberwave. The comparison was run again on Dec 29 2026, with the puddle rule. The puddles come from the floor plan: Soniq doesn't spot them with its camera.

Soniq is a student project tested in simulation. It doesn't replace a certified alarm for deaf or hard-of-hearing people.

## In this repository

- `soniq-program/`: Soniq as it is today.
- Everything else: the first version, from when the project was called EarBot, and the [build log](build-log.md).

Built by Akileash Saravanan for the Cyberwave Builders program, Simulation Track.
