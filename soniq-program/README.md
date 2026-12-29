# Soniq

**A home robot for people who can't hear the house.**

Soniq listens for any sound that's louder than the room, drives to where it's loudest, names the sound, looks with its camera, and sends one clear alert: what it heard, where it went, and what it saw.

It isn't trained on a list of sounds. A smoke alarm, a leak and a crying baby all go through the same six steps.

![Soniq following a crying baby through the bedroom doorway in the offline home](docs/offline-crying_baby.svg)

*Offline test home (synthetic acoustics). Green lines: where the 16-mic array heard the cry from at each stop. It points at the doorway, not through the wall.*

## How it works

| | Step | What Soniq does |
|---|---|---|
| 1 | **Hear** | Learns how loud the room is, then reacts to anything 10 dB louder |
| 2 | **Find the direction** | Runs SRP-PHAT on the 16-mic array: the phase-only cross-correlation of all 120 mic pairs, scanned over 360 degrees, using the real mic layout of the Cyberwave mic-array twin |
| 3 | **Follow** | Heads where the sound comes from, around furniture, with big steps while it's far and smaller ones as it gets loud. If the sim is still loading and turns a drive down, Soniq waits and asks again for up to 45 seconds. If the direction is unclear it probes for the louder side. It stops once the directions cross less than 0.8 m away (up to 1.6 m when water is in the way) and it's getting louder the way it should near a source. If they don't cross clearly, it stops when the direction swings round and it's no longer getting louder |
| 4 | **Name** | Asks YAMNet, Google's open sound model (521 everyday sounds), what it's hearing, using the clips from the loudest spots |
| 5 | **Look** | Turns to face the sound, from about 1 m away (1.4 m for alarms, which hang high on a wall) and on the long side of any furniture the sound is in. Then it turns the camera itself toward the sound, takes a close-up, tells a vision model what it heard, and asks what in the picture could be making that sound |
| 6 | **Report** | Pops up on your phone with the picture, posts an alert in Cyberwave, and saves the run |

The floor plan is only used to avoid bumping into things, to keep off puddles and to pick a clear spot for the picture. Soniq is never told which sound is playing or where.

In the phone app you can watch it decide: the direction it hears shows on the camera view and on a small radar, and each stop gets a line like "Heard it 34° left, 94% sure · sounds like crying, sobbing".

**Aiming the camera.** The mic array is flat, so it hears which way a sound comes from but not how high it is. Soniq gets the height from the picture instead. It tips the camera down 8° for one wide look and checks the strip of the picture in the sound's direction for something that stands out in colour from what's around it, like a red box on a white wall or a puddle on a wooden floor. It expects alarms, bells and sirens to be up high and everything else near the floor, because of what YAMNet called the sound, and then turns the camera mount there. The picture you get is a close-up cut from that view: 45° wide, or 95° for something on the floor, since a spill spreads out and the thing it comes from is next to it. If nothing stands out, you get a wider view toward the sound, and if the sound is at a piece of furniture, like a crib, it's wide enough to get the whole piece in. The camera goes back to straight ahead afterwards. If it doesn't turn (Soniq compares the pictures before and after to check), you get the plain picture straight ahead.

**What the camera model is asked.** It gets the exact picture you get in the alert, so the words fit it. If that call fails, Soniq sends the same picture through the **Soniq close-up** workflow in Cyberwave. If that fails too, the **Soniq look** workflow takes its own picture through the whole lens, and the alert then says "In the wider view, not this close-up". The model also gets YAMNet's names for the sound and how sure YAMNet was, as a hint only. It's asked to describe only what it can see, and to say "I can't see what's making the sound" when that's the case. For an unclear sound it's told that Soniq couldn't tell. One picture can't show that everything is fine, so if the model still says "nothing looks wrong", Soniq leaves that part out of the alert.

**Keeping dry.** Driving through a puddle would ruin the rover, so Soniq treats water as a place it may never go, on the way as well as at the stop.

- **Puddles on the floor plan:** the middle of the rover plans to stay 32 cm from their edge, and the rover reaches 15 cm. It stops at the water's edge and takes the picture from there. The puddles come from the scene's layout (`water` in `scenes/soniq_home.json`); Soniq doesn't spot them with its camera.
- **Water it only hears:** when YAMNet says the sound is water and the floor plan shows none there, Soniq listens from the side to work out how far off it is, then keeps the middle of the rover about 1.2 m from where the sound could be. This needs the sound to be recognized as water first, and a quiet drip often isn't until the rover is close, so it can't promise to miss a puddle that isn't on the floor plan.
- **Last check:** before each drive, the robot itself refuses one that would bring its edge within 5 cm of water.

**Sound map.** As it goes, Soniq draws its own map from what it heard: a dot for each stop (darker is louder), a line for the direction the array heard, and a ring where those lines cross. That crossing is a least-squares triangulation from its own measurements. For the baby, the lines first cross at the bedroom doorway, which is where the cry comes out; once Soniq is through the door, it only counts what it hears inside. The map doesn't show walls: Soniq has no camera or lidar mapping, and it drives around furniture using the scene's layout.

## Run it on your computer

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/). With a Cyberwave API key Soniq drives the sim; without one it runs the offline test home, so anyone can try it.

1. Get the code and open a terminal in this folder.
2. Make your settings file:
   ```bash
   cp .env.example .env
   ```
3. To use the sim, open `.env` in a text editor and paste your key after `CYBERWAVE_API_KEY=`. The key stays in that file on your computer, and git ignores `.env`, so it never gets committed. Leave it empty to try the offline test home.
4. Start Soniq and its phone app with one command:
   ```bash
   docker compose up --build
   ```
5. Open the app:
   - **On this computer:** http://localhost:8080
   - **On your phone:** join the same Wi-Fi and open `http://<your computer's address>:8080`. On Windows, `ipconfig` shows it as IPv4 Address. On a Mac it's in System Settings, Wi-Fi, Details. If Windows asks whether Docker may use the network, allow it on private networks.
   - **Full screen:** on iPhone, tap Share, then Add to Home Screen. On Android, use the browser menu's Add to Home screen.
6. For the sim: open the scene in Cyberwave, switch the **Soniq close-up** and **Soniq look** workflows (the backups for describing the picture) to Active and start the simulation. The clock icon in the app opens past reports. The gear icon opens the settings; **Check setup** there says what's ready and how to fix what isn't (or run `docker compose run --rm soniq check`).
7. Play a sound: tap one under **What's playing** in the settings, or turn a speaker on in Cyberwave. With the app open, Soniq goes by itself as soon as a sound plays. When it stops, a full-screen alert pops up: what it is, which room, the camera picture, what the camera saw, and one thing to do.
8. For another take, open the settings and tap **Reset**: it clears the screen and drives the rover back to its start spot. Restarting the simulation works too.
9. When you're done, stop the simulation, set **Soniq close-up** and **Soniq look** back to Inactive, and press Ctrl+C in the terminal.

Each run saves `runs/<time>-<sound>.json`, a `.svg` top-down map, and the camera picture as `.jpg`. The alert also appears in Cyberwave.

**What the alert says.** It's written for someone who can't hear the sound. The picture comes first, with the plain words on it, then what to do and one whole sentence from the camera, word for word. When that sentence is about the wider view and not the picture shown, the alert says so. Everything else (YAMNet's score, decibels, moves, the sound map, all the camera's words) sits behind **Details**, on the main screen too.

- **The room** comes from where Soniq stopped and where the directions it heard cross, looked up in the `rooms` boxes in `scenes/soniq_home.json`. If it didn't reach the sound, or those two disagree, the alert leaves the room out. The names are yours to change. In a home without `rooms`, there's no room name.
- **How urgent it is** goes by the kind of sound. A smoke or fire alarm says Urgent and "Get out now." in red, right on the picture, and **Send to someone** becomes the big button. A possible gunshot or explosion is urgent too. Sounds that can mean danger (an unnamed alarm, breaking glass, a scream, hissing) say Check now in amber, and water says Check soon. A crying baby or a doorbell stays calm. Colour only ever repeats what a word says.
- **When** counts from the moment Soniq first heard it. It doesn't keep listening after it stops, so the alert never says the sound is still going.
- **Send to someone** opens your phone's own share sheet with the words and the picture, and you pick who gets it. Soniq sends nothing by itself, and never the app's link. It says when the alert came from a simulation. Phones only allow this on a secure page, so the button shows with the https link or on `localhost`, not at a plain Wi-Fi address.
- **What to do** goes by the sound first, then by what the camera saw, and it comes first on the lock screen too. The lines are written by hand in `soniq/alert.py` for 20 kinds of sound. No model makes them up. If the camera's words mention fire or smoke, someone lying on the floor, water or broken glass, the alert adds a line that starts with "The camera may see". Those words come from a model and can be wrong, so the camera can only add a warning. It never makes a smoke alarm sound safer. A sound Soniq isn't sure about says so and gets no advice of its own, and any other sound (music, a vacuum) gets none. It doesn't say to text 911: in Canada, Text with 9-1-1 only works after you register with your carrier, and it starts with a call.

Soniq isn't a certified alarm. Keep your smoke alarms, and a strobe or bed shaker if you use one.

About alerts: the alert flashes the screen edge and, on Android, vibrates. iPhones don't let web pages vibrate. System notifications need a secure page, so they work on the computer at `localhost` (tap **Turn on alerts**), but not at a plain Wi-Fi address. For a phone, see the next part.

### Alerts on your lock screen

Soniq can send a real notification, with its own name and logo, when a run finds a sound. It's off unless you turn it on. An iPhone needs iOS 16.4 or later.

1. Start Soniq with the alerts on:
   ```bash
   docker compose run --rm --service-ports -e SONIQ_PHONE_ALERTS=cloudflare soniq
   ```
   After a few seconds it prints a QR code and a link. The link is a free [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/): no account, but Cloudflare's terms apply.
2. Scan the code with the phone's camera and open it in Safari (iPhone) or Chrome (Android).
3. iPhone: tap Share, then Add to Home Screen, and open Soniq from the home screen. Alerts only work from there.
4. In the app, tap the gear, scroll down, tap **Turn on alerts** and allow them. One arrives right away to show it works.
5. Lock the phone and start a run. To try it without a Cyberwave key, add `serve --offline` to the end of the command in step 1.

Keep the app open on the computer (http://localhost:8080) while the phone is locked: Soniq only goes by itself while the app is open somewhere.

- **The link:** whoever has it can start runs and see the pictures, so keep it to yourself. It has a secret key in it, and without the key the address shows nothing about your home. It's new every time Soniq starts and stops working when Soniq stops, so after a restart delete the old Soniq from the home screen and add the new one.
- **A lasting address:** set `SONIQ_PHONE_ALERTS=own` and put your own private https address in front of port 8080, for example with [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve). Port 8080 asks for no key, so don't make that address public.
- **What leaves your computer:** the notification goes through the phone maker's push service (Apple's for an iPhone), encrypted so only your phone can read it. The keys and the list of phones stay in `runs/.phone` on your computer.
- **If it can't be sent**, for example with no internet, the terminal says so and everything else works the same.

Other commands:

```bash
docker compose run --rm soniq check                        # is everything ready for a run on the sim?
docker compose run --rm soniq offline --sound fire_alarm   # one run in the terminal, no account needed
docker compose run --rm soniq run                          # one run on the sim in the terminal
docker compose run --rm soniq sounds                       # what YAMNet hears in each test sound
docker compose run --rm --entrypoint pytest soniq          # the tests, no account needed
```

### Who picks where to drive

A planner trained with reinforcement learning decides where Soniq drives next, and rules written by hand take over if it gets stuck. On 300 random homes with simulated hearing it found 273 sounds and the rules alone found 158, but it drives a bit further. To use only the rules, put `SONIQ_PLANNER=rules` in `.env` and start Soniq again. The numbers and how it was trained are in [docs/rl.md](docs/rl.md).

## The test home

The Cyberwave scene is a small apartment with four sounds. One plays at a time, and Soniq is never told which.

| Sound | Where | What Soniq names it |
|---|---|---|
| Slow leak | Under the kitchen sink | Drip |
| Burst pipe | Laundry corner | Drip |
| Fire alarm | By the front door | Smoke detector, smoke alarm |
| Crying baby | Bedroom crib, behind a wall with a doorway | Baby cry, infant cry |

The leak, pipe and baby are recorded, public-domain (CC0) sounds. The fire alarm is a synthetic 3.1 kHz T3 pattern. Sources are in [sounds/CREDITS.md](sounds/CREDITS.md).

## Results so far

Offline test home (synthetic acoustics), 8 runs per sound, Dec 24 2026, with the hand-written rules picking the stops. The learned planner's numbers are in [docs/rl.md](docs/rl.md). "Found" means it stopped within 0.8 m of the sound, or at the water's edge within 1.6 m of it, with no wall in between. "Aimed" means the camera then faced within 25° of the sound from under 1.8 m, with no wall in between. Raw numbers: `docs/offline-benchmark-direction.json` and `docs/offline-benchmark-loudness.json`, made by `scripts/benchmark.py`.

| Sound | Direction + loudness: found | Aimed | Median trip | Loudness only: found | Aimed | Median trip |
|---|---|---|---|---|---|---|
| Fire alarm | 8 of 8 | 8 of 8 | 4 stops, 3.6 m | 8 of 8 | 8 of 8 | 24 stops, 9.1 m |
| Burst pipe | 8 of 8 | 8 of 8 | 6 stops, 5.4 m | 8 of 8 | 8 of 8 | 65 stops, 28.0 m |
| Slow leak | 8 of 8 | 8 of 8 | 6 stops, 5.4 m | 8 of 8 | 8 of 8 | 58 stops, 26.0 m |
| Crying baby | 8 of 8 | 8 of 8 | 7 stops, 4.5 m | 5 of 8 | 0 of 8 | 53 stops, 17.3 m |

Hearing the direction cuts the stops to about a sixth or less, and the distance driven to 40% or less. It also gets the baby through the doorway every time. With direction finding, YAMNet's label fit on every run: Smoke detector for the alarm, Drip for the leak, Drip or Water tap for the burst pipe, Baby cry for the baby. Over all of those drives, the rover's edge never came closer than 17 cm to a puddle. Before this rule it drove up to 35 cm into the burst pipe's.

## What's real and what isn't

- **Real:** the Cyberwave MuJoCo sim, the rover driving through the scene, its camera picture, the alert, the phone app, and YAMNet running on every clip.
- **Synthetic:** the offline home's acoustics (loudness falls with distance, each interior wall costs 10 dB, sound also bends through open doorways) and the 16-mic array signals built from those sound paths, plus eight random wall reflections and hiss on every mic. In the sim today, hearing uses the same model with the rover's real position (`SONIQ_EARS=scene`). The cloud sim streams one mono mic, so 16-mic direction finding can't run on sim audio yet; the SRP-PHAT code itself is real and tested. With `SONIQ_EARS=live`, Soniq uses loudness alone.
- **Known limits:** close to the sound the direction swings around, so Soniq stops beside it rather than on it, which can be just outside a cabinet or a crib. Real rooms echo more than the model, which would make the direction less sure; Soniq then falls back to probing for the louder side. Obstacle avoidance uses the scene's floor plan, not the camera. The rover's own head blocks the camera when it's tilted up between about 5° and 45°, so for anything high Soniq tilts to 50° and cuts the close-up from the lower part of that view. The close-up is a digital zoom, so small things look soft, and it goes by what stands out: a more colourful thing right beside the real problem could win.

## Layout

```
soniq/            hearing, direction finding (array.py), search, naming, aiming the camera (aim.py), report; the offline home and the Cyberwave robot
soniq/webapp/     the phone app (one page, installable to the home screen)
soniq/alert.py    what the alert says first: plain name, room, colour, what to do
soniq/push.py     lock screen alerts, and tunnel.py for their https link (both off unless you turn them on)
scenes/           floor plan and test sounds for the Cyberwave scene
sounds/           the four test sounds and their credits
tests/            run without an account
docs/             maps and results from offline runs
scripts/          the offline benchmark
training/         how the learned planner was trained and compared (needs torch and numba)
```
