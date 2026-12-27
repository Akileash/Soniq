"""soniq: hear a sound, go to it, say what it is and what's there.

  soniq offline --sound fire_alarm        run in the offline home model (no account needed, synthetic hearing)
  soniq run                               run on the Cyberwave sim with your API key
  soniq sounds                            name every test sound with YAMNet
  soniq serve                             the phone app (Cyberwave sim with your key, or the offline home)
  soniq check                             is everything ready for a run on the sim?
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENE = os.environ.get("SONIQ_SCENE", os.path.join(ROOT, "scenes", "soniq_home.json"))
RUNS = os.environ.get("SONIQ_RUNS", os.path.join(ROOT, "runs"))


def _say(msg: str) -> None:
    print(f"  {msg}", flush=True)


def _save(report, plan, source, label, picture=None) -> str:
    from .draw import run_svg

    os.makedirs(RUNS, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = os.path.join(RUNS, f"{stamp}-{label}")
    with open(base + ".json", "w") as f:
        json.dump(report.to_dict(), f, indent=2, default=float)
    with open(base + ".svg", "w") as f:
        f.write(run_svg(plan, report.to_dict(), source=source))
    if picture:
        with open(base + ".jpg", "wb") as f:
            f.write(picture)
    return base


def cmd_offline(a) -> int:
    from .backends.offline import OfflineHome
    from .brain import Brain

    home = OfflineHome(SCENE, a.sound, seed=a.seed)
    print(f"\nSoniq · offline home · test sound: {a.sound} ({home.kind})")
    rep = Brain(home, home.plan, log=_say).run()
    print("\n" + rep.text())
    base = _save(rep, home.plan, tuple(home.source), a.sound)
    print(f"\nSaved {base}.json and .svg")
    return 0


def cmd_run(a) -> int:
    from .backends.cyberwave import CLOSE_UP_WORKFLOW, LOOK_MODEL, CyberwaveRobot
    from .brain import Brain
    from .scene import FloorPlan

    if not os.environ.get("CYBERWAVE_API_KEY"):
        print("CYBERWAVE_API_KEY is not set. Put it in .env (see .env.example); it is never printed or saved.")
        return 2
    plan = FloorPlan.load(SCENE)
    robot = CyberwaveRobot(
        plan,
        rover=os.environ.get("SONIQ_ROVER", "earbot/twins/rover-grounded"),
        mic=os.environ.get("SONIQ_MIC", "earbot/twins/mic-array"),
        environment=os.environ.get("SONIQ_ENVIRONMENT", "earbot/envs/earbot-lab"),
        ears=os.environ.get("SONIQ_EARS", "scene"),
        scene_path=SCENE,
        sound=a.sound,
        look_workflow=os.environ.get("SONIQ_LOOK_WORKFLOW") or None,
        look_model=os.environ.get("SONIQ_LOOK_MODEL") or LOOK_MODEL,
        close_up_workflow=os.environ.get("SONIQ_CLOSE_UP_WORKFLOW", CLOSE_UP_WORKFLOW) or None,
        mic_sensor=os.environ.get("SONIQ_MIC_SENSOR") or None,
        log=_say,
    )
    print(f"\nSoniq · Cyberwave sim · hearing: {robot.ears_mode}")
    rep = Brain(robot, plan, log=_say).run()
    print("\n" + rep.text())
    base = _save(rep, plan, None, a.sound or "live", getattr(robot, "last_picture", None))
    print(f"\nSaved {base}.json and .svg · alert posted to Cyberwave")
    return 0


def _robot_settings() -> dict:
    from .backends.cyberwave import CLOSE_UP_WORKFLOW, LOOK_MODEL

    return dict(
        rover=os.environ.get("SONIQ_ROVER", "earbot/twins/rover-grounded"),
        mic=os.environ.get("SONIQ_MIC", "earbot/twins/mic-array"),
        environment=os.environ.get("SONIQ_ENVIRONMENT", "earbot/envs/earbot-lab"),
        ears=os.environ.get("SONIQ_EARS", "scene"),
        scene_path=SCENE,
        look_workflow=os.environ.get("SONIQ_LOOK_WORKFLOW") or None,
        look_model=os.environ.get("SONIQ_LOOK_MODEL") or LOOK_MODEL,
        close_up_workflow=os.environ.get("SONIQ_CLOSE_UP_WORKFLOW", CLOSE_UP_WORKFLOW) or None,
        mic_sensor=os.environ.get("SONIQ_MIC_SENSOR") or None,
    )


def cmd_serve(a) -> int:
    from .live import Hub, random_seed
    from .scene import FloorPlan
    from .web import serve, watch_camera

    plan = FloorPlan.load(SCENE)
    with open(SCENE) as f:
        sounds = json.load(f)["test_sounds"]
    offline = a.offline or not os.environ.get("CYBERWAVE_API_KEY")
    if offline:
        from .backends.offline import OfflineHome

        def make_robot(sound):
            return OfflineHome(SCENE, sound, seed=random_seed())

        def save(rep, robot, label, picture):
            return _save(rep, plan, tuple(robot.source), label, picture)

        hub = Hub(mode="offline", runs_dir=RUNS, scene_path=SCENE, make_robot=make_robot, plan=plan, save=save,
                  sounds=sounds, needs_sound=True, pace=float(os.environ.get("SONIQ_OFFLINE_PACE", "1")),
                  place="offline test home (synthetic hearing, no camera)")
        if not a.offline:
            print("No CYBERWAVE_API_KEY in .env, so the app runs the offline test home.")
    else:
        from .backends.cyberwave import CyberwaveRobot

        cfg = _robot_settings()

        def make_robot(sound):
            return CyberwaveRobot(plan, sound=sound, log=_say, **cfg)

        def save(rep, robot, label, picture):
            return _save(rep, plan, None, label, picture)

        scene_ears = cfg["ears"] == "scene"
        hub = Hub(mode="cyberwave", runs_dir=RUNS, scene_path=SCENE, make_robot=make_robot, plan=plan, save=save,
                  sounds=sounds, needs_sound=scene_ears,
                  place="Cyberwave sim · " + cfg["environment"].split("/")[-1]
                        + (" · scene hearing (synthetic)" if scene_ears else " · live mic"))
        from .check import run_checks

        hub.check = lambda: run_checks(cfg)
        try:
            from cyberwave import Cyberwave

            cw = Cyberwave(mode="simulation")
            speakers = {k: v["speaker"] for k, v in sounds.items() if v.get("speaker")}
            if scene_ears and os.environ.get("SONIQ_AUTO", "1") != "0":
                from .watch import SimWatch

                hub.watch_sim(SimWatch(cw, cfg["environment"], speakers, log=_say))
            cam = cw.twin(twin_id=cfg["rover"], environment_id=cfg["environment"])
            watch_camera(hub, lambda: cam.get_frame("bytes", source="cloud"))
        except Exception as e:
            print(f"Live camera off: {e}")
    if a.listen:
        ok, msg = hub.start(a.listen if a.listen != "any" else None)
        print(f"Listening now: {msg}")
    push, tunnel_for = _phone_alerts(hub)
    serve(hub, port=a.port, push=push, tunnel_for=tunnel_for)
    return 0


def _phone_alerts(hub):
    """Lock screen alerts, if SONIQ_PHONE_ALERTS asks for them. Off by default."""
    how = (os.environ.get("SONIQ_PHONE_ALERTS") or "").strip().lower()
    if how in ("", "0", "off", "no", "false"):
        return None, None
    if how not in ("cloudflare", "own"):
        print(f"SONIQ_PHONE_ALERTS is {how!r}; use cloudflare or own. Phone alerts are off.")
        return None, None
    try:
        from .push import Push
        from .tunnel import Tunnel

        push = Push(os.path.join(RUNS, ".phone"), log=_say)
    except Exception as e:  # no alerts is better than no Soniq
        print(f"Phone alerts are off: {e}")
        return None, None
    hub.on_found = push.found
    return push, (lambda port: Tunnel(port, log=_say)) if how == "cloudflare" else None


def cmd_check(a) -> int:
    from .check import print_checks, run_checks

    return print_checks(run_checks(_robot_settings()))


def cmd_sounds(a) -> int:
    from .audio import load_wav
    from .classify import SoundNamer

    with open(SCENE) as f:
        d = json.load(f)
    namer = SoundNamer()
    for name, s in d["test_sounds"].items():
        labels = namer.name(load_wav(os.path.join(ROOT, s["file"])))
        print(f"{name:12s} {s['kind']:38s} " + " · ".join(str(l) for l in labels))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="soniq", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("offline", help="run in the offline home model")
    o.add_argument("--sound", default="fire_alarm", choices=["slow_leak", "burst_pipe", "fire_alarm", "crying_baby"])
    o.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run", help="run on the Cyberwave sim")
    r.add_argument("--sound", default=os.environ.get("SONIQ_SOUND"),
                   help="which test sound is playing (needed for scene hearing)")
    sub.add_parser("sounds", help="name the test sounds with YAMNet")
    sub.add_parser("check", help="is everything ready for a run on the sim?")
    s = sub.add_parser("serve", help="the phone app")
    s.add_argument("--port", type=int, default=int(os.environ.get("SONIQ_PORT", "8080")))
    s.add_argument("--offline", action="store_true", help="use the offline test home even with an API key")
    s.add_argument("--listen", default=os.environ.get("SONIQ_LISTEN_ON_START") or None,
                   help="start listening right away (a test sound name, or 'any' with live hearing)")
    a = p.parse_args(argv)
    return {"offline": cmd_offline, "run": cmd_run, "sounds": cmd_sounds, "serve": cmd_serve, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
