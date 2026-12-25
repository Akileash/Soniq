"""`soniq check`: is everything ready for a run on the Cyberwave sim? Each line says what's wrong and how to fix it."""
from __future__ import annotations

import os
from typing import Optional


def run_checks(cfg: dict, sound: Optional[str] = None) -> list[dict]:
    out = []

    def add(name, ok, detail, fix=""):
        out.append({"name": name, "ok": bool(ok), "detail": detail, "fix": "" if ok else fix})

    if not os.environ.get("CYBERWAVE_API_KEY"):
        add("API key", False, "CYBERWAVE_API_KEY is empty", "Paste your key into .env, then start Soniq again.")
        return out
    add("API key", True, "found in .env (not shown)")
    try:
        from cyberwave import Cyberwave
        cw = Cyberwave(mode="simulation")
    except Exception as e:
        add("Cyberwave", False, f"couldn't connect: {e}", "Check the key and your internet connection.")
        return out
    try:
        rover = cw.twin(twin_id=cfg["rover"], environment_id=cfg["environment"])
        add("Rover", True, f"{cfg['rover']} in {cfg['environment']}")
    except Exception as e:
        add("Rover", False, f"not found: {e}", "Check SONIQ_ROVER and SONIQ_ENVIRONMENT in .env.")
        return out
    pos = None
    try:
        t = rover.pose.get(timeout=8.0).translation_dict()
        if t and t.get("x") is not None:
            pos = (float(t["x"]), float(t["y"]))
    except Exception:
        pass
    add("Simulation", pos is not None,
        f"running, rover at ({pos[0]:.2f}, {pos[1]:.2f})" if pos else "no live position from the rover",
        "Open the scene in Cyberwave and start the simulation, then check again.")
    try:
        jpg = rover.get_frame("bytes", source="cloud")
        add("Camera", bool(jpg), f"front camera frame, {len(jpg) // 1024} KB" if jpg else "no frame",
            "Start the simulation; the camera only streams while it runs.")
    except Exception as e:
        add("Camera", False, f"no frame: {e}", "Start the simulation; the camera only streams while it runs.")
    # the camera model comes first, so these are backups for the words in the alert
    for name, key, var in (("Soniq close-up", "close_up_workflow", "SONIQ_CLOSE_UP_WORKFLOW"),
                           ("Soniq look", "look_workflow", "SONIQ_LOOK_WORKFLOW")):
        wf_id = cfg.get(key)
        if not wf_id:
            add(f"{name} workflow", True, f"turned off ({var} is empty)")
            continue
        try:
            wf = cw.workflows.get(wf_id)
            add(f"{name} workflow", wf.is_active, f"{wf.name or wf_id}: {'active' if wf.is_active else 'inactive'}",
                f"In Cyberwave, open the {name} workflow and switch it to Active (back to Inactive after).")
        except Exception as e:
            add(f"{name} workflow", False, f"not found: {e}", f"Check {var} in .env.")
    if cfg.get("ears") == "scene":
        add("Hearing", True, "scene hearing (synthetic): pick the same sound in the app as the speaker you turned on")
    else:
        add("Hearing", True, "live mic from the sim (loudness only; not yet confirmed to deliver audio)")
    return out


def print_checks(rows: list[dict]) -> int:
    print()
    for r in rows:
        print(f"  {'OK ' if r['ok'] else 'FIX'}  {r['name']}: {r['detail']}")
        if r["fix"]:
            print(f"       {r['fix']}")
    bad = [r for r in rows if not r["ok"]]
    print("\n  Ready for a run." if not bad else f"\n  {len(bad)} to fix before a run.")
    return 0 if not bad else 1
