"""Load Soniq settings from config/soniq.json (override the path with SONIQ_CONFIG)."""
import json, os

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "soniq.json")

def load_config(path=None):
    path = path or os.environ.get("SONIQ_CONFIG") or DEFAULT_PATH
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"Soniq config not found: {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"Soniq config is not valid JSON ({path}): {e}")
