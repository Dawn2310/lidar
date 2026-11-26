"""Configuration: packaged defaults merged with the car's own saved files."""

from __future__ import division

import copy
import json
import os

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = os.path.join(PACKAGE_DIR, "config.json")
STATE_DIR = os.path.expanduser(os.environ.get("JNC_STATE_DIR", "~/.config/jetson_nano_claude"))
CALIBRATION = os.path.join(STATE_DIR, "calibration.json")
SETTINGS = os.path.join(STATE_DIR, "settings.json")
CACHE_DIR = os.path.expanduser(os.environ.get("JNC_CACHE_DIR", "~/.cache/jetson_nano_claude"))


def merge(base, extra):
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def read_json(path, default=None):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (IOError, OSError, ValueError):
        return default


def write_json(path, data):
    folder = os.path.dirname(path)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def load(path=None):
    with open(DEFAULTS, "r") as f:
        config = json.load(f)
    if path:
        config = merge(config, read_json(path, {}))
    saved = read_json(SETTINGS, {})
    if saved:
        config = merge(config, saved)
    return config


def save_settings(changes):
    write_json(SETTINGS, merge(read_json(SETTINGS, {}), changes))
