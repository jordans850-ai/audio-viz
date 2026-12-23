"""
Themes: colour palettes, scene pools and default film looks, plus free-text matching.

A palette has five roles, given in sRGB and converted to linear light for rendering:
shadow (ambient), key, fill, hot (highlights/suns) and horizon (haze and glow).
"""

from __future__ import annotations

import copy
import re
import zlib

import numpy as np

# The legacy RGB keys (bg/accent/secondary/particle_color/motion/shape) feed the
# image-prompt generator in ai_keyframes.py.


def _t(label, palette, scenes, look, particles, motion="float_slow", shape="circle", desc=""):
    rgb = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in palette]
    return {
        "label": label, "desc": desc, "palette": rgb, "scenes": scenes, "look": look, "particles": particles,
        "bg": rgb[0], "accent": rgb[1], "secondary": rgb[2], "particle_color": rgb[3],
        "motion": motion, "shape": shape, "intensity": 1.0,
    }


THEME_PRESETS = {
    "cosmic-space": _t("Cosmic Space", ["#04061a", "#4fb3ff", "#9a4dff", "#ffe3c0", "#2a3a9c"],
                       ["planet", "nebula", "blackhole", "bulkhead"], "clean", "stars",
                       desc="Nebula flight, ringed giants, a lensed black hole"),
    "black-hole": _t("Black Hole", ["#030306", "#ff9a4a", "#ff5a1f", "#fff0d8", "#2a2438"],
                     ["blackhole", "planet", "nebula"], "kodak", "stars", shape="ring",
                     desc="Ray-traced accretion disk, bent starlight"),
    "neon-cyberpunk": _t("Neon Cyberpunk", ["#06041a", "#00ffd0", "#ff1f7a", "#ffd0f0", "#5a1c9a"],
                         ["street", "bulkhead", "tunnel_panels", "street_low"], "neon-noir", "rain", "pulse_fast",
                         "triangle", "Rain-slick megacity, neon canyons"),
    "night-race": _t("Night Race", ["#05060f", "#19e0ff", "#ff3a2a", "#fff2e0", "#2a3f8a"],
                     ["circuit", "circuit_low", "street_low", "tunnel_rings"], "blockbuster", "sparks", "pulse_fast",
                     "ray", "Supercars, wet asphalt, nitro on the drop"),
    "rave-laser": _t("Rave Laser", ["#03040a", "#19ff6a", "#2a5cff", "#f0fff4", "#1a2a5a"],
                     ["stage", "tunnel_rails", "kaleido", "tunnel_panels"], "neon-noir", "dust", "pulse_fast",
                     "ray", "Warehouse lasers, LED wall, hands up"),
    "ocean-deep": _t("Ocean Deep", ["#020c1c", "#19d3ff", "#1a5cff", "#d8fff4", "#0d4a7a"],
                     ["sea", "cloudsea", "sea_low"], "cold-steel", "dust", "drift", "wave",
                     "Moonlit swell, bioluminescent crests"),
    "firestorm": _t("Firestorm", ["#0d0302", "#ff4a0c", "#ff8a1a", "#ffe9a8", "#7a1c08"],
                    ["lava", "fire", "firering"], "kodak", "embers", "rise_fast", "flame",
                    "Lava fields, walls of flame, embers"),
    "geometric-minimal": _t("Geometric", ["#0b0c12", "#eef2ff", "#8fa0d8", "#ffffff", "#3a415e"],
                            ["portals", "tunnel_rings", "kaleido"], "bleach", "dust", "rotate", "polygon",
                            "Monochrome portals, clean light"),
    "vaporwave": _t("Vaporwave", ["#12062a", "#ff5fc4", "#4fd6ff", "#ffe08a", "#b03ab8"],
                    ["synthwave", "sea_sunset", "portals"], "vhs", "dust", "glitch", "square",
                    "Striped sun, mirror sea, pastel haze"),
    "retro-80s": _t("Retro 80s", ["#0c0420", "#ff3d9a", "#ff9a3c", "#ffe27a", "#6a1f9a"],
                    ["synthwave", "circuit", "tunnel_rings"], "vhs", "stars", "roll", "star",
                    "Outrun grid, chrome sunset, VHS"),
    "nature-forest": _t("Forest", ["#04100a", "#5fe08a", "#b8ff6a", "#fff0c0", "#3c8a66"],
                        ["forest", "ridges", "cloudsea"], "kodak", "fireflies", "sway", "organic",
                        "Light shafts, mist, ridgelines"),
    "dark-gothic": _t("Dark Gothic", ["#05020a", "#b0203c", "#6a2cc8", "#ffd7a0", "#3a1440"],
                      ["cathedral", "forest", "firering"], "bleach", "dust", "drift_slow", "crystal",
                      "Cathedral corridors, stained-glass shafts"),
    "abstract-particles": _t("Abstract", ["#0a0614", "#ff5a5a", "#4fb0ff", "#fff0e0", "#5a2a7a"],
                             ["kaleido", "nebula", "tunnel_rails"], "technicolor", "dust", "chaos", "blob",
                             "Kaleidoscopic fractals, liquid colour"),
    "anime-style": _t("Anime", ["#12142e", "#ff4f6e", "#6fb8ff", "#fff0d8", "#5a5ac0"],
                      ["torii", "cloudsea", "ridges"], "technicolor", "petals", "burst", "ring",
                      "Torii over still water, giant moon, petals"),
    "photo-realistic": _t("Golden Hour", ["#0a0d14", "#ffb066", "#5f93d0", "#fff1d8", "#c8794a"],
                          ["cloudsea", "ridges", "sea_sunset"], "blockbuster", "dust", "sweep", "ray",
                          "Above the clouds, god rays, mountain light"),
}

_KEYWORDS = [
    ("black hole", "black-hole"), ("blackhole", "black-hole"), ("interstellar", "black-hole"), ("wormhole", "black-hole"),
    ("rac", "night-race"), ("car", "night-race"), ("drift", "night-race"), ("highway", "night-race"),
    ("speed", "night-race"), ("drive", "night-race"), ("nitro", "night-race"), ("f1", "night-race"),
    ("rave", "rave-laser"), ("laser", "rave-laser"), ("techno", "rave-laser"), ("club", "rave-laser"),
    ("festival", "rave-laser"), ("edm", "rave-laser"), ("warehouse", "rave-laser"), ("dj", "rave-laser"),
    ("cyber", "neon-cyberpunk"), ("vapor", "vaporwave"), ("synthwave", "retro-80s"), ("outrun", "retro-80s"),
    ("80", "retro-80s"), ("retro", "retro-80s"), ("neon", "neon-cyberpunk"), ("city", "neon-cyberpunk"),
    ("tech", "neon-cyberpunk"), ("goth", "dark-gothic"), ("cathedral", "dark-gothic"), ("horror", "dark-gothic"),
    ("anime", "anime-style"), ("japan", "anime-style"), ("sakura", "anime-style"), ("torii", "anime-style"),
    ("ocean", "ocean-deep"), ("sea", "ocean-deep"), ("water", "ocean-deep"), ("underwater", "ocean-deep"),
    ("fire", "firestorm"), ("flame", "firestorm"), ("lava", "firestorm"), ("burn", "firestorm"), ("volcan", "firestorm"),
    ("forest", "nature-forest"), ("nature", "nature-forest"), ("jungle", "nature-forest"), ("woods", "nature-forest"),
    ("minimal", "geometric-minimal"), ("geometric", "geometric-minimal"), ("monochrome", "geometric-minimal"),
    ("space", "cosmic-space"), ("cosmic", "cosmic-space"), ("star", "cosmic-space"), ("galaxy", "cosmic-space"),
    ("planet", "cosmic-space"), ("sunset", "photo-realistic"), ("sunrise", "photo-realistic"), ("cloud", "photo-realistic"),
    ("mountain", "photo-realistic"), ("golden", "photo-realistic"), ("realis", "photo-realistic"),
    ("abstract", "abstract-particles"), ("particle", "abstract-particles"), ("psychedelic", "abstract-particles"),
    ("trippy", "abstract-particles"), ("dark", "dark-gothic"), ("hot", "firestorm"), ("deep", "ocean-deep"),
]

_COLORS = {
    "red": "#ff2a2a", "crimson": "#d0143c", "orange": "#ff7a1a", "amber": "#ffb020", "gold": "#ffc23a",
    "golden": "#ffc23a", "yellow": "#ffe23a", "lime": "#a8ff2a", "green": "#22ff6a", "emerald": "#14c878",
    "teal": "#14d2c0", "cyan": "#1ae6ff", "blue": "#2a6cff", "indigo": "#4a3cff", "purple": "#9a3cff",
    "violet": "#a04cff", "magenta": "#ff2ad0", "pink": "#ff5fae", "white": "#f4f6ff", "silver": "#c8d0e0",
}


def _hex(h: str) -> tuple:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def infer_theme(theme_str: str) -> dict:
    """
    Resolve a preset id or free text to a theme. Text can name a world and up to two
    colours ("red and gold race", "teal cathedral"); unknown text picks a stable preset.
    """
    ts = (theme_str or "").lower().strip()
    if ts in THEME_PRESETS:
        return {**copy.deepcopy(THEME_PRESETS[ts]), "id": ts}

    match = next((p for kw, p in _KEYWORDS if re.search(r"\b" + re.escape(kw), ts)), None)
    if match is None:
        # crc32, not hash(): Python salts str hashes, which would change the look on every restart.
        names = sorted(THEME_PRESETS)
        match = names[zlib.crc32(ts.encode()) % len(names)] if ts and ts != "default" else "cosmic-space"
    theme = {**copy.deepcopy(THEME_PRESETS[match]), "id": match, "_custom": True, "_prompt": theme_str}

    found = sorted((ts.find(c), c) for c in _COLORS if re.search(rf"\b{c}\b", ts))
    colors = list(dict.fromkeys(_COLORS[c] for _, c in found))[:2]
    if colors:
        key = np.array(_hex(colors[0]), float)
        fill = np.array(_hex(colors[1]), float) if len(colors) > 1 else key * .55 + np.array(theme["palette"][2]) * .45
        pal = [key * .045, key, fill, key * .15 + 255 * .85, (key + fill) * .5 * .42]
        theme["palette"] = [tuple(int(v) for v in np.clip(c, 0, 255)) for c in pal]
        theme.update(bg=theme["palette"][0], accent=theme["palette"][1], secondary=theme["palette"][2],
                     particle_color=theme["palette"][3])
    return theme


def linear_palette(theme: dict) -> np.ndarray:
    c = np.array(theme["palette"], np.float64) / 255.0
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype(np.float32)
