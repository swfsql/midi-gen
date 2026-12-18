#!/usr/bin/env python3
"""Generate SliceAr v0.11.0 model_config.json and training_config.json into cfg/<name>/.

Usage:
    python3 tmp/rs-music/gen.py <name> [key=val ...]

Key knobs:
  Model:
    n_layer=10       d_model=384      state_rank=128   per_head_dim=32
    mimo_rank=4      rot=Complex2D|Quaternion4D|Rotor4D|Real1D
    rot_frac=1.0     rot_range=2.0    d_inner=256      n_enc=2   n_dec=2
    inner_heads=4    inner_mlp=512    mlp_dim=768      mgr=4     start_latents=4
    dropout=0.1      tiers=4          n_virtual=none   chunk_len=64
    max_events=12    active_harmony=1 active_voices=1  beat_phase=1

  Training:
    bs=2             win=512          max_win=none     max_steps=4000
    epochs=500       lr=3e-4          min_lr=3e-5      warmup=200
    lr_steps=20000   wd=0.1           trans=5          perm_v=0
    style_drop=0.15  ckpt_secs=900    ckpt_hist=2      max_runtime=none
    sample_song=runescape-garden.mid  sample_seed=32   sample_max=128
    long_slices=512  val=1            vram_cleanup=8   seed=42
    buckets=none|512,768,1024,1536,2048,3072           batch_slices=0
    tier_src=deconf|raw|mood
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_PATH = os.path.join(HERE, "val_split.json")
DECONF_PATH = os.path.join(HERE, "stats", "deconfounded_split.json")
META_PATH = os.path.join(HERE, "stats", "corpus_metadata.json")
MOOD_IDS = {
    "classic_melodic": 0,
    "ambient_dungeon": 1,
    "upbeat_combat": 2,
    "exotic_folk_festive": 3,
}


def parse_opt_int(v):
    if v in (None, "none", "None", "null", ""):
        return None
    return int(v)


def parse_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes", "on")


def mgr_residuals(total_layers: int, n_stream: int):
    if n_stream <= 1:
        return "Standard"
    mixing = total_layers - (n_stream - 1)
    assert mixing > 0, f"total_layers ({total_layers}) must exceed n_stream - 1 ({n_stream - 1})"
    beta = (1.0 / (1.0 + math.exp(3.0))) * math.sqrt(21.0 / mixing)
    init_bias = -math.log(1.0 / beta - 1.0)
    offset = -init_bias / (n_stream - 1)
    return {
        "MultiGate": {
            "n_stream": n_stream,
            "init_bias": init_bias,
            "init_bias_offset": offset,
            "per_virtual_layer": True,
        }
    }


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    name = sys.argv[1]
    kv = {}
    for arg in sys.argv[2:]:
        if "=" not in arg:
            sys.exit(f"bad arg (expected key=val): {arg}")
        k, v = arg.split("=", 1)
        kv[k] = v

    def get(k, default):
        return kv.get(k, default)

    n_layer = int(get("n_layer", 10))
    d_model = int(get("d_model", 384))
    state_rank = int(get("state_rank", 128))
    per_head_dim = int(get("per_head_dim", 32))
    mimo_rank = int(get("mimo_rank", 4))
    rot = get("rot", "Complex2D")
    rot_frac = float(get("rot_frac", 1.0))
    rot_range = float(get("rot_range", 2.0))
    d_inner = int(get("d_inner", 256))
    n_enc = int(get("n_enc", 2))
    n_dec = int(get("n_dec", 2))
    inner_heads = int(get("inner_heads", 4))
    inner_mlp = int(get("inner_mlp", 512))
    mlp_dim = parse_opt_int(get("mlp_dim", 768))
    mgr = int(get("mgr", 4))
    start_latents = int(get("start_latents", 4))
    dropout = float(get("dropout", 0.1))
    tiers = int(get("tiers", 4))
    n_virtual = parse_opt_int(get("n_virtual", "none"))
    chunk_len = int(get("chunk_len", 64))
    max_events = int(get("max_events", 12))
    active_harmony = parse_bool(get("active_harmony", 1))
    active_voices = parse_bool(get("active_voices", 1))
    beat_phase = parse_bool(get("beat_phase", 1))

    bs = int(get("bs", 2))
    win = int(get("win", 512))
    max_win = parse_opt_int(get("max_win", "none"))
    max_steps = parse_opt_int(get("max_steps", 4000))
    epochs = int(get("epochs", 500))
    lr = float(get("lr", 3e-4))
    min_lr = float(get("min_lr", 3e-5))
    warmup = int(get("warmup", 200))
    lr_steps = int(get("lr_steps", max_steps if max_steps else 100000))
    wd = float(get("wd", 0.1))
    trans = int(get("trans", 5))
    perm_v = parse_bool(get("perm_v", 0))
    style_drop = float(get("style_drop", 0.15))
    ckpt_secs = int(get("ckpt_secs", 900))
    ckpt_hist = int(get("ckpt_hist", 2))
    max_runtime = parse_opt_int(get("max_runtime", "none"))
    sample_song = get("sample_song", "runescape-garden.mid")
    if sample_song in ("none", "None", "null", ""):
        sample_song = None
    sample_seed = int(get("sample_seed", 32))
    sample_max = int(get("sample_max", 128))
    long_slices = int(get("long_slices", 512))
    use_val = parse_bool(get("val", 1))
    vram_cleanup = int(get("vram_cleanup", 8))
    seed = int(get("seed", 42))
    buckets_raw = get("buckets", "none")
    if buckets_raw in (None, "none", "None", "null", ""):
        length_buckets = []
    else:
        length_buckets = [int(x) for x in buckets_raw.split(",") if x.strip()]
    batch_slices = int(get("batch_slices", 0))

    split = json.load(open(SPLIT_PATH, "r", encoding="utf-8"))
    val_songs = split["val_songs"] if use_val else []
    tier_src = get("tier_src", "deconf")
    if tiers <= 0:
        song_tiers = {}
    elif tier_src == "raw":
        song_tiers = split["song_tiers"]
    elif tier_src == "deconf" and os.path.exists(DECONF_PATH):
        song_tiers = json.load(open(DECONF_PATH, "r", encoding="utf-8"))["song_tiers"]
    elif tier_src == "mood" and os.path.exists(META_PATH):
        meta = json.load(open(META_PATH, "r", encoding="utf-8"))
        song_tiers = {
            s["file"]: MOOD_IDS.get(s.get("style_mood"), 0)
            for s in meta["songs"]
        }
    else:
        song_tiers = split["song_tiers"]

    total_layers = n_virtual if n_virtual is not None else n_layer
    model_cfg = {
        "n_layer": n_layer,
        "mamba_block": {
            "d_model": d_model,
            "state_rank": state_rank,
            "expand": 1,
            "per_head_dim": per_head_dim,
            "ngroups": 1,
            "mimo_rank": mimo_rank,
            "micro_steps": 1,
            "tap_pattern": "HorizontalCarryOver",
            "gain": "Projected",
            "kalman_kappa_init": 0.01,
            "tropical": "None",
            "a_floor": 0.0001,
            "dt_min": 0.001,
            "dt_max": 0.1,
            "dt_init_floor": 0.0001,
            "dt_limit": [0.0, 10.0],
            "has_proj_bias": True,
            "rotation_fraction": rot_frac,
            "has_outproj_norm": True,
            "rotation": rot,
            "rotation_range": rot_range,
            "siso_specialization": True,
            "siso_specialization_decode": True,
            "untied": [],
        },
        "scan_options": {
            "ssd_path": "SerialRecalculated",
            "chunk_len": chunk_len,
            "pathway": "SingleSsd",
        },
        "d_inner": d_inner,
        "n_enc_layers": n_enc,
        "n_dec_layers": n_dec,
        "inner_n_heads": inner_heads,
        "inner_mlp_dim": inner_mlp,
        "max_events_per_slice": max_events,
        "active_harmony": active_harmony,
        "active_voices": active_voices,
        "beat_phase": beat_phase,
        "start_latents": start_latents,
        "mlp_dim": mlp_dim,
        "residuals": mgr_residuals(total_layers, mgr),
        "dropout": dropout,
        "num_style_tiers": tiers,
        "n_virtual_layers": n_virtual,
        "untied": [],
    }

    train_cfg = {
        "slice": {"ppq": 24, "max_events_per_slice": max_events},
        "optimizer": {
            "grad_clipping": {"Norm": 1.0},
            "beta_1": 0.9,
            "beta_2": 0.999,
            "epsilon": 1e-5,
            "weight_decay": wd,
            "cautious_weight_decay": True,
            "amsgrad": False,
        },
        "run": {
            "batch_size": bs,
            "num_epochs": epochs,
            "seed": seed,
            "randomize_seed": False,
            "learning_rate": lr,
            "lr": {
                "CosineAnnealing": {
                    "total_training_steps": lr_steps,
                    "max_lr": lr,
                    "min_lr": min_lr,
                    "warmup_training_steps": warmup,
                }
            },
            "checkpoint_secs": ckpt_secs,
            "checkpoint_history_limit": ckpt_hist,
            "max_runtime_secs": max_runtime,
            "sample_song_file": sample_song,
        },
        "max_window_slices": win,
        "max_windows_per_song": max_win,
        "sample_seed_slices": sample_seed,
        "sample_max_slices": sample_max,
        "sample_temperature": 1.0,
        "sample_top_p": 0.95,
        "sample_teacher_forced": True,
        "vram_cleanup_every": vram_cleanup,
        "val_songs": val_songs,
        "song_tiers": song_tiers,
        "transpose_semitones": trans,
        "permute_voices": perm_v,
        "style_dropout": style_drop,
        "max_steps": max_steps,
        "sample_long_slices": long_slices,
        "eval_val_at_checkpoints": use_val,
        "length_buckets": length_buckets,
        "batch_slices": batch_slices,
    }

    out_dir = os.path.join(HERE, "cfg", name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(model_cfg, f, indent=2)
    with open(os.path.join(out_dir, "training_config.json"), "w", encoding="utf-8") as f:
        json.dump(train_cfg, f, indent=2)
    print(f"Wrote {out_dir}/{{model,training}}_config.json")


if __name__ == "__main__":
    main()
