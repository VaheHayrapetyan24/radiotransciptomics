#!/usr/bin/env python3
"""Optuna-driven search for model and tokenizer configuration sweeps.

Usage examples:
  uv run python optuna_sweep.py --n-trials 30
  uv run python optuna_sweep.py --n-trials 50 --study-name radiogenomics_optuna
  uv run python optuna_sweep.py --n-trials 20 --log

This script samples values for the same config knobs as the cartesian sweep, writes
an individual YAML config for each trial, and runs:
  uv run train.py --config <trial_config>

The best trial is saved in a study summary file in the sweep_configs folder.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import optuna
import yaml


def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def dump_yaml(path: Path, cfg: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def normalize_path(path: str) -> str:
    return path.strip()


def set_nested_value(cfg: dict, dotted_path: str, value):
    dotted_path = normalize_path(dotted_path)
    parts = dotted_path.split(".")
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]

    if dotted_path == "tokenizer.feature_groups" and isinstance(value, dict):
        groups = cur.get("feature_groups", [])
        if not isinstance(groups, list):
            groups = []
        for group in groups:
            if isinstance(group, dict):
                group["enabled"] = False
        by_name = {g.get("name"): g for g in groups if isinstance(g, dict) and "name" in g}
        if "all" in value:
            enabled = bool(value["all"])
            for group in groups:
                if isinstance(group, dict):
                    group["enabled"] = enabled
        for name, enabled in value.items():
            if name == "all":
                continue
            if name in by_name:
                by_name[name]["enabled"] = bool(enabled)
            else:
                groups.append({"name": name, "enabled": bool(enabled), "keywords": []})
        cur["feature_groups"] = groups
        return

    cur[parts[-1]] = value


def parse_group_value_map(raw: str):
    # raw format: "clinical_demographics:off,on;clinical_pathology:off,on;..."
    states_by_group = {}
    for segment in [s.strip() for s in raw.split(";") if s.strip()]:
        if ":" not in segment and "=" not in segment:
            continue
        if ":" in segment:
            name, value_str = [p.strip() for p in segment.split(":", 1)]
        else:
            name, value_str = [p.strip() for p in segment.split("=", 1)]
        if not name:
            continue
        values = [v.strip() for v in value_str.split(",") if v.strip()]
        if not values:
            continue
        states_by_group[name] = [v.lower() in {"1", "true", "yes", "on"} for v in values]
    return states_by_group


def generate_group_map(trial, config_dict):
    feature_groups = config_dict.get("tokenizer", {}).get("feature_groups", [])
    enabled_state = {}
    for group in feature_groups:
        name = group.get("name")
        if not name:
            continue
        enabled_state[name] = bool(trial.suggest_categorical(f"fg_{name}", [False, True]))
    return enabled_state


def suggest_trial_config(trial, base_cfg: dict):
    cfg = copy.deepcopy(base_cfg)

    trial_cfg = {}
    trial_cfg["project.seed"] = trial.suggest_categorical("project.seed", [42, 49])
    trial_cfg["model.nhead"] = trial.suggest_categorical("model.nhead", [4, 8])
    trial_cfg["model.num_encoder_layers"] = trial.suggest_categorical("model.num_encoder_layers", [4, 8])
    trial_cfg["model.num_decoder_layers"] = trial.suggest_categorical("model.num_decoder_layers", [4, 8, 16])
    trial_cfg["model.activation"] = trial.suggest_categorical("model.activation", ["relu", "gelu"])
    trial_cfg["training.loss.mse_weight"] = trial.suggest_categorical("training.loss.mse_weight", [0.0, 0.5])
    trial_cfg["training.loss.pearson_weight"] = trial.suggest_categorical("training.loss.pearson_weight", [0.0, 1.0, 2.0])
    trial_cfg["training.loss.pearson_gene_weight"] = trial.suggest_categorical("training.loss.pearson_gene_weight", [0.0, 0.5, 1.0, 2.0])

    # Use the same feature group toggles as the sweep, but sample them dynamically.
    group_map = generate_group_map(trial, cfg)
    trial_cfg["tokenizer.feature_groups"] = group_map

    return trial_cfg


def build_config_from_trial(base_cfg: dict, trial_cfg: dict):
    cfg = copy.deepcopy(base_cfg)
    for path, value in trial_cfg.items():
        set_nested_value(cfg, path, value)
    return cfg


def save_trial_summary(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def parse_best_metric_from_output(output_dir: Path):
    # Look for a metrics summary file produced by training.
    candidates = list(output_dir.rglob("*.csv")) + list(output_dir.rglob("*.txt"))
    best = None
    for candidate in candidates:
        lower = candidate.name.lower()
        if "summary" in lower or "metrics" in lower or "trained_per_gene" in lower:
            continue
    
    # The repo's training prints a metrics summary to stdout and also writes output files.
    # For Optuna, we keep it simple: read CSV text if present and look for validation pearson
    # in the saved output directory. If none is found, we return a conservative value.
    metric_files = list(output_dir.rglob("*.csv"))
    for metric_file in metric_files:
        if "trained_per_gene" in metric_file.name.lower():
            try:
                import pandas as pd
                df = pd.read_csv(metric_file)
                if "pearson_r" in df.columns:
                    best = float(df["pearson_r"].mean())
                    break
            except Exception:
                pass
    if best is not None:
        return best

    # Fallback: estimate from any training summary file present.
    for candidate in candidates:
        try:
            text = candidate.read_text(encoding="utf-8", errors="ignore")
            for pat in ["val_pearson", "pearson_r", "pearson"]:
                idx = text.lower().find(pat.lower())
                if idx >= 0:
                    snippet = text[idx:idx + 300]
                    digits = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", snippet)
                    if digits:
                        return float(digits[-1])
        except Exception:
            pass

    return -1e9


def main():
    parser = argparse.ArgumentParser(description="Run Optuna search over model and feature-group settings.")
    parser.add_argument("--base-config", default="configs/config.yaml", help="Base YAML config to modify.")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna trials to run.")
    parser.add_argument("--study-name", default="radiogenomics_optuna", help="Study name for Optuna.")
    parser.add_argument("--log", action="store_true", help="Write each trial output to a log file next to the generated YAML.")
    parser.add_argument("--detached", action="store_true", help="Start each training run in the background without streaming logs to the terminal.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    base_cfg = load_yaml(repo_root / args.base_config)
    sweep_dir = repo_root / "sweep_configs"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    def objective(trial: optuna.Trial):
        trial_cfg = suggest_trial_config(trial, base_cfg)
        cfg = build_config_from_trial(base_cfg, trial_cfg)

        label = "optuna_" + "_".join(
            f"{k.replace('.', '_')}={v}" for k, v in sorted(trial_cfg.items())
        )
        label = re.sub(r"[^A-Za-z0-9_.=\-]+", "_", label)
        label = label[:180]

        config_path = sweep_dir / f"{label}.yaml"
        dump_yaml(config_path, cfg)

        log_path = sweep_dir / f"{label}.log" if args.log else None
        cmd = ["uv", "run", "train.py", "--config", str(config_path)]

        print(f"\nTrial {trial.number + 1}/{args.n_trials}: {label}")
        print(f"CMD: {' '.join(cmd)}")

        if args.log:
            with open(log_path, "w", encoding="utf-8") as log_file:
                log_file.write(f"Command: {' '.join(cmd)}\n\n")

        if args.detached:
            if args.log:
                with open(log_path, "a", encoding="utf-8") as log_file:
                    log_file.write("\n[started detached]\n")
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(repo_root),
                        stdout=log_file,
                        stderr=log_file,
                        text=True,
                    )
                    print(f"[detached] pid={proc.pid} log={log_path}")
                    # The objective cannot meaningfully return a value for a detached run.
                    # We therefore treat detached mode as a best-effort launch and return a
                    # conservative objective value to let Optuna keep exploring.
                    return -1.0
            else:
                proc = subprocess.Popen(cmd, cwd=str(repo_root), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f"[detached] pid={proc.pid}")
                return -1.0

        if args.log:
            with open(log_path, "a", encoding="utf-8") as log_file:
                proc = subprocess.run(cmd, cwd=str(repo_root), stdout=log_file, stderr=log_file, check=False, text=True)
        else:
            proc = subprocess.run(cmd, cwd=str(repo_root), check=False)

        if proc.returncode != 0:
            print(f"Trial failed: {label} (exit code {proc.returncode})")
            if log_path:
                print(f"See logs: {log_path}")
            return -1e9

        output_dir = repo_root / "outputs"
        metric_value = parse_best_metric_from_output(output_dir)
        print(f"Trial score: {metric_value}")
        if log_path:
            with open(log_path, "a", encoding="utf-8") as log_file:
                log_file.write(f"\nObjective value: {metric_value}\n")
        return metric_value

    study = optuna.create_study(direction="maximize", study_name=args.study_name)
    study.optimize(objective, n_trials=args.n_trials)

    best = study.best_trial
    print("\nBEST TRIAL:")
    print(best.params)
    print(f"BEST VALUE: {best.value}")

    summary_path = sweep_dir / f"{args.study_name}_best.json"
    save_trial_summary(summary_path, {
        "study_name": args.study_name,
        "best_value": best.value,
        "best_params": best.params,
        "n_trials": args.n_trials,
    })
    print(f"Best trial summary saved to {summary_path}")


if __name__ == "__main__":
    try:
        import optuna
    except Exception as exc:  # pragma: no cover
        print("Optuna is not installed. Run: uv add optuna", file=sys.stderr)
        sys.exit(1)
    main()
