"""Run the missing five-seed configurations without overwriting saved runs."""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.envs import GAMES

BUDGET = 5_000_000
ABLATIONS = {
    "traces": ("--traces",),
    "obgd": ("--obgd",),
    "norm": ("--normalize",),
    "watkins": ("--returns", "watkins"),
    "sparse": ("--sparse-init",),
}


def configurations(games, suites):
    if "streamq" in suites:
        for game in games:
            yield "streamq", game, "default", ()
    if "ablation" in suites:
        for arm, flags in ABLATIONS.items():
            for game in games:
                for n in (1, 2):
                    yield "pqn", game, f"N{n}_controlled_{arm}", ("--num-envs", str(n), *flags)
    if "baselines" in suites:
        for game in games:
            for agent in ("dqn", "random"):
                yield agent, game, "default", ()
        for n in (1, 2, 8, 32, 128):
            for game in games:
                for batching in ("native", "controlled"):
                    yield "pqn", game, f"N{n}_{batching}", ("--num-envs", str(n), "--batching", batching)


def completed(path: Path, agent: str) -> bool:
    try:
        if json.loads((path / "config.json").read_text())["total_transitions"] != BUDGET:
            return False
        train = path / "train.csv"
        if agent == "random":
            with train.open() as file:
                rows = list(csv.DictReader(file))
            return int(rows[-1]["transitions"]) >= BUDGET
        summary = json.loads((path / "summary.json").read_text())
        return train.stat().st_size > 0 and (summary["transitions"] >= BUDGET or summary["diverged"])
    except (FileNotFoundError, IndexError, KeyError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", nargs="+", choices=GAMES, default=["breakout", "asterix"])
    parser.add_argument("--suite", choices=("streamq", "ablation", "baselines", "all"), default="all")
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-incomplete", action="store_true",
                        help="archive interrupted runs and restart those seeds")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    suites = ("streamq", "ablation", "baselines") if args.suite == "all" else (args.suite,)
    pending, blocked, retries, existing = [], [], [], 0
    for agent, game, tag, flags in configurations(dict.fromkeys(args.games), suites):
        for seed in range(5):
            label = f"{agent}/{game}/{tag}/seed{seed}"
            path = Path("results") / label
            if path.exists():
                if completed(path, agent):
                    existing += 1
                    continue
                if not args.retry_incomplete:
                    blocked.append(path)
                    continue
                retries.append(path)
            command = [sys.executable, "-m", "src.train", "--agent", agent, "--game", game,
                       "--tag", tag, "--seed", str(seed), "--total-transitions", str(BUDGET), *flags]
            pending.append((label, command))

    print(f"{len(pending)} pending, {existing} recorded, {len(blocked)} incomplete", flush=True)
    if retries:
        print(f"{len(retries)} incomplete runs included for retry", flush=True)
    for path in blocked:
        print(f"Incomplete run preserved at {path}. Move it out of results before retrying that seed.", flush=True)
    if args.dry_run:
        for _, command in pending:
            print(shlex.join(command))
        return

    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    if retries:
        archive_dir = Path(tempfile.mkdtemp(prefix="interrupted-", dir=log_dir))
        for path in retries:
            archive = archive_dir / path.relative_to("results")
            archive.parent.mkdir(parents=True, exist_ok=True)
            path.rename(archive)
        print(f"Archived incomplete runs in {archive_dir}", flush=True)

    def run(item):
        label, command = item
        print(f"starting {label}", flush=True)
        log_path = log_dir / (label.replace("/", "_") + ".log")
        with log_path.open("a") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        print(f"{'done' if result.returncode == 0 else 'failed'} {label} ({log_path})", flush=True)
        return result.returncode == 0

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        ok = all(list(pool.map(run, pending)))
    if blocked or not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
