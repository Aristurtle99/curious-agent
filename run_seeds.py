# ============================================================================
# run_seeds.py — REPEAT THE FOUR MAIN SETUPS WITH TWO NEW SEEDS
# Runs ppo_curious.py 8 times, one after another, and keeps one result line
# per run in logs/seed_results.txt. Stop it with Ctrl+C whenever you like:
# when you start it again, the finished runs are skipped.
# ============================================================================
import subprocess
import sys
from pathlib import Path

# Far apart on purpose. The 16 mazes are seeded with seed, seed + 1, ...
# so seeds 1, 2 and 3 would mostly train on the same mazes.
seeds = [100, 200]

# name, JEPA pay, TV
setups = [
    ("memory only,   TV off", "off", "off"),
    ("memory only,   TV on ", "off", "on"),
    ("JEPA + memory, TV off", "on", "off"),
    ("JEPA + memory, TV on ", "on", "on"),
]

results_file = Path("logs/seed_results.txt")


def read_value(output, label):
    """Find the last printed line with this label, return the value right after it."""
    for line in reversed(output):
        if label in line:
            return line.split(label)[1].split()[0]
    return "?"


if __name__ == "__main__":
    results_file.parent.mkdir(exist_ok=True)
    results_file.touch()

    for seed in seeds:
        for setup, jepa, tv in setups:
            name = f"{setup} | seed {seed}"
            if name in results_file.read_text():
                print(f"{name} | already done")
                continue

            # Start ppo_curious.py as its own program and read what it prints.
            # "-u" makes it hand over every line straight away.
            command = [sys.executable, "-u", "ppo_curious.py",
                       "--seed", str(seed), "--jepa", jepa, "--tv", tv]
            run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

            output = []
            for line in run.stdout:
                output.append(line)
                if line.startswith("iter"):
                    progress = line.split("|")[0].strip()
                    success = read_value([line], "success(last 100)")
                    # "\r" goes back to the start of the line, so progress updates in place.
                    print(f"\r{name} | {progress} | success {success}", end="", flush=True)
            run.wait()
            print()

            if run.returncode != 0:
                print("This run crashed. The last lines it printed:")
                print("".join(output[-20:]))
                continue

            success = read_value(output, "success(last 100)")
            turns = read_value(output, "turns:")
            tv_in_view = read_value(output, "TV in view:")
            with open(results_file, "a") as file:
                file.write(f"{name} | success {success} | turns {turns} | TV in view {tv_in_view}\n")

    print("\nAll results so far:")
    print(results_file.read_text())
