import argparse
import subprocess
import sys

import yaml

from src.config import CONFIGS_DIR, OUTPUTS_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=str, required=True)
    args = parser.parse_args()

    for cfg_path in sorted(CONFIGS_DIR.glob("*.yaml")):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if cfg.get("group") != args.group:
            continue
        summary_path = OUTPUTS_DIR / "runs" / cfg["name"] / "summary.json"
        if summary_path.exists():
            print(f"SKIP {cfg['name']} (already done)")
            continue
        subprocess.run(
            [sys.executable, "-u", "-m", "src.train", "--config", str(cfg_path)],
            check=True,
        )


if __name__ == "__main__":
    main()
