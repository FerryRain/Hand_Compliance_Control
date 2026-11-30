"""Verify, reproduce or replay the paired Stanford Bunny experiment."""
import argparse
import os
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from PARK.identity import digest, read, verify_files
from PARK.prepare import restore


HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
RECOVERY = Path("ear-recovery") / "measured-wrist"
DATASET = "https://huggingface.co/datasets/FerryZh/full-hand-active"


def prepare(local):
    manifest = read(HERE / "manifest.json")
    with TemporaryDirectory() as scratch:
        folder = local if local is not None else Path(scratch)
        for item in manifest["archives"]:
            archive = folder / item["file"]
            if local is None:
                url = f"{DATASET}/resolve/{manifest['dataset_revision']}/park/supplemental/stanford-bunny/{archive.name}"
                with urlopen(url, timeout=120) as response, archive.open("wb") as dst:
                    copyfileobj(response, dst, 1024 * 1024)
            if archive.stat().st_size != item["bytes"] or digest(archive) != item["sha256"]:
                raise ValueError(f"Bunny archive checksum mismatch at {archive}")
        for item in manifest["archives"]:
            with ZipFile(folder / item["file"]) as bundle:
                if len(bundle.infolist()) != item["members"]:
                    raise ValueError(f"Unexpected member count in {item['file']}")
                restore(bundle, HERE)
    verify_files(HERE, manifest["sha256"])
    print("Restored and verified both bunny recordings and the frozen fixture.")


def main():
    parser = argparse.ArgumentParser(prog="python -m PARK.bunny", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("prepare", help="Download and verify the three bunny archives from Hugging Face.")
    setup.add_argument("--data", type=Path, help="Read the three ZIPs from this directory if already downloaded.")
    actions.add_parser("verify", help="Check the published fixture, source, recordings, scores and replay.")
    scripts = {
        "run": ("run.py", "Acquire and score the original and measured-wrist PARK runs."),
        "report": ("ear-recovery/compare_recovery.py", "Score ear contact and compare both reconstructed meshes."),
        "replay": ("ear-recovery/replay_recovery.py", "Render the synchronized replay of both recorded hands."),
    }
    for name, (_, description) in scripts.items():
        cmd = actions.add_parser(name, help=description)
        cmd.add_argument("--out", type=Path, required=True, help="Directory for the paired recordings and outputs.")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data)
        return
    if args.action == "verify":
        files = read(HERE / "manifest.json")["sha256"]
        verify_files(HERE, files)
        print(f"Verified {len(files)} files, including both 600 s bunny runs at seed 20261127.")
        return

    out = args.out.resolve()
    environment = os.environ.copy()
    search = [str(REPOSITORY), str(HERE)]
    if environment.get("PYTHONPATH"):
        search.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(search)
    environment["PARK_BUNNY_OUT"] = str(out)
    environment["PYTHONUTF8"] = "1"
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[key] = "1"
    script, _ = scripts[args.action]
    command = [sys.executable, "-B", "-u", str(HERE / script)]
    if args.action != "run":
        command.append(str(out / RECOVERY))
    subprocess.run(command, cwd=REPOSITORY, env=environment, check=True)
    print(f"Bunny {args.action} complete in {out}")


if __name__ == "__main__":
    main()
