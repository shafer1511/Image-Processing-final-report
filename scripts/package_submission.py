"""Build the group's local submission from an explicit list of deliverables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_EXACT = {
    "final-project (2).pdf",
    "CODEX_PLAN.md",
    "examples_output/verified/browser_collection.zip",
    "examples_output/verified/astronaut_3view/session.zip",
}

FORBIDDEN_PREFIXES = (
    "data/archive/",
    "examples_output/real_photos/archive/",
    "data/sessions/",
    "models_cache/",
    ".venv/",
    ".venv-clean/",
    ".demo_runtime/",
)

# Only the seven metadata-free working images are part of the submission.
# The original camera roll, backup ZIP and other scenes must stay local.
REAL_INPUTS = {
    "data/real_photos/README.md",
    "data/real_photos/manifest.template.json",
    "data/real_photos/manifest.json",
    *(f"data/real_photos/desk_3view/bottle_laptop0{i}.png" for i in (1, 2, 3)),
    "data/real_photos/subject_depth_1view/meeting_room.png",
    "data/real_photos/window_1view/sunset_window.png",
    "data/real_photos/outdoor_1view/bridge_reflection.png",
    "data/real_photos/lowlight_1view/red_light_wet_road.png",
}

REAL_EVIDENCE = {
    f"examples_output/real_photos/{name}"
    for name in (
        "evaluation_summary.json", "summary.md", "collection.zip", "desk_manual.png",
        "desk_3view/step1_merged.png", "desk_3view/step1_valid_mask.png",
        "desk_3view/step1_inliers.png", "desk_3view/step1_warp_overlay.png",
        *(f"{scene}/step2_{method}_crop.png"
          for scene in ("desk_3view", "subject_depth_1view", "window_1view", "outdoor_1view", "lowlight_1view")
          for method in ("degraded", "bilateral", "nlm", "deep")),
        *(f"{scene}/step3_{name}.png"
          for scene in ("subject_depth_1view", "outdoor_1view")
          for name in ("depth_vis", "soft_mask", "boundary", "depth_effect")),
    )
}

REQUIRED_BUNDLE_FILES = {
    "README.md",
    "requirements.txt",
    "requirements-dev.txt",
    "Dockerfile",
    "docs/SPEC.md",
    "docs/group.json",
    "docs/verification.json",
    "docs/report.pdf",
    "docs/slides.pdf",
    "docs/demo.mp4",
    "studio/app.py",
    "studio/alignment.py",
    "studio/panorama.py",
    "static/index.html",
    "data/samples/manifest.json",
    *REAL_INPUTS,
    *REAL_EVIDENCE,
    "examples_output/verified/collection.zip",
    "examples_output/verified/experiments_summary.json",
    "examples_output/verified/semantic_eval.json",
}


def verify_bundle(path: Path) -> int:
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        extra_photos = {n for n in names if n.startswith(("data/real_photos/", "examples_output/real_photos/"))}
        extra_photos -= REAL_INPUTS | REAL_EVIDENCE
        if extra_photos:
            raise ValueError(f"Unlisted photos or runtime files: {sorted(extra_photos)}")
        missing = REQUIRED_BUNDLE_FILES - names
        if missing:
            raise ValueError(f"Submission missing files: {sorted(missing)}")
        if zf.testzip():
            raise ValueError("ZIP integrity check failed")
        forbidden_exact_found = sorted(EXCLUDED_EXACT & names)
        if forbidden_exact_found:
            raise ValueError(f"Submission contains excluded files: {forbidden_exact_found}")
        xml_found = sorted(n for n in names if n.lower().endswith(".xml"))
        if xml_found:
            raise ValueError(f"Submission contains excluded XML files: {xml_found}")
        prefix_found = sorted(n for n in names if n.startswith(FORBIDDEN_PREFIXES))
        if prefix_found:
            raise ValueError(f"Submission contains forbidden runtime/cache files: {prefix_found}")
        if not all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names):
            raise ValueError("Submission contains unsafe archive paths")
    return len(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.group_id):
        parser.error("Invalid group ID")
    if json.loads((ROOT / "docs/group.json").read_text(encoding="utf-8"))["group_id"] != args.group_id:
        parser.error("Group ID does not match docs/group.json")

    files: list[Path] = [
        ROOT / n
        for n in (
            "README.md",
            "requirements.txt",
            "requirements-dev.txt",
            "Dockerfile",
            "examples_output/README.md",
            *REAL_INPUTS,
            *REAL_EVIDENCE,
        )
    ]

    for directory in ("studio", "static", "scripts", "tests", "data/samples", "examples_output/verified"):
        for p in (ROOT / directory).rglob("*"):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix in (".pyc", ".tmp"):
                continue
            rel = p.relative_to(ROOT).as_posix()
            if rel in EXCLUDED_EXACT:
                continue
            files.append(p)

    files += [
        p
        for p in (ROOT / "docs").iterdir()
        if p.is_file() and p.suffix in (".md", ".pdf", ".json", ".mp4")
    ]

    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise ValueError(f"Missing files: {missing}")

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    target = dist / f"final_group_{args.group_id}.zip"
    temp = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(set(files)):
            zf.write(file, file.relative_to(ROOT).as_posix())

    count = verify_bundle(temp)
    temp.replace(target)
    print(f"Created {target} with {count} files")


if __name__ == "__main__":
    main()
