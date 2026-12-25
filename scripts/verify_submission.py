"""Extract our submission into a clean directory and run a real CPU smoke test."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from scripts.package_submission import ROOT, verify_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    verify_bundle(args.bundle)
    with tempfile.TemporaryDirectory(prefix="studio_submission_") as temporary:
        work = Path(temporary)
        with zipfile.ZipFile(args.bundle) as zf:
            for name in zf.namelist():
                target = (work / name).resolve()
                target.relative_to(work.resolve())
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(name))
        # Reuse downloaded weights. They are deliberately absent from the bundle.
        (work / "models_cache").mkdir()
        shutil.copy2(ROOT / "models_cache/dncnn_color_blind.pth", work / "models_cache/dncnn_color_blind.pth")
        env = dict(os.environ, STUDIO_RUNTIME_DIR=str(work / "runtime"), HF_HOME=str(ROOT / "models_cache/huggingface"), HF_HUB_OFFLINE="1", PYTHONUTF8="1")
        code = '''
import json
from pathlib import Path
from fastapi.testclient import TestClient
from studio.app import app
from studio.semantic_archive import SemanticArchive
with TestClient(app) as client:
    assert client.get('/api/status').status_code == 200
    sid = client.post('/api/session/start', data={'sample_id':'astronaut_3view'}).json()['session_id']
    assert client.post(f'/api/session/{sid}/restore', json={}).status_code == 200
    assert client.post(f'/api/session/{sid}/depth', json={}).status_code == 200
    added = client.post('/api/archive/add', json={'session_id':sid})
    assert added.status_code == 200, added.text
    own_id = added.json()['item']['item_id']
    hit = client.post('/api/archive/search', json={'query':'an astronaut'}).json()['results'][0]
    assert hit['item']['item_id'] == own_id
    assert client.get(f'/api/session/{sid}/export').status_code == 200
    imported = SemanticArchive(Path('imported'))
    assert imported.import_zip(Path('examples_output/verified/collection.zip')) == 4
    before = [(h.item.item_id,h.cosine_similarity) for h in imported.search('chú mèo lông cam')]
    imported.index_path.unlink()
    cold = SemanticArchive(Path('imported'))
    assert cold.rebuild_index() == 4
    assert before == [(h.item.item_id,h.cosine_similarity) for h in cold.search('chú mèo lông cam')]
    real = Path("examples_output/real_photos")
    manifest = json.loads(Path("data/real_photos/manifest.json").read_text(encoding="utf-8"))
    report = json.loads((real / "evaluation_summary.json").read_text(encoding="utf-8"))
    scenes = manifest["scenes"]
    queries = report["step4_archive"]["queries"]
    assert len(scenes) == 5 and sum(len(s["views"]) for s in scenes) == 7
    from studio.image_io import decode_image_bytes, load_rgb_image
    import numpy as np
    desk = next(s for s in scenes if s["id"] == "desk_3view")
    inputs = [Path("data/real_photos") / view for view in desk["views"]]
    upload = [("files", (p.name, p.read_bytes(), "image/png")) for p in inputs]
    result = client.post("/api/session/start", files=upload).json()
    assert result["status"] == "accepted" and result["stats"]["projection"] == "translation_seam"
    actual = decode_image_bytes(client.get(result["merged_image_url"]).content, max_dim=4096)
    assert np.array_equal(actual, load_rgb_image(real / "desk_3view/step1_merged.png"))
    assert all((Path("data/real_photos") / view).is_file() for s in scenes for view in s["views"])
    assert [(s["id"], q) for s in scenes for q in s["suggested_queries"]] == [
        (q["expected_scene_id"], q["query"]) for q in queries]
    real_archive = SemanticArchive(Path("real_imported"))
    assert real_archive.import_zip(real / "collection.zip") == len(scenes)
    for q in queries:
        actual = real_archive.search(q["query"], top_k=len(scenes))
        assert [h.item.item_id for h in actual] == [h["item_id"] for h in q["hits"]]
    print(f"Submission smoke passed: four steps, export, import, cold rebuild and {len(queries)} real-photo rankings")
'''
        subprocess.run([sys.executable, "-c", code], cwd=work, env=env, check=True)
    result = {"bundle": args.bundle.name, "sha256": hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
              "passed": True, "checks": ["four_steps", "session_export", "collection_import", "cold_rebuild", "rankings", "real_photo_manifest", "desk_panorama_pixels", "real_photo_import", "real_photo_rankings"],
              "weights": "reused_downloaded_weights", "device": "CPU"}
    args.bundle.with_suffix(".check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
