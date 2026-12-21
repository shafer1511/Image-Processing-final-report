"""Crash recovery and write-ahead transaction journal tests for SemanticArchive."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from studio.config import ModelMissingError
from studio.image_io import load_rgb_image
from studio.semantic_archive import SemanticArchive


class SimulatedCrash(BaseException):
    """Simulates a hard process termination (e.g. SIGKILL/power loss) bypassing except Exception."""


def _snapshot_disk(archive_dir: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(archive_dir)): p.read_bytes()
        for p in sorted(archive_dir.rglob("*"))
        if p.is_file()
    }


def _find_leftover_temp_dirs(archive_dir: Path) -> list[Path]:
    leftovers: list[Path] = []
    for pattern in (".txn_*", "add_*", "studio_import_*", "transaction_*"):
        leftovers.extend(sorted(archive_dir.glob(pattern)))
    return leftovers


def _rankings(archive: SemanticArchive, queries: list[str]) -> list[list[tuple[str, str, float]]]:
    return [
        [(hit.item.item_id, hit.item.title, hit.cosine_similarity) for hit in archive.search(q)]
        for q in queries
    ]


def _make_image(seed: int, shape: tuple[int, int, int] = (32, 32, 3)) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _make_bundle(
    tmp_path: Path,
    name: str,
    fake_embedder,
    entries: list[tuple[str, str, np.ndarray, np.ndarray, dict]],
) -> Path:
    src_archive = SemanticArchive(tmp_path / f"bundle_src_{name}", embedder=fake_embedder)
    for uid, title, restored, effect, meta in entries:
        src_archive.add_item(
            restored_img=restored,
            depth_effect_img=effect,
            title=title,
            metadata=meta,
            item_id=uid,
        )
    bundle_path = tmp_path / f"{name}.zip"
    return src_archive.export_zip(bundle_path)


def test_crash_after_backup_before_staged_apply_recovers_item_and_rankings(
    tmp_path: Path,
    fake_embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(a) Crash after moving existing item to backup/ but before moving staged item to items/."""
    archive_dir = tmp_path / "archive"
    archive = SemanticArchive(archive_dir, embedder=fake_embedder)

    orig_a_restored = _make_image(101)
    orig_a_effect = _make_image(102)
    orig_b_restored = _make_image(103)
    orig_b_effect = _make_image(104)

    item_a = archive.add_item(
        orig_a_restored,
        orig_a_effect,
        title="Original Item A",
        metadata={"version": 1, "tag": "alpha"},
        item_id="item_a",
    )
    archive.add_item(
        orig_b_restored,
        orig_b_effect,
        title="Original Item B",
        metadata={"version": 1, "tag": "beta"},
        item_id="item_b",
    )

    queries = ["mèo", "an astronaut", "coffee cup"]
    before_snapshot = _snapshot_disk(archive_dir)
    before_rankings = _rankings(archive, queries)

    orig_replace = Path.replace

    def crash_before_staged_move(self_path: Path, target) -> Path:
        target_path = Path(target)
        if self_path.parent.name == "staged" and target_path == archive.items_dir / "item_a":
            raise SimulatedCrash("hard crash after backup before staged apply")
        return orig_replace(self_path, target)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "replace", crash_before_staged_move)
        with pytest.raises(SimulatedCrash):
            archive.add_item(
                _make_image(201),
                _make_image(202),
                title="Overwritten Item A",
                metadata={"version": 2},
                item_id="item_a",
            )

    # Confirm the crash actually happened mid-apply with journal & backup on disk
    assert not (archive.items_dir / "item_a").exists()
    txn_dirs = list(archive_dir.glob(".txn_*"))
    assert len(txn_dirs) == 1
    journal = json.loads((txn_dirs[0] / "journal.json").read_text(encoding="utf-8"))
    assert journal["state"] == "applying"
    assert (txn_dirs[0] / "backup" / "item_a").exists()

    # Restart SemanticArchive -> must recover pixels, metadata, search rankings, and clean .txn_*
    recovered = SemanticArchive(archive_dir, embedder=fake_embedder)
    assert _find_leftover_temp_dirs(archive_dir) == []
    assert recovered.count() == 2
    assert recovered.has_valid_index()
    assert _snapshot_disk(archive_dir) == before_snapshot

    recovered_a = {it.item_id: it for it in recovered.list_items()}["item_a"]
    assert recovered_a.title == "Original Item A"
    assert recovered_a.metadata == {"version": 1, "tag": "alpha"}
    assert recovered_a.created_at == item_a.created_at
    assert np.array_equal(load_rgb_image(archive.items_dir / "item_a" / "restored.png"), orig_a_restored)
    assert np.array_equal(load_rgb_image(archive.items_dir / "item_a" / "depth_effect.png"), orig_a_effect)
    assert _rankings(recovered, queries) == before_rankings


def test_crash_mid_import_two_new_items_removes_partial_item_and_preserves_index(
    tmp_path: Path,
    fake_embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(b) Crash while importing 2 new items: item 1 copied to items/, item 2 not yet copied, index not updated."""
    archive_dir = tmp_path / "archive"
    archive = SemanticArchive(archive_dir, embedder=fake_embedder)
    archive.add_item(_make_image(10), _make_image(11), title="Existing Scene", item_id="orig_1")

    bundle = _make_bundle(
        tmp_path,
        "two_new",
        fake_embedder,
        [
            ("new_1", "New Scene 1", _make_image(20), _make_image(21), {"batch": 1}),
            ("new_2", "New Scene 2", _make_image(22), _make_image(23), {"batch": 1}),
        ],
    )

    queries = ["cat", "rocket", "coffee"]
    before_snapshot = _snapshot_disk(archive_dir)
    before_rankings = _rankings(archive, queries)

    orig_replace = Path.replace

    def crash_on_second_new_item(self_path: Path, target) -> Path:
        target_path = Path(target)
        if self_path.parent.name == "staged" and target_path == archive.items_dir / "new_2":
            raise SimulatedCrash("hard crash after new_1 before new_2")
        return orig_replace(self_path, target)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "replace", crash_on_second_new_item)
        with pytest.raises(SimulatedCrash):
            archive.import_zip(bundle, rebuild=True)

    # Confirm partial state on disk: new_1 present, new_2 absent, .txn_* journal active
    assert (archive.items_dir / "new_1").exists()
    assert not (archive.items_dir / "new_2").exists()
    txn_dirs = list(archive_dir.glob(".txn_*"))
    assert len(txn_dirs) == 1
    assert (txn_dirs[0] / "journal.json").exists()

    recovered = SemanticArchive(archive_dir, embedder=fake_embedder)
    assert _find_leftover_temp_dirs(archive_dir) == []
    assert not (archive.items_dir / "new_1").exists()
    assert not (archive.items_dir / "new_2").exists()
    assert recovered.count() == 1
    assert recovered.has_valid_index()
    assert _snapshot_disk(archive_dir) == before_snapshot
    assert _rankings(recovered, queries) == before_rankings


def test_crash_after_overwrite_and_new_item_before_index_replace_rolls_back_both(
    tmp_path: Path,
    fake_embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(c) Crash after overwriting item 1 and adding item 2, right before replacing index.npz."""
    archive_dir = tmp_path / "archive"
    archive = SemanticArchive(archive_dir, embedder=fake_embedder)

    orig_1_restored = _make_image(30)
    orig_1_effect = _make_image(31)
    archive.add_item(
        orig_1_restored,
        orig_1_effect,
        title="Old Item 1",
        metadata={"rev": "old"},
        item_id="item_1",
    )
    archive.add_item(
        _make_image(32),
        _make_image(33),
        title="Kept Item",
        metadata={"rev": "keep"},
        item_id="item_keep",
    )

    bundle = _make_bundle(
        tmp_path,
        "overwrite_and_add",
        fake_embedder,
        [
            ("item_1", "New Overwritten Item 1", _make_image(40), _make_image(41), {"rev": "new"}),
            ("item_2", "Brand New Item 2", _make_image(42), _make_image(43), {"rev": "new"}),
        ],
    )

    queries = ["astronaut", "cà phê", "mèo cam"]
    before_snapshot = _snapshot_disk(archive_dir)
    before_rankings = _rankings(archive, queries)

    orig_replace = Path.replace

    def crash_before_index_replace(self_path: Path, target) -> Path:
        target_path = Path(target)
        if target_path == archive.index_path:
            raise SimulatedCrash("hard crash right before index.npz replace")
        return orig_replace(self_path, target)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "replace", crash_before_index_replace)
        with pytest.raises(SimulatedCrash):
            archive.import_zip(bundle, rebuild=True)

    # Confirm both disk mutations happened before crash
    overwritten_meta = json.loads((archive.items_dir / "item_1" / "meta.json").read_text(encoding="utf-8"))
    assert overwritten_meta["title"] == "New Overwritten Item 1"
    assert (archive.items_dir / "item_2").exists()
    assert len(list(archive_dir.glob(".txn_*"))) == 1

    recovered = SemanticArchive(archive_dir, embedder=fake_embedder)
    assert _find_leftover_temp_dirs(archive_dir) == []
    assert not (archive.items_dir / "item_2").exists()
    assert recovered.count() == 2
    assert recovered.has_valid_index()
    assert _snapshot_disk(archive_dir) == before_snapshot

    items_map = {it.item_id: it for it in recovered.list_items()}
    assert items_map["item_1"].title == "Old Item 1"
    assert items_map["item_1"].metadata == {"rev": "old"}
    assert np.array_equal(load_rgb_image(archive.items_dir / "item_1" / "restored.png"), orig_1_restored)
    assert np.array_equal(load_rgb_image(archive.items_dir / "item_1" / "depth_effect.png"), orig_1_effect)
    assert _rankings(recovered, queries) == before_rankings


def test_crash_before_journal_and_orphan_temp_dirs_cleaned_safely(
    tmp_path: Path,
    fake_embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(d) Crash before journal.json is written + leftover add_*/studio_import_*/transaction_* dirs."""
    archive_dir = tmp_path / "archive"
    archive = SemanticArchive(archive_dir, embedder=fake_embedder)
    archive.add_item(_make_image(50), _make_image(51), title="Stable Item", item_id="stable_1")

    queries = ["cat", "coffee"]
    before_snapshot = _snapshot_disk(archive_dir)
    before_rankings = _rankings(archive, queries)

    orig_replace = Path.replace

    def crash_before_journal_write(self_path: Path, target) -> Path:
        target_path = Path(target)
        if target_path.name == "journal.json":
            raise SimulatedCrash("hard crash before journal.json committed")
        return orig_replace(self_path, target)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "replace", crash_before_journal_write)
        with pytest.raises(SimulatedCrash):
            archive.add_item(_make_image(52), _make_image(53), title="Uncommitted", item_id="uncommitted_1")

    # Also simulate orphan temp directories left behind by hard crashes
    for dirname in ("add_orphan1234", "studio_import_orphan5678", "transaction_orphan9999"):
        orphan_dir = archive_dir / dirname
        orphan_dir.mkdir(parents=True, exist_ok=True)
        (orphan_dir / "junk.tmp").write_bytes(b"leftover")

    txn_dirs = list(archive_dir.glob(".txn_*"))
    assert len(txn_dirs) == 1
    assert not (txn_dirs[0] / "journal.json").exists()
    assert len(_find_leftover_temp_dirs(archive_dir)) == 4

    recovered = SemanticArchive(archive_dir, embedder=fake_embedder)
    assert _find_leftover_temp_dirs(archive_dir) == []
    assert recovered.count() == 1
    assert recovered.has_valid_index()
    assert _snapshot_disk(archive_dir) == before_snapshot
    assert _rankings(recovered, queries) == before_rankings


def test_runtime_encode_and_savez_failures_preserve_exact_bytes_and_no_txn_leftovers(
    tmp_path: Path,
    fake_embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(e) Runtime encode_image and np.savez failures preserve exact bytes on disk with zero .txn_* leftovers."""
    archive_dir = tmp_path / "archive"
    archive = SemanticArchive(archive_dir, embedder=fake_embedder)
    archive.add_item(_make_image(60), _make_image(61), title="Original Item", item_id="existing_1")

    bundle = _make_bundle(
        tmp_path,
        "runtime_fail",
        fake_embedder,
        [
            ("existing_1", "Replaced Item", _make_image(62), _make_image(63), {"v": 2}),
            ("new_99", "Added Item", _make_image(64), _make_image(65), {"v": 2}),
        ],
    )

    queries = ["mèo", "rocket"]
    before_snapshot = _snapshot_disk(archive_dir)
    before_rankings = _rankings(archive, queries)

    # 1. encode_image fails on new item, overwrite, and import_zip
    def fail_encode(_image: np.ndarray) -> np.ndarray:
        raise ModelMissingError("embedder unavailable", code="siglip_model_missing")

    with monkeypatch.context() as mp:
        mp.setattr(fake_embedder, "encode_image", fail_encode)
        for uid in ("brand_new", "existing_1"):
            with pytest.raises(ModelMissingError):
                archive.add_item(_make_image(70), _make_image(71), title="Broken", item_id=uid)
            assert _snapshot_disk(archive_dir) == before_snapshot
            assert _find_leftover_temp_dirs(archive_dir) == []
            assert archive.count() == 1
            assert archive.list_items()[0].title == "Original Item"

        with pytest.raises(ModelMissingError):
            archive.import_zip(bundle, rebuild=True)
        assert _snapshot_disk(archive_dir) == before_snapshot
        assert _find_leftover_temp_dirs(archive_dir) == []

    assert _rankings(archive, queries) == before_rankings

    # 2. np.savez fails on new item, overwrite, and import_zip
    def fail_savez(*args, **kwargs) -> None:
        raise OSError("simulated disk full during savez")

    with monkeypatch.context() as mp:
        mp.setattr(np, "savez", fail_savez)
        for uid in ("brand_new_2", "existing_1"):
            with pytest.raises(OSError):
                archive.add_item(_make_image(80), _make_image(81), title="Broken Savez", item_id=uid)
            assert _snapshot_disk(archive_dir) == before_snapshot
            assert _find_leftover_temp_dirs(archive_dir) == []
            assert archive.count() == 1
            assert archive.list_items()[0].title == "Original Item"

        with pytest.raises(OSError):
            archive.import_zip(bundle, rebuild=True)
        assert _snapshot_disk(archive_dir) == before_snapshot
        assert _find_leftover_temp_dirs(archive_dir) == []

    assert _rankings(archive, queries) == before_rankings
    reopened = SemanticArchive(archive_dir, embedder=fake_embedder)
    assert _snapshot_disk(archive_dir) == before_snapshot
    assert _rankings(reopened, queries) == before_rankings


def test_crash_recovery_without_prior_index_removes_uncommitted_index_and_items(
    tmp_path: Path,
    fake_embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When archive initially had no index.npz (had_old_index=False), crash recovery removes partial items and index."""
    archive_dir = tmp_path / "empty_archive"
    archive = SemanticArchive(archive_dir, embedder=fake_embedder)
    assert not archive.index_path.exists()

    orig_replace = Path.replace

    def crash_before_index_replace(self_path: Path, target) -> Path:
        target_path = Path(target)
        if target_path == archive.index_path:
            raise SimulatedCrash("crash before first index replace")
        return orig_replace(self_path, target)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "replace", crash_before_index_replace)
        with pytest.raises(SimulatedCrash):
            archive.add_item(_make_image(90), _make_image(91), title="First Item", item_id="first_1")

    assert (archive.items_dir / "first_1").exists()
    # Even if an uncommitted index.npz existed before recovery, had_old_index=False must remove it
    archive.index_path.write_bytes(b"corrupt_uncommitted_index")

    recovered = SemanticArchive(archive_dir, embedder=fake_embedder)
    assert _find_leftover_temp_dirs(archive_dir) == []
    assert recovered.count() == 0
    assert not (archive.items_dir / "first_1").exists()
    assert not archive.index_path.exists()
    assert recovered.has_valid_index()


def test_in_process_exception_mid_apply_rolls_back_disk_and_ram_immediately(
    tmp_path: Path,
    fake_embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-process OSError during apply triggers _rollback_transaction, restores RAM & disk, and cleans .txn_*."""
    archive_dir = tmp_path / "archive"
    archive = SemanticArchive(archive_dir, embedder=fake_embedder)

    orig_img = _make_image(110)
    orig_eff = _make_image(111)
    archive.add_item(orig_img, orig_eff, title="Original Title", metadata={"k": "v1"}, item_id="item_1")

    bundle = _make_bundle(
        tmp_path,
        "mid_apply_oserror",
        fake_embedder,
        [
            ("item_1", "Updated Title", _make_image(112), _make_image(113), {"k": "v2"}),
            ("item_2", "Extra Item", _make_image(114), _make_image(115), {"k": "v2"}),
        ],
    )

    queries = ["cat", "astronaut"]
    before_snapshot = _snapshot_disk(archive_dir)
    before_rankings = _rankings(archive, queries)

    orig_replace = Path.replace

    def fail_on_index_replace(self_path: Path, target) -> Path:
        target_path = Path(target)
        if target_path == archive.index_path:
            raise OSError("simulated rename failure on index.npz")
        return orig_replace(self_path, target)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "replace", fail_on_index_replace)
        with pytest.raises(OSError, match="simulated rename failure"):
            archive.import_zip(bundle, rebuild=True)

    # Immediately rolled back in both RAM and disk, with zero .txn_* leftovers
    assert _find_leftover_temp_dirs(archive_dir) == []
    assert _snapshot_disk(archive_dir) == before_snapshot
    assert archive.count() == 1
    assert archive.list_items()[0].title == "Original Title"
    assert not (archive.items_dir / "item_2").exists()
    assert np.array_equal(load_rgb_image(archive.items_dir / "item_1" / "restored.png"), orig_img)
    assert _rankings(archive, queries) == before_rankings


def test_crash_during_import_without_rebuild_restores_old_index_and_items(
    tmp_path: Path,
    fake_embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crash during import_zip(rebuild=False) after index unlink still restores old_index.npz and original items."""
    archive_dir = tmp_path / "archive"
    archive = SemanticArchive(archive_dir, embedder=fake_embedder)
    archive.add_item(_make_image(120), _make_image(121), title="Base Item", item_id="base_1")

    bundle = _make_bundle(
        tmp_path,
        "no_rebuild_crash",
        fake_embedder,
        [
            ("base_1", "Overwritten Base", _make_image(122), _make_image(123), {}),
            ("added_2", "Added Without Rebuild", _make_image(124), _make_image(125), {}),
        ],
    )

    queries = ["coffee", "mèo"]
    before_snapshot = _snapshot_disk(archive_dir)
    before_rankings = _rankings(archive, queries)

    orig_unlink = Path.unlink

    def crash_on_journal_commit_unlink(self_path: Path, missing_ok: bool = False) -> None:
        if self_path.name == "journal.json":
            raise SimulatedCrash("hard crash after index.npz unlinked before commit point")
        return orig_unlink(self_path, missing_ok=missing_ok)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", crash_on_journal_commit_unlink)
        with pytest.raises(SimulatedCrash):
            archive.import_zip(bundle, rebuild=False)

    # Confirm index.npz was unlinked and items were mutated before crash
    assert not archive.index_path.exists()
    assert (archive.items_dir / "added_2").exists()
    assert len(list(archive_dir.glob(".txn_*"))) == 1

    recovered = SemanticArchive(archive_dir, embedder=fake_embedder)
    assert _find_leftover_temp_dirs(archive_dir) == []
    assert recovered.count() == 1
    assert recovered.has_valid_index()
    assert archive.index_path.exists()
    assert not (archive.items_dir / "added_2").exists()
    assert _snapshot_disk(archive_dir) == before_snapshot
    assert _rankings(recovered, queries) == before_rankings
