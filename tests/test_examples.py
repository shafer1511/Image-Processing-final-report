from pathlib import Path

import pytest

from scripts.capture_examples import verify_examples


def test_incomplete_evidence_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Missing evidence"):
        verify_examples(tmp_path)
