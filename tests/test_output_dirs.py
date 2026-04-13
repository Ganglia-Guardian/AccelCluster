import importlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

main = importlib.import_module("main")


def test_create_experiment_dir_starts_at_001(tmp_path) -> None:
    experiment_dir = main._create_experiment_dir(tmp_path)

    assert experiment_dir == tmp_path / "experiment_001"
    assert experiment_dir.is_dir()


def test_create_experiment_dir_increments_existing_folders(tmp_path) -> None:
    (tmp_path / "experiment_001").mkdir()
    (tmp_path / "experiment_002").mkdir()
    (tmp_path / "notes").mkdir()
    (tmp_path / "experiment_bad").mkdir()
    (tmp_path / "experiment_010").mkdir()

    experiment_dir = main._create_experiment_dir(tmp_path)

    assert experiment_dir == tmp_path / "experiment_011"
    assert experiment_dir.is_dir()
