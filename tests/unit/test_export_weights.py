import importlib.util

from cardvision.utils.experiment import REPO_ROOT


def test_relative_paths():
    spec = importlib.util.spec_from_file_location(
        "export_weights", REPO_ROOT / "scripts" / "export_weights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = "C:\\dom\\projekt"
    data = {"data": root + "\\experiments\\a.yaml", "epochs": 3, "lista": [root, ("x", root + "/m.pt")]}
    assert module.relative_paths(data, root) == {
        "data": "experiments/a.yaml", "epochs": 3, "lista": ["", ("x", "m.pt")]}
