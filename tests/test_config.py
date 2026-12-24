"""Settings files must load correctly, and mistakes in them must be reported clearly."""

import pytest

from src.config import load_config

VALID_SETTINGS = {
    "seeds": "[0, 1]",
    "threads": "2",
    "validation_size": "0.2",
    "test_size": "0.2",
    "scaling": '"standardize"',
    "hidden_layers": "[16]",
    "epochs": "10",
    "batch_size": "8",
    "learning_rate": "0.1",
}


def write_config(directory, **changes):
    """Write sample.toml from the valid settings; a change to None removes the line."""
    settings = {**VALID_SETTINGS, **changes}
    lines = [f"{name} = {value}" for name, value in settings.items() if value is not None]
    (directory / "sample.toml").write_text("\n".join(lines), encoding="utf-8")


@pytest.mark.parametrize(
    ("dataset", "hidden_layers", "seed_count", "validation_size", "test_size", "scaling"),
    [
        ("iris", (16,), 5, 0.2, 0.2, "standardize"),
        ("breast_cancer", (16,), 5, 0.2, 0.2, "standardize"),
        ("mnist", (128, 64), 3, 10_000, None, "divide_by_255"),
    ],
)
def test_project_settings_match_the_approved_design(
    dataset, hidden_layers, seed_count, validation_size, test_size, scaling
):
    config = load_config(dataset)

    assert config.dataset == dataset
    assert config.hidden_layers == hidden_layers
    assert len(config.seeds) == seed_count
    assert config.validation_size == validation_size
    assert config.test_size == test_size
    assert config.scaling == scaling


def test_all_datasets_use_the_same_thread_count():
    threads = {load_config(name).threads for name in ("iris", "breast_cancer", "mnist")}

    assert len(threads) == 1


def test_unknown_dataset_names_the_available_ones(tmp_path):
    write_config(tmp_path)

    with pytest.raises(ValueError, match=r"'irsi'.*sample"):
        load_config("irsi", tmp_path)


def test_misspelled_setting_is_named(tmp_path):
    write_config(tmp_path, learning_rte="0.1")

    with pytest.raises(ValueError, match=r"sample\.toml.*learning_rte"):
        load_config("sample", tmp_path)


def test_missing_setting_is_named(tmp_path):
    write_config(tmp_path, epochs=None)

    with pytest.raises(ValueError, match=r"sample\.toml.*epochs"):
        load_config("sample", tmp_path)


def test_invalid_toml_names_the_file(tmp_path):
    write_config(tmp_path, epochs="ten")

    with pytest.raises(ValueError, match=r"sample\.toml"):
        load_config("sample", tmp_path)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("seeds", "[]"),
        ("seeds", "[1, 1]"),
        ("seeds", "[-1]"),
        ("seeds", "3"),
        ("threads", "0"),
        ("threads", "true"),
        ("hidden_layers", "[]"),
        ("hidden_layers", "[16, 0]"),
        ("epochs", "0"),
        ("batch_size", "8.5"),
        ("learning_rate", "0.0"),
        ("learning_rate", "nan"),
        ("learning_rate", "inf"),
        ("learning_rate", '"0.1"'),
        ("validation_size", "0"),
        ("validation_size", "1.0"),
        ("test_size", "-0.2"),
        ("scaling", '"minmax"'),
        ("scaling", "[1]"),
    ],
)
def test_invalid_value_is_named(tmp_path, setting, value):
    write_config(tmp_path, **{setting: value})

    with pytest.raises(ValueError, match=rf"sample\.toml.*{setting}"):
        load_config("sample", tmp_path)


def test_split_must_leave_training_data(tmp_path):
    write_config(tmp_path, validation_size="0.5", test_size="0.5")

    with pytest.raises(ValueError, match="no training data"):
        load_config("sample", tmp_path)
