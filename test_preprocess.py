from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from preprocess import prepare


def test_example_data():
    table = pd.read_csv(Path(__file__).with_name("penguins.csv"))
    X_train, X_test, y_train, y_test = prepare(table, "species")
    assert len(X_train) + len(X_test) == len(table)
    assert not X_train.isna().any().any() and not X_test.isna().any().any()
    assert np.allclose(X_train["body_mass_g"].mean(), 0) and np.allclose(X_train["body_mass_g"].std(ddof=0), 1)
    assert set(X_train.filter(like="island").to_numpy().ravel()) == {0.0, 1.0}
    share = [y.value_counts(normalize=True)["Gentoo"] for y in (y_train, y_test)]
    assert share[0] == pytest.approx(share[1], abs=0.02)


def test_test_rows_do_not_influence_the_scaling():
    table = pd.DataFrame({"x": np.arange(100.0), "y": np.arange(100.0) * 1.5})
    first, test, *_ = prepare(table, "y")
    table.loc[test.index, "x"] = 1e6
    assert first.equals(prepare(table, "y")[0])


def test_new_category_and_wrong_target():
    table = pd.DataFrame({"c": ["a"] * 30 + [f"rare{i}" for i in range(10)], "n": range(40), "y": np.arange(40) * 0.1})
    _, X_test, *_ = prepare(table, "y")
    assert not X_test.isna().any().any()
    with pytest.raises(ValueError, match="No column"):
        prepare(table, "price")
