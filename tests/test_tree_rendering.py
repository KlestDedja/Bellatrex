import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from bellatrex._nicegui.rendering import _tree_figsize, render_tree_image
from PIL import Image
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

pytestmark = pytest.mark.gui


def test_survival_tree_png_does_not_scale_with_time_points(monkeypatch):
    X = pd.DataFrame({"age": np.arange(300)})
    y = Surv.from_arrays(np.ones(len(X), dtype=bool), np.arange(1, len(X) + 1))
    clf = RandomSurvivalForest(n_estimators=1, max_depth=2, random_state=0).fit(X, y)
    assert clf.n_outputs_ == 300

    # Fail before allocating a large buffer if time-based scaling returns.
    from matplotlib.backends.backend_agg import RendererAgg

    init = RendererAgg.__init__

    def checked_init(self, width, height, *args, **kwargs):
        assert width <= 900 and height <= 405
        init(self, width, height, *args, **kwargs)

    monkeypatch.setattr(RendererAgg, "__init__", checked_init)
    png, _ = render_tree_image(0, {"clf": clf, "sample": X.iloc[[0]], "max_depth": 100})
    with Image.open(io.BytesIO(png)) as image:
        assert image.size == (900, 405)
        image.verify()


def test_tree_size_limits_and_multi_output_scaling():
    tree = SimpleNamespace(n_leaves=2000, max_depth=100)
    assert _tree_figsize(tree, 100, 1000) == (80, 32)
    assert _tree_figsize(tree, 2, 1) == (10, 4.5)
    assert _tree_figsize(tree, 2, 8)[1] > _tree_figsize(tree, 2, 1)[1]
