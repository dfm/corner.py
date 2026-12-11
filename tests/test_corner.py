# -*- coding: utf-8 -*-

from collections import OrderedDict

import numpy as np
import pytest
from matplotlib import pyplot as pl
from matplotlib.testing.decorators import image_comparison

import corner


def _run_corner(
    pandas=False,
    arviz=False,
    arviz_preview=False,
    N=10000,
    seed=1234,
    ndim=3,
    factor=None,
    exp_data=False,
    **kwargs,
):
    np.random.seed(seed)
    data1 = np.random.randn(ndim * 4 * N // 5).reshape([4 * N // 5, ndim])
    data2 = 5 * np.random.rand(ndim)[None, :] + np.random.randn(
        ndim * N // 5
    ).reshape([N // 5, ndim])
    data = np.vstack([data1, data2])
    if factor is not None:
        data[:, 0] *= factor
        data[:, 1] /= factor
    if exp_data:
        data = 10**data
    if pandas:
        pd = pytest.importorskip("pandas")
        data = pd.DataFrame.from_dict(
            OrderedDict(zip(map("d{0}".format, range(ndim)), data.T))
        )
    elif arviz_preview or arviz:
        if arviz:
            az = pytest.importorskip("arviz")
        elif arviz_preview:
            az = pytest.importorskip("arviz.preview")

        input_dict = {
            "posterior": {"x": data[None]},
            "sample_stats": {"diverging": data[None, :, 0] < 0.0},
        }
        try:
            data = az.from_dict(**input_dict)
        except TypeError:
            data = az.from_dict(input_dict)
        kwargs["truths"] = {"x": np.random.randn(ndim)}

    fig = corner.corner(data, **kwargs)
    return fig


@image_comparison(
    baseline_images=["basic"], remove_text=True, extensions=["png"]
)
def test_basic():
    _run_corner()


def test_axis_index():

    labels = ["a", "b", "c"]
    fig = _run_corner(labels=labels, n=100)

    # This should be x=a vs. y=c plotted in the lower left corner with both labels
    ax = corner.axis_from_param_indices(fig, 0, 2)
    assert ax.get_xlabel() == labels[0]
    assert ax.get_ylabel() == labels[2]

    # This should be x=b vs. y=c, to the right of the previous with no y label
    ax = corner.axis_from_param_indices(fig, 1, 2)
    assert ax.get_xlabel() == labels[1]
    assert ax.get_ylabel() == ""

    # This should be the histogram of c at the lower right
    ax = corner.axis_from_param_indices(fig, 2, 2)

    # Some big number, probably 1584 depending on the seed?
    assert ax.get_ylim()[1] > 100

    # ix > iy is hidden, which have ranges set to (0,1)
    ax = corner.axis_from_param_indices(fig, 2, 1)
    assert np.allclose(ax.get_xlim(), [0, 1])
    assert np.allclose(ax.get_ylim(), [0, 1])

    with pytest.raises(ValueError):
        ax = corner.axis_from_param_indices(fig, 2, 4)

    # Inverse
    for ix in range(len(labels)):
        for iy in range(ix + 1, len(labels)):
            i = corner.axis_from_param_indices(fig, ix, iy, return_axis=False)
            ix_i, iy_i = corner.param_indices_from_axis(fig, i)
            assert np.allclose([ix_i, iy_i], [ix, iy])

    with pytest.raises(ValueError):
        _ = corner.param_indices_from_axis(fig, 100)


@image_comparison(
    baseline_images=["basic_log"], remove_text=True, extensions=["png"]
)
def test_basic_log():
    _run_corner(exp_data=True, axes_scale="log")


@image_comparison(
    baseline_images=["basic_log_x2_only"], remove_text=True, extensions=["png"]
)
def test_basic_log_x2_only():
    _run_corner(exp_data=True, axes_scale=["linear", "log", "linear"])


@image_comparison(baseline_images=["labels"], extensions=["png"])
def test_labels():
    _run_corner(labels=["a", "b", "c"])


@image_comparison(
    baseline_images=["quantiles"], remove_text=True, extensions=["png"]
)
def test_quantiles():
    _run_corner(quantiles=[0.16, 0.5, 0.84])


@image_comparison(
    baseline_images=["quantiles_log"], remove_text=True, extensions=["png"]
)
def test_quantiles_log():
    _run_corner(exp_data=True, axes_scale="log", quantiles=[0.16, 0.5, 0.84])


@image_comparison(
    baseline_images=["title_quantiles"], remove_text=False, extensions=["png"]
)
def test_title_quantiles():
    _run_corner(
        quantiles=[0.16, 0.5, 0.84],
        title_quantiles=[0.05, 0.5, 0.95],
        show_titles=True,
    )


@image_comparison(
    baseline_images=["title_quantiles_default"],
    remove_text=False,
    extensions=["png"],
)
def test_title_quantiles_default():
    _run_corner(quantiles=[0.16, 0.5, 0.84], show_titles=True)


@image_comparison(
    baseline_images=["title_quantiles_raises"],
    remove_text=False,
    extensions=["png"],
)
def test_title_quantiles_raises():
    with pytest.raises(ValueError):
        _run_corner(quantiles=[0.05, 0.16, 0.5, 0.84, 0.95], show_titles=True)

    # This one shouldn't raise since show_titles isn't provided
    _run_corner(quantiles=[0.05, 0.16, 0.5, 0.84, 0.95])


@image_comparison(
    baseline_images=["color"], remove_text=True, extensions=["png"]
)
def test_color():
    _run_corner(color="g")


@image_comparison(
    baseline_images=["color_filled"], remove_text=True, extensions=["png"]
)
def test_color_filled():
    _run_corner(color="g", fill_contours=True)


@image_comparison(
    baseline_images=["overplot"], remove_text=True, extensions=["png"]
)
def test_overplot():
    fig = _run_corner(N=15000, color="g", fill_contours=True)
    _run_corner(
        N=5000, factor=0.5, seed=15, color="b", fig=fig, fill_contours=True
    )


@image_comparison(
    baseline_images=["overplot_1d"], remove_text=True, extensions=["png"]
)
def test_overplot_1d():
    fig = _run_corner(N=15000, ndim=1, color="g", fill_contours=True)
    _run_corner(
        N=5000, ndim=1, seed=15, color="b", fig=fig, fill_contours=True
    )


@image_comparison(
    baseline_images=["overplot_log"], remove_text=True, extensions=["png"]
)
def test_overplot_log():
    fig = _run_corner(
        N=15000,
        exp_data=True,
        axes_scale="log",
        color="g",
        fill_contours=True,
    )
    _run_corner(
        N=5000,
        factor=0.5,
        seed=15,
        exp_data=True,
        axes_scale="log",
        color="b",
        fig=fig,
        fill_contours=True,
    )


@image_comparison(
    baseline_images=["bins"], remove_text=True, extensions=["png"]
)
def test_bins():
    _run_corner(bins=25)


@image_comparison(
    baseline_images=["bins_log"], remove_text=True, extensions=["png"]
)
def test_bins_log():
    _run_corner(exp_data=True, axes_scale="log", bins=25)


@image_comparison(
    baseline_images=["smooth"], remove_text=True, extensions=["png"]
)
def test_smooth():
    pytest.importorskip("scipy")
    _run_corner(bins=50, smooth=1.0)


@image_comparison(
    baseline_images=["smooth_log"], remove_text=True, extensions=["png"]
)
def test_smooth_log():
    pytest.importorskip("scipy")
    _run_corner(exp_data=True, axes_scale="log", bins=50, smooth=1.0)


@image_comparison(
    baseline_images=["smooth1d"], remove_text=True, extensions=["png"]
)
def test_smooth1d():
    pytest.importorskip("scipy")
    _run_corner(bins=50, smooth=1.0, smooth1d=1.0)


@image_comparison(
    baseline_images=["smooth1d_log"], remove_text=True, extensions=["png"]
)
def test_smooth1d_log():
    pytest.importorskip("scipy")
    _run_corner(
        exp_data=True, axes_scale="log", bins=50, smooth=1.0, smooth1d=1.0
    )


@image_comparison(baseline_images=["titles1"], extensions=["png"])
def test_titles1():
    _run_corner(show_titles=True)


@image_comparison(baseline_images=["titles2"], extensions=["png"])
def test_titles2():
    _run_corner(show_titles=True, title_fmt=None, labels=["a", "b", "c"])


@image_comparison(baseline_images=["titles_fmt_single"], extensions=["png"])
def test_titles_fmt_single():
    _run_corner(show_titles=True, title_fmt=".3f")


@image_comparison(baseline_images=["titles_fmt_multi"], extensions=["png"])
def test_titles_fmt_multi():
    _run_corner(show_titles=True, title_fmt=[".2f", ".1f", ".3f"])


@image_comparison(
    baseline_images=["top_ticks"], remove_text=True, extensions=["png"]
)
def test_top_ticks():
    _run_corner(top_ticks=True)


@image_comparison(baseline_images=["pandas"], extensions=["png"], tol=7)
def test_pandas():
    _run_corner(pandas=True)


@image_comparison(
    baseline_images=["truths"], remove_text=True, extensions=["png"]
)
def test_truths():
    _run_corner(truths=[0.0, None, 0.15])


@image_comparison(
    baseline_images=["reverse_truths"], remove_text=True, extensions=["png"]
)
def test_reverse_truths():
    _run_corner(truths=[0.0, None, 0.15], reverse=True)


@image_comparison(
    baseline_images=["no_fill_contours"], remove_text=True, extensions=["png"]
)
def test_no_fill_contours():
    _run_corner(no_fill_contours=True)


@image_comparison(
    baseline_images=["tight"], remove_text=True, extensions=["png"]
)
def test_tight():
    _run_corner(ret=True)
    pl.tight_layout()


@image_comparison(
    baseline_images=["reverse"], remove_text=True, extensions=["png"]
)
def test_reverse():
    _run_corner(ndim=2, range=[(4, -4), (-5, 5)])


@image_comparison(
    baseline_images=["reverse_log"], remove_text=True, extensions=["png"]
)
def test_reverse_log():
    _run_corner(
        ndim=2,
        exp_data=True,
        axes_scale="log",
        range=[(1e4, 1e-4), (1e-5, 1e5)],
    )


@image_comparison(
    baseline_images=["extended_overplotting"],
    remove_text=True,
    extensions=["png"],
)
def test_extended_overplotting():
    # Test overplotting a more complex plot
    labels = [r"$\theta_1$", r"$\theta_2$", r"$\theta_3$", r"$\theta_4$"]

    figure = _run_corner(ndim=4, reverse=False, labels=labels)

    # Set same results:
    ndim, nsamples = 4, 10000
    np.random.seed(1234)

    data1 = np.random.randn(ndim * 4 * nsamples // 5).reshape(
        [4 * nsamples // 5, ndim]
    )
    mean = 4 * np.random.rand(ndim)

    value1 = mean
    # This is the empirical mean of the sample:
    value2 = np.mean(data1, axis=0)

    corner.overplot_lines(figure, value1, color="C1", reverse=False)
    corner.overplot_points(
        figure, value1[None], marker="s", color="C1", reverse=False
    )
    corner.overplot_lines(figure, value2, color="C2", reverse=False)
    corner.overplot_points(
        figure, value2[None], marker="s", color="C2", reverse=False
    )


@image_comparison(
    baseline_images=["reverse_overplotting"],
    remove_text=True,
    extensions=["png"],
)
def test_reverse_overplotting():
    # Test overplotting with a reversed plot
    labels = [r"$\theta_1$", r"$\theta_2$", r"$\theta_3$", r"$\theta_4$"]

    figure = _run_corner(ndim=4, reverse=True, labels=labels)

    # Set same results:
    ndim, nsamples = 4, 10000
    np.random.seed(1234)

    data1 = np.random.randn(ndim * 4 * nsamples // 5).reshape(
        [4 * nsamples // 5, ndim]
    )
    mean = 4 * np.random.rand(ndim)

    value1 = mean
    value2 = np.mean(data1, axis=0)

    corner.overplot_lines(figure, value1, color="C1", reverse=True)
    corner.overplot_points(
        figure, value1[None], marker="s", color="C1", reverse=True
    )
    corner.overplot_lines(figure, value2, color="C2", reverse=True)
    corner.overplot_points(
        figure, value2[None], marker="s", color="C2", reverse=True
    )


@image_comparison(
    baseline_images=["hist_bin_factor"], remove_text=True, extensions=["png"]
)
def test_hist_bin_factor():
    _run_corner(hist_bin_factor=4)


@image_comparison(
    baseline_images=["hist_bin_factor_log"],
    remove_text=True,
    extensions=["png"],
)
def test_hist_bin_factor_log():
    _run_corner(exp_data=True, axes_scale="log", hist_bin_factor=4)


@image_comparison(baseline_images=["arviz"], extensions=["png"])
def test_arviz():
    _run_corner(arviz=True)


@image_comparison(baseline_images=["arviz"], extensions=["png"])
def test_arviz_preview():
    _run_corner(arviz_preview=True)


@image_comparison(
    baseline_images=["range_fig_arg"], remove_text=True, extensions=["png"]
)
def test_range_fig_arg():
    fig = pl.figure()
    ranges = [(-1.1, 1), 0.8, (-1, 1)]
    _run_corner(N=100_000, range=ranges, fig=fig)


@image_comparison(baseline_images=["1d_fig_argument"], extensions=["png"])
def test_1d_fig_argument():
    fig = _run_corner(ndim=1, seed=0)
    _run_corner(ndim=1, seed=1, fig=fig)


def _data_with_outlier():
    rng = np.random.default_rng(0)
    data = rng.normal(0, 1, size=(10000, 2))
    return np.vstack([data, [-10, -10]])


@pytest.mark.parametrize("reverse", [False, True])
def test_range_without_datapoints_uses_central_99_9_percent(reverse):
    # See https://github.com/dfm/corner.py/issues/328
    data = _data_with_outlier()
    bounds = np.quantile(data, [0.0005, 0.9995], axis=0)

    fig = corner.corner(
        data, plot_density=False, plot_datapoints=False, reverse=reverse
    )
    axes = np.asarray(fig.axes).reshape((2, 2))
    if reverse:
        panel_2d, panel_1d = axes[0, 1], axes[1, 1]
    else:
        panel_2d, panel_1d = axes[1, 0], axes[0, 0]

    np.testing.assert_allclose(panel_2d.get_xlim(), bounds[:, 0])
    np.testing.assert_allclose(panel_2d.get_ylim(), bounds[:, 1])
    np.testing.assert_allclose(panel_1d.get_xlim(), bounds[:, 0])


def test_range_with_datapoints_still_spans_outlier():
    data = _data_with_outlier()

    fig = corner.corner(data, plot_density=False)
    panel_2d = np.asarray(fig.axes).reshape((2, 2))[1, 0]

    assert panel_2d.get_xlim()[0] == -10
    assert panel_2d.get_ylim()[0] == -10


def test_explicit_range_wins_without_datapoints():
    data = _data_with_outlier()

    fig = corner.corner(
        data,
        plot_density=False,
        plot_datapoints=False,
        range=[[-5, 5], [-5, 5]],
    )
    panel_2d = np.asarray(fig.axes).reshape((2, 2))[1, 0]

    np.testing.assert_allclose(panel_2d.get_xlim(), [-5, 5])
    np.testing.assert_allclose(panel_2d.get_ylim(), [-5, 5])


def test_no_datapoints_constant_column():
    data = np.column_stack((np.ones(50), np.arange(50.0)))

    with pytest.raises(ValueError, match="no dynamic range"):
        corner.corner(data, plot_datapoints=False)
