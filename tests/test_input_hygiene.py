"""Input-pipeline invariants, checked on synthetic books (no market data).

Run from the repo root:  python -m pytest tests -q
"""
import argparse

import numpy as np
import pytest
import torch

import synth
import train_cnn_lstm as T

LEVELS = 5
NAMES = synth.channel_names()


def _pair(tmp_path, center, tick, seed=5):
    """A recording and its mirror image about `center`."""
    book = synth.make_book(center=center, tick=tick, seed=seed)
    trades = synth.make_trades(book)
    a = synth.write_recording(tmp_path / "a", book, trades)
    b = synth.write_recording(
        tmp_path / "b", synth.mirror_book(book, LEVELS, center),
        synth.mirror_trades(trades, center),
    )
    return a, b


def _flip_errors(feats_a, feats_b, flip_spec):
    """Per channel: worst |flip(a) - b| as a fraction of the channel's largest value."""
    x = torch.from_numpy(feats_a)[None]
    y = torch.zeros(1, dtype=torch.long)
    mask = torch.ones(1, dtype=torch.bool)
    flipped, _ = T.apply_flip(x, y, mask, *T.build_flip_spec(synth.ALL_FEATURES, flip_spec))
    flipped = flipped[0].numpy()
    out = {}
    for i, name in enumerate(NAMES):
        scale = np.max(np.abs(feats_b[:, i, :])) + 1e-30
        out[name] = float(np.max(np.abs(flipped[:, i, :] - feats_b[:, i, :])) / scale)
    return out


# ── flip augmentation ───────────────────────────────────────────────────────

# The mirror is exact up to the change of denominator (mid -> 2c - mid), which is
# about the size of the price drift over the file: well under 2% here.
FLIP_TOL = 0.02


@pytest.mark.parametrize("center,tick,scale", [
    (100.0, 0.01, "raw"), (100.0, 0.01, "bp"), (100000.0, 0.1, "bp"),
])
def test_fixed_flip_equals_features_of_the_mirrored_book(tmp_path, center, tick, scale):
    a, b = _pair(tmp_path, center, tick)
    fa, _ = synth.load(T, a, LEVELS, feature_scale=scale)
    fb, _ = synth.load(T, b, LEVELS, feature_scale=scale)
    errs = _flip_errors(fa, fb, "fixed")
    assert {k: v for k, v in errs.items() if v > FLIP_TOL} == {}


def test_legacy_flip_leaves_exactly_microprice_ema_and_rsi_unmirrored(tmp_path):
    a, b = _pair(tmp_path, 100.0, 0.01)
    fa, _ = synth.load(T, a, LEVELS)
    fb, _ = synth.load(T, b, LEVELS)
    errs = _flip_errors(fa, fb, "legacy")
    assert {k for k, v in errs.items() if v > FLIP_TOL} == {"microprice", "ema", "rsi"}


def test_labels_of_the_mirrored_book_are_the_flipped_labels(tmp_path):
    a, b = _pair(tmp_path, 100.0, 0.01)
    fa, ma = synth.load(T, a, LEVELS)
    fb, mb = synth.load(T, b, LEVELS)
    deadband = 1.25  # bp; mid moves in half-ticks of 0.5 bp, so no label sits on the edge
    da = T.LOBDataset(fa, ma, 10, 20, deadband)
    db = T.LOBDataset(fb, mb, 10, 20, deadband)
    ya = np.array([int(da[i][1]) for i in range(len(da))])
    yb = np.array([int(db[i][1]) for i in range(len(db))])
    assert len(set(ya.tolist())) == 3, "the synthetic book should produce all three classes"
    assert np.array_equal(yb, 2 - ya)


def test_flip_spec_indexes_follow_the_feature_order():
    swap, swap_neg, negate, complement = T.build_flip_spec(["trade_imb", "rsi", "spread"])
    # channels: 0-3 book, 4 spread, 5 rsi, 6 trade_imb
    assert (swap, swap_neg, negate, complement) == ([(1, 3)], [(0, 2)], [6], [5])
    assert T.build_flip_spec(["trade_imb", "rsi", "spread"], "legacy")[2:] == ([6], [])
    with pytest.raises(ValueError):
        T.build_flip_spec(["spread"], "nope")


def test_random_flip_is_apply_flip_under_a_half_mask():
    spec = T.build_flip_spec(synth.ALL_FEATURES)
    x = torch.randn(64, 4, len(NAMES), LEVELS)
    y = torch.randint(0, 3, (64,))
    torch.manual_seed(7)
    xr, yr = T.bid_ask_flip_batch(x, y, *spec)
    torch.manual_seed(7)
    mask = torch.rand(64) < 0.5
    xe, ye = T.apply_flip(x, y, mask, *spec)
    assert torch.equal(xr, xe) and torch.equal(yr, ye)
    twice, y2 = T.apply_flip(xe, ye, mask, *spec)
    assert torch.allclose(twice, x, atol=1e-6) and torch.equal(y2, y)


# ── feature scale ───────────────────────────────────────────────────────────

def test_bp_scale_matches_a_float64_reference_at_a_high_price(tmp_path):
    book = synth.make_book(center=100000.0, tick=0.1, seed=3)
    path = synth.write_recording(tmp_path, book, synth.make_trades(book))
    feats, _ = synth.load(T, path, LEVELS, feature_scale="bp")
    d = book.iloc[len(book) - feats.shape[0]:].reset_index(drop=True)
    mid = d["mid"].to_numpy()
    micro = ((d["ask_px_1"] * d["bid_sz_1"] + d["bid_px_1"] * d["ask_sz_1"])
             / (d["bid_sz_1"] + d["ask_sz_1"])).to_numpy()
    ref = {
        ("bid_px", 0): (d["bid_px_1"].to_numpy() - mid) / mid * 1e4,
        ("ask_px", LEVELS - 1): (d[f"ask_px_{LEVELS}"].to_numpy() - mid) / mid * 1e4,
        ("spread", 0): (d["ask_px_1"] - d["bid_px_1"]).to_numpy() / mid * 1e4,
        ("microprice", 0): (micro - mid) / mid * 1e4,
    }
    for (name, level), want in ref.items():
        got = feats[:, NAMES.index(name), level]
        assert np.allclose(got, want, rtol=1e-4, atol=1e-7), name


def test_raw_scale_quantises_microprice_at_a_high_price(tmp_path):
    """Why bp mode computes in float64: at a price of 1e5 a float32 holds a price
    to about 0.004, a sizeable part of a one-tick half-spread of 0.05."""
    book = synth.make_book(center=100000.0, tick=0.1, seed=3)
    path = synth.write_recording(tmp_path, book, synth.make_trades(book))
    raw, _ = synth.load(T, path, LEVELS)
    bp, _ = synth.load(T, path, LEVELS, feature_scale="bp")
    d = book.iloc[len(book) - raw.shape[0]:].reset_index(drop=True)
    mid = d["mid"].to_numpy()
    micro = ((d["ask_px_1"] * d["bid_sz_1"] + d["bid_px_1"] * d["ask_sz_1"])
             / (d["bid_sz_1"] + d["ask_sz_1"])).to_numpy()
    want = (micro - mid) / mid * 1e4
    typical = np.median(np.abs(want[want != 0]))
    c = NAMES.index("microprice")
    raw_err = np.median(np.abs(raw[:, c, 0].astype(np.float64) * 1e4 - want)) / typical
    bp_err = np.percentile(np.abs(bp[:, c, 0].astype(np.float64) - want), 95) / typical
    assert raw_err > 0.01
    assert bp_err < 1e-4


def test_bp_scale_changes_only_the_relative_price_channels(tmp_path):
    book = synth.make_book(center=100.0, tick=0.01, seed=3)
    path = synth.write_recording(tmp_path, book, synth.make_trades(book))
    raw, mid_raw = synth.load(T, path, LEVELS)
    bp, mid_bp = synth.load(T, path, LEVELS, feature_scale="bp")
    assert raw.dtype == bp.dtype == np.float32 and raw.shape == bp.shape
    assert np.array_equal(mid_raw, mid_bp), "labels must not depend on the scale"
    scaled = {"bid_px", "ask_px"} | set(T.BP_SCALED_FEATURES)
    for i, name in enumerate(NAMES):
        top = np.max(np.abs(bp[:, i, :]))
        if name in scaled:
            # same quantity in bp; the raw side carries float32 rounding
            assert np.allclose(bp[:, i, :], raw[:, i, :] * 1e4, rtol=0.02, atol=0.02 * top), name
        else:
            # unscaled, but still float64 against float32 arithmetic: rsi for one
            # is built from differences of mid and moves in the fifth digit
            assert np.allclose(bp[:, i, :], raw[:, i, :], rtol=1e-3, atol=1e-4), name


def test_bp_scale_brings_the_small_channels_within_range(tmp_path):
    book = synth.make_book(center=100000.0, tick=0.1, seed=3)
    path = synth.write_recording(tmp_path, book, synth.make_trades(book))
    raw, _ = synth.load(T, path, LEVELS)
    bp, _ = synth.load(T, path, LEVELS, feature_scale="bp")

    def typical(a):
        a = np.abs(a)
        return float(np.median(a[a > 0]))

    for name in ["bid_px", "ask_px", *T.BP_SCALED_FEATURES]:
        i = NAMES.index(name)
        assert typical(raw[:, i, :]) < 1e-3, name
        assert 1e-3 < typical(bp[:, i, :]) < 1e2, name


def test_unknown_feature_scale_is_rejected(tmp_path):
    book = synth.make_book(n=200)
    path = synth.write_recording(tmp_path, book, synth.make_trades(book, n_trades=50))
    with pytest.raises(ValueError):
        synth.load(T, path, LEVELS, feature_scale="ticks")


# ── trade clock ─────────────────────────────────────────────────────────────

TRADE_FEATS = ["trade_imb", "trade_vol", "trade_vwap"]


def _window_volume(book, arrival, size, window_ms):
    ts = book["timestamp"].to_numpy()
    return np.array([size[(arrival > t - window_ms) & (arrival <= t)].sum() for t in ts])


def test_event_clock_counts_only_trades_that_have_arrived(tmp_path):
    book = synth.make_book(n=400, seed=2)
    trades = synth.make_trades(book, n_trades=300, poll_ms=1000)
    path = synth.write_recording(tmp_path, book, trades)
    delay, window = 300, 1000
    feats, _ = synth.load(T, path, LEVELS, features=TRADE_FEATS, trade_window_ms=window,
                          trade_clock="event", trade_delay_ms=delay)
    assert feats.shape[0] == len(book)
    want = _window_volume(book, trades["event_ts"].to_numpy() + delay,
                          trades["sz"].to_numpy(), window)
    assert np.allclose(feats[:, 5, 0], np.log1p(want), rtol=1e-5, atol=1e-6)

    # The polled tape's own clock gives a different, later picture of the same trades.
    local, _ = synth.load(T, path, LEVELS, features=TRADE_FEATS, trade_window_ms=window)
    want_local = _window_volume(book, trades["timestamp"].to_numpy(),
                                trades["sz"].to_numpy(), window)
    assert np.allclose(local[:, 5, 0], np.log1p(want_local), rtol=1e-5, atol=1e-6)
    assert not np.allclose(local[:, 5, 0], feats[:, 5, 0])


def test_event_clock_needs_a_delay_and_the_exchange_time(tmp_path):
    book = synth.make_book(n=200)
    trades = synth.make_trades(book, n_trades=50)
    path = synth.write_recording(tmp_path / "ok", book, trades)
    with pytest.raises(ValueError, match="trade-delay-ms"):
        synth.load(T, path, LEVELS, features=TRADE_FEATS, trade_clock="event")
    with pytest.raises(ValueError, match="negative"):
        synth.load(T, path, LEVELS, features=TRADE_FEATS, trade_clock="event", trade_delay_ms=-5)
    bare = synth.write_recording(tmp_path / "bare", book, trades.drop(columns=["event_ts"]))
    with pytest.raises(ValueError, match="event_ts"):
        synth.load(T, bare, LEVELS, features=TRADE_FEATS, trade_clock="event", trade_delay_ms=100)


def test_trade_delay_is_resolved_per_venue_from_the_file_name():
    spec = "binance:400,mexc:500"
    assert T.resolve_trade_delay(spec, "/x/binance_BTCUSDPERP_20260101.csv") == 400
    assert T.resolve_trade_delay(spec, "/x/mexc_SOLUSDPERP_20260101.csv") == 500
    assert T.resolve_trade_delay("250", "/x/anything.csv") == 250
    assert T.resolve_trade_delay(None, "/x/anything.csv") is None
    # a venue the list leaves out keeps the recorder's clock
    assert T.resolve_trade_delay(spec, "/x/hyperliquid_ETHUSDPERP_20260101.csv") is None


def test_event_clock_leaves_an_unnamed_venue_on_the_local_clock(tmp_path):
    book = synth.make_book(n=300, seed=4)
    trades = synth.make_trades(book, n_trades=200, poll_ms=1000)
    path = synth.write_recording(tmp_path, book, trades, venue="mexc")
    local, _ = synth.load(T, path, LEVELS, features=TRADE_FEATS)
    named, _ = synth.load(T, path, LEVELS, features=TRADE_FEATS,
                          trade_clock="event", trade_delay_ms="mexc:300")
    unnamed, _ = synth.load(T, path, LEVELS, features=TRADE_FEATS,
                            trade_clock="event", trade_delay_ms="binance:300")
    assert np.array_equal(unnamed, local)
    assert not np.array_equal(named, local)


# ── checkpoint config ───────────────────────────────────────────────────────

def _args(**kw):
    base = dict(levels=20, time_steps=300, time_step_ms=100, price_norm="mid",
                volume_norm="log", features="spread,obi,rsi", feature_scale="raw",
                vol_window=50, ema_span=20, rsi_period=14, trade_window_ms=1000,
                trade_clock="local", trade_delay_ms=None, seed=42)
    base.update(kw)
    return argparse.Namespace(**base)


def test_config_round_trip_and_mismatch():
    saved = T.run_config(_args())
    assert saved["features"] == "obi,rsi,spread" and saved["seed"] == 42
    assert T.config_mismatches(saved, _args(features=" rsi , spread,obi")) == []
    diffs = T.config_mismatches(saved, _args(feature_scale="bp", levels=10))
    assert len(diffs) == 2 and any("feature_scale" in d for d in diffs)
    # seed is recorded but is not part of the input pipeline
    assert T.config_mismatches(saved, _args(seed=1)) == []


def test_a_checkpoint_without_config_is_read_as_the_legacy_pipeline():
    assert T.config_mismatches(None, _args()) == []
    assert any("feature_scale" in d for d in T.config_mismatches(None, _args(feature_scale="bp")))
    assert any("trade_clock" in d for d in
               T.config_mismatches(None, _args(trade_clock="event", trade_delay_ms="300")))
