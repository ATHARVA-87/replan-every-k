"""Plant one fault at a time in a copy of the real data and check the validator catches it."""
import numpy as np
import pytest

from replan import ROOT, load_config
from replan import validate as v

CFG = load_config()["data"]
pytestmark = pytest.mark.skipif(not (ROOT / CFG["dir"]).exists(), reason="dataset not downloaded")


@pytest.fixture(scope="module")
def clean():
    return v.load_frames(CFG["dir"]), v.load_episode_meta(CFG["dir"]), v.template_distances()


def failed_checks(df, meta, template):
    report = v.run_checks(df, meta, CFG, template)
    return {i["check"] for i in report["issues"] if i["severity"] == "error"}


def set_column(df, rows, col, fn):
    """Apply fn to the array stored in column col for the given row labels."""
    df[col] = df[col].astype(object)
    for r in rows:
        df.at[r, col] = fn(np.asarray(df.at[r, col], dtype=np.float64))


def episode_rows(df, ep):
    return df.index[df.episode_index == ep]


def test_clean_data_passes(clean):
    df, meta, template = clean
    assert failed_checks(df, meta, template) == set()


def test_deleted_frame_is_caught(clean):
    df, meta, template = clean
    rows = episode_rows(df, 5)
    bad = df.drop(index=rows[len(rows) // 2])
    assert "frame_index" in failed_checks(bad, meta, template)


def test_timestamps_at_other_rate_are_caught(clean):
    df, meta, template = clean
    bad = df.copy()
    rows = episode_rows(bad, 7)
    bad.loc[rows, "timestamp"] = np.arange(len(rows), dtype=np.float32) * 0.05   # 20 Hz instead of 10 Hz
    assert "timestamps" in failed_checks(bad, meta, template)


def test_missing_block_offset_is_caught(clean):
    # Corners stored relative to the block's origin instead of the workspace (the public-copy bug).
    df, meta, template = clean
    bad = df.copy()

    def remove_offset(kp):
        pos, _ = v.block_pose_from_keypoints(kp)
        return (kp.reshape(8, 2) - pos).ravel()

    set_column(bad, episode_rows(bad, 11), v.KEYPOINTS, remove_offset)
    assert "range" in failed_checks(bad, meta, template)


def test_keypoints_in_metres_are_caught(clean):
    # Unit error: pixels written as metres, taking 1 px = 1 mm.
    df, meta, template = clean
    bad = df.copy()
    set_column(bad, episode_rows(bad, 13), v.KEYPOINTS, lambda kp: kp / 1000.0)
    assert "rigid_shape" in failed_checks(bad, meta, template)


def test_nan_action_is_caught(clean):
    df, meta, template = clean
    bad = df.copy()

    def put_nan(a):
        a = a.copy()
        a[0] = np.nan
        return a

    set_column(bad, [episode_rows(bad, 17)[10]], v.ACTION, put_nan)
    assert "finite" in failed_checks(bad, meta, template)
