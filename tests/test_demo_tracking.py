from cvat_harness.demo_data import make_tracking_scene


def test_long_tracking_demo_has_1000_frames_and_reentry():
    frames, gold = make_tracking_scene(seed=3, n_frames=1000, size=96)
    assert len(frames) == len(gold) == 1000
    assert frames[0].shape == (96, 96, 3)
    assert {g["label"] for gs in gold.values() for g in gs} == {"crate", "ball", "cone"}
    assert all({"crate", "ball"} <= {g["label"] for g in gold[t]} for t in range(1000))
    assert any(g["label"] == "cone" for g in gold[100])
    assert all(all(g["label"] != "cone" for g in gold[t]) for t in range(200, 250))  # exited
    assert any(g["label"] == "cone" for g in gold[300])                              # re-entered


def test_tracking_demo_trajectories_stay_in_frame():
    frames, gold = make_tracking_scene(seed=1, n_frames=800, size=64)
    for t in (0, 199, 399, 400, 799):
        for g in gold[t]:
            ys, xs = g["mask"].nonzero()
            assert xs.min() >= 0 and xs.max() < 64 and ys.min() >= 0 and ys.max() < 64
            assert g["mask"].sum() > 20
