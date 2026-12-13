from lazulite.alignment.japanese.fusion import Target, consensus, fuse_timings


def test_votes_are_equal_with_priority_only_for_conflict():
    assert consensus({"r": 110, "n": 0}) == (55, ["r", "n"])
    assert consensus({"r": 111, "m": 0}) == (111, ["r"])
    assert consensus({"r": 900, "n": 110, "m": 90}) == (100, ["n", "m"])
    assert consensus({"r": 900, "n": 0, "m": 300}) == (900, ["r"])
    assert consensus({"r": 900, "x": 0, "n": 910, "m": 10}) == (905, ["r", "n"])
    assert consensus({"r": 900, "n": 110, "m": 90, "x": 100, "y": 800}) == (100, ["n", "m", "x"])


def test_legal_gap_and_previous_are_preserved_and_no_silence_is_filled():
    leaves = [Target("a", "l"), Target("b", "l"), Target("c", "l", (800, 900)), Target("d", "l")]
    axis = {"a": (100, 200), "d": (900, 1000)}
    result, review = fuse_timings(leaves, {"r": axis, "m": axis}, [(0, 220), (700, 1200)], [(720, 790)])
    assert result == {**axis, "b": (700, 800), "c": (800, 900)}
    assert [r["reasons"] for r in review] == [["interpolated"], ["previous"]]
    axis = {"a": (100, 200), "d": (200, 300)}
    result, review = fuse_timings(leaves, {"n": axis, "m": axis}, [(0, 310)])
    assert result == axis
    assert all(r["reasons"] == ["no_legal_space"] for r in review)


def test_consecutive_gaps_need_a_single_line_and_a_vocal_segment():
    leaves = [Target(k, "l") for k in "abcd"]
    axis = {"a": (0, 100), "d": (200, 300)}
    result, review = fuse_timings(leaves, {"r": axis}, [(0, 300)])
    assert result == {**axis, "b": (100, 150), "c": (150, 200)}
    assert [r["reasons"] for r in review] == [["interpolated"]] * 2
    leaves[2:] = [Target(k, "other") for k in "cd"]
    assert fuse_timings(leaves, {"r": axis}, [(0, 300)])[0] == axis
    assert fuse_timings(leaves, {"r": axis}, [])[0] == {}


def test_start_order_forced_minimum_is_flagged_without_retiming():
    predictions = {
        "r": {"a": (30553, 30573), "b": (30573, 30593)},
        "m": {"a": (30613, 30673), "b": (30673, 30713)},
    }
    result, review = fuse_timings([Target("a", "l"), Target("b", "l")], predictions, [(27533, 34900)])
    assert result == {"a": (30583, 30593), "b": (30593, 30594)}
    assert [r["object_id"] for r in review if "forced_1ms" in r["reasons"]] == ["b"]


def test_uncropped_predictions_and_previous_survive_but_gaps_need_vocals():
    targets = [Target("a", "l"), Target("b", "l"), Target("c", "l"), Target("d", "l", (11000, 11100))]
    axis = {"a": (50, 200), "c": (10000, 10150)}
    for vocals in ([], [(100, 200), (10000, 10100)]):
        result, review = fuse_timings(
            targets, {"r": axis, "n": axis}, [(0, 12000)], interpolation_segments=vocals
        )
        assert result == {**axis, "d": (11000, 11100)}
        assert review[0]["object_id"] == "b" and review[0]["reasons"] == ["no_legal_space"]


def test_pair_fallback_reports_both_endpoints_from_priority_model():
    predictions = {"r": {"a": (1000, 2000)}, "n": {"a": (0, 700)}, "m": {"a": (300, 710)}}
    result, (detail,) = fuse_timings([Target("a", "l")], predictions, [(0, 2500)])
    assert result["a"] == (1000, 2000)
    assert detail["contributors"] == {"start": ["r"], "end": ["r"]}
    assert "invalid_interval" in detail["reasons"]
    assert detail["candidates_ms"] == {k: v["a"] for k, v in predictions.items()}
