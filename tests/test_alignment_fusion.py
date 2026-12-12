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
