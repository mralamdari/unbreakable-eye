from src.engine.pipeline import (
    HANDOFF_RADIUS,
    _inherit_from_dead,
    _release_dead_trackers,
)


def test_dead_track_is_registered_with_position():
    track_to_customer = {7: 42}
    last_pos = {7: (100.0, 200.0)}
    track_dist, dead = {}, {}
    _release_dead_trackers(set(), track_to_customer, last_pos, track_dist, dead, 1000.0)
    assert 7 in dead and dead[7][0] == 42
    assert track_to_customer == {} and last_pos == {}


def test_nearby_new_track_inherits_identity():
    dead = {7: (42, 100.0, 200.0, 999.0)}
    track_to_customer, last_pos = {}, {9: (100.0 + HANDOFF_RADIUS / 2, 200.0)}
    inherited = _inherit_from_dead([9], track_to_customer, last_pos, dead, 1000.0)
    assert inherited == {9}
    assert track_to_customer[9] == 42


def test_far_track_does_not_inherit():
    dead = {7: (42, 0.0, 0.0, 999.0)}
    track_to_customer, last_pos = {}, {9: (5000.0, 5000.0)}
    assert _inherit_from_dead([9], track_to_customer, last_pos, dead, 1000.0) == set()
