import numpy as np
from pipeline.associate import associate


def _ppe(**kw):
    out = {}
    for k, v in kw.items():
        v = np.array(v, float).reshape(-1, 5)
        out[k] = (v[:, :4], v[:, 4])
    return out


def test_two_overlapping_workers_get_own_helmets():
    # two workers standing close; person boxes overlap heavily horizontally
    persons = [[100, 100, 200, 400], [160, 110, 260, 410]]
    helmets = [[120, 100, 170, 140, 0.9],      # worker 0 head
               [190, 110, 240, 150, 0.8]]      # worker 1 head (also inside box of worker 0 partly)
    res = associate(persons, _ppe(helmet=helmets))
    assert res[0]["helmet_state"] == "helmet" and res[1]["helmet_state"] == "helmet"
    assert abs(res[0]["helmet_conf"] - 0.9) < 1e-6 and abs(res[1]["helmet_conf"] - 0.8) < 1e-6


def test_mixed_helmet_and_no_helmet():
    persons = [[100, 100, 200, 400], [300, 100, 400, 400]]
    ppe = _ppe(helmet=[[120, 100, 170, 140, 0.9]], no_helmet=[[320, 100, 370, 140, 0.7]])
    res = associate(persons, ppe)
    assert res[0]["helmet_state"] == "helmet"
    assert res[1]["helmet_state"] == "no_helmet"


def test_conflict_resolved_by_confidence_one_head_per_person():
    persons = [[100, 100, 200, 400]]
    ppe = _ppe(helmet=[[120, 100, 170, 140, 0.4]], no_helmet=[[122, 102, 172, 142, 0.8]])
    res = associate(persons, ppe)
    assert res[0]["helmet_state"] == "no_helmet"


def test_vest_goes_to_torso_not_head_band_and_unknown_when_missing():
    persons = [[100, 100, 200, 400]]
    ppe = _ppe(vest=[[105, 190, 195, 300, 0.85]])
    res = associate(persons, ppe)
    assert res[0]["vest_state"] == "vest"
    assert res[0]["helmet_state"] == "unknown"


def test_ppe_outside_person_ignored():
    persons = [[100, 100, 200, 400]]
    ppe = _ppe(helmet=[[500, 100, 550, 140, 0.9]])
    assert associate(persons, ppe)[0]["helmet_state"] == "unknown"


def test_pose_regions_resolve_ambiguity():
    persons = [[100, 100, 300, 400], [120, 100, 320, 400]]       # heavily overlapping boxes
    helmets = [[130, 100, 170, 140, 0.9], [270, 100, 310, 140, 0.9]]
    regions = {"head": [[125, 95, 175, 145], [265, 95, 315, 145]], "torso": [None, None]}
    res = associate(persons, _ppe(helmet=helmets), regions=regions)
    assert res[0]["helmet_state"] == "helmet" and res[1]["helmet_state"] == "helmet"
