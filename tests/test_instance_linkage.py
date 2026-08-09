"""Tests for evidence-based instance linkage (grounding/instance_linkage.py).

Covers the resolver contract:
- exactly-one-visible candidate resolves (strict tier)
- more than one visible candidate stays unresolved in strict tier
- unknown object type -> None
- relaxed tier picks the most-visible instance on a tie
- pct_pixels threshold and ``___N`` suffix merging feed ever_visible
- a non-circularity guard: resolution never depends on the ground-truth label
"""

import inspect
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grounding.instance_linkage import (
    InstanceLinker,
    InstanceVisibility,
    build_visibility_summary,
    iter_json_records,
    load_scene_instances,
    norm_type,
    resolve_instance,
)

# --- synthetic scene: two Chairs, one DiningTable, one Sofa ---
HOUSE_SPEC = {
    "objects": [
        {"id": "Chair|1", "objectType": "Chair", "position": {"x": 0.0, "y": 0.0, "z": 0.0}},
        {"id": "Chair|2", "objectType": "Chair", "position": {"x": 5.0, "y": 0.0, "z": 0.0}},
        {"id": "DiningTable|7|1", "objectType": "DiningTable",
         "position": {"x": 1.0, "y": 0.0, "z": 1.0}, "children": [
             {"id": "Mug|7|2", "objectType": "Mug", "position": {"x": 1.1, "y": 0.9, "z": 1.0}},
         ]},
        {"id": "Sofa|3", "objectType": "Sofa", "position": {"x": -2.0, "y": 0.0, "z": 3.0}},
    ]
}


def _summary(**vis):
    """Build a visibility summary from {instance_id: (visible, pct)} kwargs mapping.

    Keys use double-underscore for '|' since kwargs cannot contain '|'; we map
    them back. For explicit ids use the dict form via ``build_visibility_summary``.
    """
    records = [{"objects": {}}]
    for k, (visible, pct) in vis.items():
        records[0]["objects"][k] = {
            "object_type": k.split("|")[0],
            "visible": visible,
            "pct_pixels": pct,
        }
    return build_visibility_summary(records)


class TestLoadSceneInstances:
    def test_includes_nested_children(self):
        insts = load_scene_instances(HOUSE_SPEC)
        ids = {i.id for i in insts}
        assert "Mug|7|2" in ids  # nested child included
        assert len([i for i in insts if norm_type(i.object_type) == "chair"]) == 2


class TestResolverStrictTier:
    def test_exactly_one_visible_resolves(self):
        insts = load_scene_instances(HOUSE_SPEC)
        summary = build_visibility_summary([{"objects": {
            "Chair|1": {"object_type": "Chair", "visible": True, "pct_pixels": 0.4},
            "Chair|2": {"object_type": "Chair", "visible": False, "pct_pixels": 0.0},
        }}])
        resolved = resolve_instance(insts, summary, "chair", tier="strict")
        assert resolved is not None
        assert resolved.id == "Chair|1"

    def test_more_than_one_visible_unresolved_in_strict(self):
        insts = load_scene_instances(HOUSE_SPEC)
        summary = build_visibility_summary([{"objects": {
            "Chair|1": {"object_type": "Chair", "visible": True, "pct_pixels": 0.4},
            "Chair|2": {"object_type": "Chair", "visible": True, "pct_pixels": 0.1},
        }}])
        assert resolve_instance(insts, summary, "chair", tier="strict") is None

    def test_unknown_type_returns_none(self):
        insts = load_scene_instances(HOUSE_SPEC)
        summary = build_visibility_summary([{"objects": {
            "Chair|1": {"object_type": "Chair", "visible": True, "pct_pixels": 0.4},
        }}])
        assert resolve_instance(insts, summary, "refrigerator", tier="strict") is None

    def test_zero_visible_unresolved(self):
        insts = load_scene_instances(HOUSE_SPEC)
        summary = build_visibility_summary([{"objects": {
            "Chair|1": {"object_type": "Chair", "visible": False, "pct_pixels": 0.0},
            "Chair|2": {"object_type": "Chair", "visible": False, "pct_pixels": 0.0},
        }}])
        assert resolve_instance(insts, summary, "chair", tier="strict") is None

    def test_normalized_type_matches_across_spellings(self):
        insts = load_scene_instances(HOUSE_SPEC)
        summary = build_visibility_summary([{"objects": {
            "DiningTable|7|1": {"object_type": "DiningTable", "visible": True, "pct_pixels": 0.3},
        }}])
        # question phrasing "dining table" -> normalized "diningtable"
        resolved = resolve_instance(insts, summary, "dining table", tier="strict")
        assert resolved is not None and resolved.id == "DiningTable|7|1"


class TestResolverRelaxedTier:
    def test_relaxed_picks_most_visible(self):
        insts = load_scene_instances(HOUSE_SPEC)
        summary = build_visibility_summary([{"objects": {
            "Chair|1": {"object_type": "Chair", "visible": True, "pct_pixels": 0.10},
            "Chair|2": {"object_type": "Chair", "visible": True, "pct_pixels": 0.80},
        }}])
        # strict cannot disambiguate; relaxed picks the max-pct instance
        assert resolve_instance(insts, summary, "chair", tier="strict") is None
        resolved = resolve_instance(insts, summary, "chair", tier="relaxed")
        assert resolved is not None and resolved.id == "Chair|2"


class TestVisibilityAggregation:
    def test_pct_threshold_marks_ever_visible(self):
        # visible flag False, but pct >= 0.01 => ever_visible True
        summary = build_visibility_summary(
            [{"objects": {"Chair|1": {"object_type": "Chair", "visible": False,
                                      "pct_pixels": 0.02}}}]
        )
        assert summary["Chair|1"].ever_visible is True

    def test_below_threshold_and_invisible_is_not_visible(self):
        summary = build_visibility_summary(
            [{"objects": {"Chair|1": {"object_type": "Chair", "visible": False,
                                      "pct_pixels": 0.001}}}]
        )
        assert summary["Chair|1"].ever_visible is False

    def test_suffix_decomposition_merges_and_ors_visibility(self):
        # two ___N sub-parts of the same base id; one visible => base ever_visible
        summary = build_visibility_summary([{"objects": {
            "Dresser|2|1___0": {"object_type": "Dresser", "visible": False, "pct_pixels": 0.0},
            "Dresser|2|1___1": {"object_type": "Dresser", "visible": True, "pct_pixels": 0.5},
        }}])
        assert "Dresser|2|1" in summary
        assert summary["Dresser|2|1"].ever_visible is True
        assert summary["Dresser|2|1"].max_pct == pytest.approx(0.5)

    def test_ever_visible_ors_across_frames(self):
        summary = build_visibility_summary([
            {"objects": {"Chair|1": {"object_type": "Chair", "visible": False, "pct_pixels": 0.0}}},
            {"objects": {"Chair|1": {"object_type": "Chair", "visible": True, "pct_pixels": 0.3}}},
        ])
        assert summary["Chair|1"].ever_visible is True
        assert summary["Chair|1"].max_pct == pytest.approx(0.3)


class TestNonCircularity:
    """The resolver must never use the ground-truth answer to choose an instance."""

    def test_resolver_signatures_take_no_answer_or_label(self):
        for fn in (resolve_instance, InstanceLinker.resolve, InstanceLinker.resolve_pos):
            params = set(inspect.signature(fn).parameters)
            assert "answer" not in params
            assert "label" not in params
            assert "gpt" not in params
            assert "truth" not in params

    def test_resolution_is_identical_regardless_of_any_supposed_label(self):
        # Resolution depends only on positions + visibility. There is no channel
        # to pass a label; resolving twice (as if the "answer" were left, then
        # right) yields the same instance because the answer is never an input.
        insts = load_scene_instances(HOUSE_SPEC)
        summary = build_visibility_summary([{"objects": {
            "Chair|1": {"object_type": "Chair", "visible": True, "pct_pixels": 0.4},
            "Chair|2": {"object_type": "Chair", "visible": False, "pct_pixels": 0.0},
        }}])
        first = resolve_instance(insts, summary, "chair", tier="strict")
        second = resolve_instance(insts, summary, "chair", tier="strict")
        assert first is not None and second is not None
        assert first.id == second.id == "Chair|1"


class TestPrettyPrintedParsing:
    def test_iter_json_records_handles_concatenated_pretty_json(self):
        # Some offline_annos files (e.g. scene 000000) are pretty-printed
        # concatenated objects rather than one-line JSONL.
        blob = '{\n  "idx": 0,\n  "objects": {}\n}\n{\n  "idx": 1,\n  "objects": {}\n}\n'
        recs = list(iter_json_records(blob))
        assert [r["idx"] for r in recs] == [0, 1]


class TestInstanceLinkerIntegration:
    """Optional integration check against an extracted on-disk scene."""

    ANNOS = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "simsvsi", "annos", "data", "annos",
    )

    def test_resolve_known_scene_if_available(self):
        scene_dir = os.path.join(self.ANNOS, "001322")
        if not os.path.exists(os.path.join(scene_dir, "offline_annos__0.jsonl")):
            pytest.skip("scene 001322 offline_annos not extracted")
        linker = InstanceLinker(self.ANNOS)
        table = linker.resolve("001322", "0", "dining table", tier="strict")
        assert table is not None and table.id == "DiningTable|7|1"
        pos = linker.resolve_pos("001322", "0", "counter top", tier="strict")
        assert pos is not None and len(pos) == 3

    def test_unknown_scene_returns_none(self):
        linker = InstanceLinker(self.ANNOS)
        assert linker.resolve("999999", "0", "chair", tier="strict") is None
