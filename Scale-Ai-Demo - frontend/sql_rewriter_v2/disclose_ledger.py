"""disclose_ledger.py — Session-level disclosure ledger for SafeCoarsen.

Enforces three invariants across a session:

Invariant 1 — Monotone granularity (original):
    If session S has ever seen source value V released under label L,
    any future query releasing V must use label L or coarser.

Invariant 2 — Contributor set isolation (new):
    If a contributor set C was released under label L, any future output
    whose contributor set is a proper subset of C decomposes the merge —
    it must be forced to label L or suppressed.
    Also: if a new output's contributor set intersects a prior group's
    contributor set and the intersection is smaller than k, suppress the
    new output (conservative cross-attribute protection).
"""

from __future__ import annotations

from typing import Optional


class DisclosureLedger:
    """Session-level disclosure ledger enforcing invariants 1 and 2.

    Args:
        hierarchy: dict mapping node -> parent. Used for label coarseness
                   comparison (invariant 1).
    """

    def __init__(self, hierarchy: dict[str, str | None]) -> None:
        self._hierarchy = hierarchy
        self._depth_cache: dict[str, int] = {}

        # Internal structure per session:
        # {
        #   session_id: {
        #     "label_map": {source_value: label | None},  ← invariant 1
        #     "groups": [                                  ← invariant 2
        #       {
        #         "contributor_set": frozenset,
        #         "label": str | None,
        #         "grouping_attribute": str,
        #       }, ...
        #     ]
        #   }
        # }
        self._ledger: dict[str, dict] = {}

    # -------------------------------------------------------------------------
    # Hierarchy helpers (invariant 1)
    # -------------------------------------------------------------------------

    def _depth(self, node: str) -> int:
        if node in self._depth_cache:
            return self._depth_cache[node]
        depth = 0
        current = node
        visited = set()
        while current in self._hierarchy and self._hierarchy[current] is not None:
            parent = self._hierarchy[current]
            if parent in visited:
                break
            visited.add(current)
            current = parent
            depth += 1
        self._depth_cache[node] = depth
        return depth

    def _is_coarser_or_equal(self, label_a: str, label_b: str) -> bool:
        """Return True if label_a is coarser than or equal to label_b."""
        if label_a == label_b:
            return True
        current = label_b
        visited = set()
        while current in self._hierarchy and self._hierarchy[current] is not None:
            parent = self._hierarchy[current]
            if parent in visited:
                break
            visited.add(current)
            current = parent
            if current == label_a:
                return True
        return self._depth(label_a) < self._depth(label_b)

    def _coarser_of(self, label_a: str | None, label_b: str | None) -> str | None:
        if label_a is None or label_b is None:
            return None
        if self._is_coarser_or_equal(label_a, label_b):
            return label_a
        return label_b

    # -------------------------------------------------------------------------
    # Session initialisation helpers
    # -------------------------------------------------------------------------

    def _session(self, session_id: str) -> dict:
        """Return the session dict, creating it if needed."""
        if session_id not in self._ledger:
            self._ledger[session_id] = {"label_map": {}, "groups": []}
        return self._ledger[session_id]

    # -------------------------------------------------------------------------
    # Invariant 2 helpers — contributor set checks
    # -------------------------------------------------------------------------

    def _find_superset_label(
        self,
        session_id: str,
        proposed_contributor_set: frozenset,
    ) -> str | None | object:
        """Check subset containment (invariant 2, check A).

        If proposed_contributor_set is a proper subset of any previously
        disclosed group's contributor set, return the coarsest such label.
        This catches filter-based subset extraction.

        Returns:
            str: the label that must be applied (or coarser)
            None: the superset group was suppressed — suppress new group too
            _UNSEEN: no prior superset found — no constraint from this check
        """
        session = self._ledger.get(session_id, {})
        groups = session.get("groups", [])

        result_label = _UNSEEN
        for group in groups:
            prior_set = group["contributor_set"]
            if not prior_set:
                continue
            # proposed is a proper subset of prior
            if proposed_contributor_set < prior_set:
                label = group["label"]
                if result_label is _UNSEEN:
                    result_label = label
                else:
                    result_label = self._coarser_of(result_label, label)
        return result_label

    def _check_cross_attribute(
        self,
        session_id: str,
        proposed_contributor_set: frozenset,
        k: int,
    ) -> bool:
        """Check cross-attribute intersection (invariant 2, check C).

        Returns True if the proposed contributor set intersects any prior
        disclosed group in a way that produces an intersection smaller than k.
        Conservative heuristic — suppresses when intersection < k regardless
        of whether the requester can actually compute it.

        Note: this is conservative. The paper states this explicitly.
        """
        session = self._ledger.get(session_id, {})
        groups = session.get("groups", [])

        for group in groups:
            prior_set = group["contributor_set"]
            if not prior_set:
                continue
            # Skip if one contains the other (handled by subset check)
            if proposed_contributor_set <= prior_set or prior_set <= proposed_contributor_set:
                continue
            intersection = proposed_contributor_set & prior_set
            if 0 < len(intersection) < k:
                return True
        return False

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def record(
        self,
        session_id: str,
        coarsening_map: dict[str, str | None],
        contributor_sets: dict[str, frozenset] | None = None,
        grouping_attribute: str = "unknown",
    ) -> None:
        """Record a released coarsening map for this session.

        Updates both invariant 1 (label_map) and invariant 2 (groups list).

        Args:
            session_id: Stable session identifier.
            coarsening_map: {source_value: label | None} from SafeCoarsen.
            contributor_sets: {source_value: frozenset of contributor IDs}.
                              If None, invariant 2 data is not recorded.
            grouping_attribute: The grouping column name (e.g. "department").
        """
        s = self._session(session_id)
        label_map = s["label_map"]

        # Invariant 1 — update label_map
        for source_value, label in coarsening_map.items():
            if source_value in label_map:
                label_map[source_value] = self._coarser_of(label_map[source_value], label)
            else:
                label_map[source_value] = label

        # Invariant 2 — build merged contributor sets per released label
        # and append to groups list
        if contributor_sets:
            # Merge contributor sets that share the same coarsened label
            label_to_contributors: dict[str | None, frozenset] = {}
            for source_value, label in coarsening_map.items():
                cset = contributor_sets.get(source_value, frozenset())
                if label in label_to_contributors:
                    label_to_contributors[label] = label_to_contributors[label] | cset
                else:
                    label_to_contributors[label] = cset

            for label, cset in label_to_contributors.items():
                if not cset:
                    continue
                s["groups"].append({
                    "contributor_set": cset,
                    "label": label,
                    "grouping_attribute": grouping_attribute,
                })

    def get_prior_label(
        self,
        session_id: str,
        source_value: str,
    ) -> str | None | object:
        """Return the previously released label for this source value.

        Returns:
            str: label previously released
            None: group was previously suppressed
            _UNSEEN: source value has never been disclosed
        """
        s = self._ledger.get(session_id, {})
        label_map = s.get("label_map", {})
        if source_value not in label_map:
            return _UNSEEN
        return label_map[source_value]

    def tighten(
        self,
        session_id: str,
        proposed_map: dict[str, str | None],
        probe_rows: list[dict],
        predicate,
        grouping_attribute: str = "unknown",
        k: int = 1,
    ) -> dict[str, str | None]:
        """Tighten a proposed coarsening map against both invariants.

        Invariant 1: if proposed label is finer than prior label for a
                     source value, force it back to the prior label.

        Invariant 2a (subset containment): if the proposed contributor set
                      is a proper subset of a prior group's contributor set,
                      force the prior group's label.

        Invariant 2c (cross-attribute): if the proposed contributor set
                      intersects a prior group's contributor set with
                      intersection < k, suppress the group.

        After any tightening, re-checks predicate on merged groups to
        prevent relabeling attacks (label says X but data is only subset of X).

        Args:
            session_id: Stable session identifier.
            proposed_map: {source_value: label | None} from SafeCoarsen.
            probe_rows: list of dicts from probe query with contributor IDs.
            predicate: current predicate function (group_dict -> bool).
            grouping_attribute: grouping column name for invariant 2 tracking.
            k: safety bound for cross-attribute intersection check.

        Returns:
            Tightened coarsening map.
        """
        if session_id not in self._ledger:
            return proposed_map

        # Build probe_rows lookup: {source_value: probe_row_dict}
        probe_lookup: dict[str, dict] = {}
        for row in probe_rows:
            val = row.get("value")
            if val is not None:
                probe_lookup[val] = row

        # Build contributor sets from probe rows
        contributor_sets: dict[str, frozenset] = {}
        for source_value in proposed_map:
            row = probe_lookup.get(source_value)
            if row is not None:
                ids = row.get("_sc_contributor_ids")
                if ids:
                    contributor_sets[source_value] = frozenset(ids)
                else:
                    contributor_sets[source_value] = frozenset()

        tightened: dict[str, str | None] = {}
        label_to_rows: dict[str, list[dict]] = {}

        for source_value, proposed_label in proposed_map.items():
            # ---- Invariant 1 check ----
            prior = self.get_prior_label(session_id, source_value)

            if prior is _UNSEEN:
                working_label = proposed_label
            elif prior is None:
                tightened[source_value] = None
                continue
            elif proposed_label is None:
                tightened[source_value] = None
                continue
            elif self._is_coarser_or_equal(proposed_label, prior):
                working_label = proposed_label
            else:
                # Proposed finer than prior — tighten to prior
                working_label = prior

            if working_label is None:
                tightened[source_value] = None
                continue

            # ---- Invariant 2 check ----
            cset = contributor_sets.get(source_value, frozenset())

            if cset:
                # Check A: subset containment
                superset_label = self._find_superset_label(session_id, cset)
                if superset_label is None:
                    # Prior superset was suppressed — suppress this too
                    tightened[source_value] = None
                    continue
                elif superset_label is not _UNSEEN:
                    # Must use superset's label or coarser
                    if not self._is_coarser_or_equal(working_label, superset_label):
                        working_label = superset_label

                # Check C: cross-attribute intersection
                if self._check_cross_attribute(session_id, cset, k):
                    tightened[source_value] = None
                    continue

            tightened[source_value] = working_label
            _add_to_label_group(label_to_rows, working_label, probe_lookup.get(source_value))

        # Re-check predicate for tightened groups (relabeling attack prevention)
        failing_labels: set[str] = set()
        for label, rows in label_to_rows.items():
            if label is None:
                continue
            merged = _merge_probe_rows(rows, label)
            if merged is not None and not predicate(merged):
                failing_labels.add(label)

        final: dict[str, str | None] = {}
        for source_value, label in tightened.items():
            if label in failing_labels:
                final[source_value] = None
            else:
                final[source_value] = label

        return final

    def state(self, session_id: str) -> dict[str, str | None]:
        """Return the current label_map state for a session (for !ledger command)."""
        s = self._ledger.get(session_id, {})
        return dict(s.get("label_map", {}))

    def reset(self, session_id: str) -> None:
        """Clear the ledger for a session."""
        self._ledger.pop(session_id, None)


# ---------------------------------------------------------------------------
# Sentinel for "never seen"
# ---------------------------------------------------------------------------

class _UnseenType:
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    def __repr__(self):
        return "UNSEEN"

_UNSEEN = _UnseenType()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _add_to_label_group(
    label_to_rows: dict[str, list[dict]],
    label: str | None,
    row: dict | None,
) -> None:
    if label is None or row is None:
        return
    if label not in label_to_rows:
        label_to_rows[label] = []
    label_to_rows[label].append(row)


def _merge_probe_rows(rows: list[dict], label: str) -> dict | None:
    if not rows:
        return None
    merged: dict = {"value": label}
    total_agg = sum(float(r.get("_sc_agg_0") or 0) for r in rows)
    merged["_sc_agg_0"] = total_agg
    all_sets = [r.get("_seniority_set") for r in rows if r.get("_seniority_set")]
    if all_sets:
        merged["_seniority_set"] = set().union(*all_sets)
    return merged


# ---------------------------------------------------------------------------
# Builder helper
# ---------------------------------------------------------------------------

def build_hierarchy_dict(rows: list[tuple]) -> dict[str, str | None]:
    """Build hierarchy dict from (node, parent) DB rows."""
    return {node: parent for node, parent in rows}