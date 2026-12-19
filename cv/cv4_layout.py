"""Describe simple and grouped layouts after CV4 has assigned categories."""
from collections import defaultdict


def describe_unstacked(rows, orientation, baseline):
    """Require labeled, disjoint bars at a common baseline before describing layout."""
    if not rows or baseline is None:
        return "ambiguous"
    category_axis = 0 if orientation == "v_bar" else 1
    value_axis = 1 - category_axis
    groups = defaultdict(list)
    for row in rows:
        box = row.get("bar_bbox")
        category, series = row.get("category"), row.get("series_id")
        if (not category or not series or not box or
                min(abs(box[value_axis] - baseline), abs(box[value_axis + 2] - baseline)) > 3):
            return "ambiguous"
        groups[category].append((box[category_axis], box[category_axis + 2], series))
    for group in groups.values():
        ordered = sorted(group)
        if (len({item[2] for item in ordered}) != len(ordered) or
                any(a[1] > b[0] for a, b in zip(ordered, ordered[1:]))):
            return "ambiguous"
    series_ids = {item[2] for group in groups.values() for item in group}
    if any(len(g) > 1 for g in groups.values()):
        return "grouped"
    return "simple" if len(series_ids) == 1 else "ambiguous"
