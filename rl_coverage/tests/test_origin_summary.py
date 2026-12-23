"""起源汇总工具：首次事件与全部事件分开计数，异常数不得丢失。"""

from __future__ import annotations

import json

from tools.origin_summary import aggregate_origins


def _cell(category: str, first_bin: str | None, turns: dict, edge: int = 0) -> dict:
    return {
        "category": category,
        "first_event": None if first_bin is None else {"turn_bin": first_bin},
        "turn_bin_events": turns,
        "edge_adjacent": edge,
    }


def test_aggregate_origins_separates_first_and_all_turn_events(tmp_path) -> None:
    rows = [{
        "episode": 0,
        "residual_cells": 2,
        "summary": {
            "edge_adjacent_cells": 1,
            "valid_uncovered_event_anomalies": 0,
            "valid_uncovered_final_anomalies": [],
        },
        "cells": [
            _cell("never_raw", None, {"lt5deg": 0, "5to20deg": 0, "ge20deg": 0}, 1),
            _cell("gsd_reject", "5to20deg", {"lt5deg": 2, "5to20deg": 1, "ge20deg": 0}),
        ],
    }]
    (tmp_path / "origin_ep00.json").write_text(json.dumps(rows[0]), encoding="utf-8")

    result = aggregate_origins(rows)

    assert result["residual_cells"] == 2
    assert result["categories"] == {"never_raw": 1, "gsd_reject": 1}
    assert result["category_percent"]["never_raw"] == 50.0
    assert result["first_raw_turn_cells"] == {"5to20deg": 1}
    assert result["all_raw_turn_events"] == {"lt5deg": 2, "5to20deg": 1, "ge20deg": 0}
    assert result["first_turn_by_category"]["gsd_reject"] == {"5to20deg": 1}
    assert result["all_turns_by_category"]["gsd_reject"]["lt5deg"] == 2
    assert result["edge_adjacent_by_category"]["never_raw"] == 1
    assert result["valid_uncovered_final_anomalies"] == 0
