#!/usr/bin/env python3

import importlib.util
import json
import math
import struct
import sys
import tempfile
from pathlib import Path


def main() -> None:
    script = Path(sys.argv[1])
    spec = importlib.util.spec_from_file_location("phase8_preflight", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    collector_path = script.with_name("collect_phase8_smoke.py")
    collector_spec = importlib.util.spec_from_file_location(
        "phase8_smoke_collector", collector_path
    )
    assert collector_spec is not None and collector_spec.loader is not None
    collector = importlib.util.module_from_spec(collector_spec)
    collector_spec.loader.exec_module(collector)

    summary = module.summarize([0, 1, 2, 9])
    assert summary["min"] == 0
    assert summary["q1"] == 0.75
    assert summary["median"] == 1.5
    assert summary["q3"] == 3.75
    assert summary["max"] == 9
    assert summary["mean"] == 3
    assert math.isclose(summary["std"], math.sqrt(12.5))

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        attrs = root / "attrs.bin"
        attrs.write_bytes(
            struct.pack("<IIQI", 0x41545452, 1, 4, 3)
            + struct.pack(
                "<12i",
                0, 0, 9,
                1, 1, 8,
                2, 2, 7,
                3, 3, 6,
            )
        )
        values = module.read_attributes(attrs)
        assert values.shape == (4, 3)
        assert values[:, 0].tolist() == [0, 1, 2, 3]
        a1_summary, _ = module.distribution_statistics("Toy", values)
        assert a1_summary["q1"] == 0.75
        assert a1_summary["q3"] == 2.25
        assert a1_summary["zero_count"] == 1
        assert sum(json.loads(a1_summary["histogram_10_counts"])) == 4

        no_promotions = module.promotion_summary_rows("Uniform", [])
        assert no_promotions == [
            {
                "distribution": "Uniform",
                "potential_promotion_cells": 0,
                "cell_id": "",
                "initial_occupancy": "",
                "final_occupancy": "",
                "estimated_crossing_batch": "",
            }
        ]
        candidates = module.promotion_summary_rows(
            "Zipf-1.5",
            [
                {
                    "cell_id": "4",
                    "initial_occupancy": "32",
                    "final_occupancy": "145",
                    "estimated_crossing_batch": "6",
                }
            ],
        )
        assert candidates[0]["potential_promotion_cells"] == 1

        ranges = root / "ranges.bin"
        ranges.write_bytes(
            struct.pack("<IIII", 0x4D415247, 1, 2, 3)
            + struct.pack(
                "<12i",
                0, 1, 0, 1, 8, 9,
                2, 3, 2, 3, 6, 7,
            )
        )
        predicates = module.read_ranges(ranges)
        assert predicates.shape == (2, 3, 2)
        assert module.eligible_counts(values, predicates).tolist() == [2, 2]

        same_a0 = {
            "Uniform": predicates,
            "Zipf-0.75": predicates.copy(),
        }
        module.assert_identical_a0(same_a0)
        changed = predicates.copy()
        changed[1, 0, 1] += 1
        try:
            module.assert_identical_a0({"Uniform": predicates, "Changed": changed})
        except RuntimeError as error:
            assert "a0" in str(error)
        else:
            raise AssertionError("a0 mismatch was accepted")

        diagnostic_rows = [
            {
                "distribution": distribution,
                "target_ratio": "0.01",
                "eligible_fraction": fraction,
                "a0_width": width,
                "a1_width": 20 + query,
                "a1_marginal_coverage": 0.2 + query * 0.01,
                "a2_width": 10 + query,
                "a2_marginal_coverage": 0.1 + query * 0.01,
                "logical_cells_intersected": 4 + query,
                "nonempty_cells_intersected": 3 + query,
            }
            for distribution in ("Uniform", "Zipf-0.75")
            for query, (fraction, width) in enumerate(((0.009, 90), (0.011, 91)))
        ]
        width_rows = module.range_width_summary_rows(diagnostic_rows)
        assert len(width_rows) == 2
        assert width_rows[0]["a0_width_min"] == 90
        assert width_rows[0]["a0_width_max"] == 91
        touched_rows = module.touched_cell_summary_rows(diagnostic_rows)
        assert len(touched_rows) == 2
        assert touched_rows[0]["logical_median"] == 4.5
        assert touched_rows[0]["nonempty_median"] == 3.5

        smoke = root / "smoke"
        smoke.mkdir()
        for distribution in ("uniform", "zipf-0.75"):
            directory = smoke / distribution
            directory.mkdir()
            (directory / "cell.jsonl").write_text(
                json.dumps({
                    "record_type": "cell_diagnostics", "batch_index": 1,
                    "brute_to_dsg_transition_count": 2, "non_empty_cells": 7,
                    "dsg_cells": 3, "exact_list_cells": 4,
                }) + "\n" + json.dumps({
                    "record_type": "query", "batch_index": 1,
                    "range_ratio": 0.01, "budget_mode": "fixed",
                    "current_state_recall": 0.9, "query_qps": 123.0,
                }) + "\n",
                encoding="utf-8",
            )
            (directory / "resource.txt").write_text(
                "Maximum resident set size (kbytes): 456\nExit status: 0\n",
                encoding="utf-8",
            )
        collected = collector.collect("Toy", smoke / "uniform")
        assert collected == {
            "distribution": "Toy", "exit_code": 0, "recall": 0.9,
            "qps": 123.0, "promotion_count": 2, "non_empty_cells": 7,
            "dsg_cells": 3, "exact_list_cells": 4, "peak_rss_kib": 456,
        }
        smoke_output = root / "smoke.csv"
        sys.argv = [
            str(collector_path),
            "--smoke-root", str(smoke),
            "--output", str(smoke_output),
        ]
        collector.main()
        smoke_rows = smoke_output.read_text(encoding="utf-8").splitlines()
        assert smoke_rows[1].startswith("Uniform,")
        assert smoke_rows[2].startswith("Zipf-0.75,")


if __name__ == "__main__":
    main()
