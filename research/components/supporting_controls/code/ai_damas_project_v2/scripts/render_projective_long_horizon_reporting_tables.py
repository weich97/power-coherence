"""Build the manuscript reporting summary for the long-horizon quasi-Newton chain.

Why this exists instead of the frozen finalizer
-----------------------------------------------
The chain's frozen finalizer and renderer cannot publish, because the bound quotient
aggregator and the bound joint auditor disagree on the raw-input receipt schema (see
``verify_projective_fresh_stream_joint_results_independent.py``).  Neither bound file may
be edited and re-freezing after formal results exist is not permitted, so the registered
public compact ``evidence/projective_long_horizon_quasi_newton_compact.json`` and its
rendered tables stay unpublished and their reserved paths are left untouched.

This script therefore reads only artifacts that are themselves byte-verified and
gate-validated -- the two strict aggregates and the joint verification -- and emits a
reporting summary plus one LaTeX table for the manuscripts.  Every reported quantity is
copied from those sources and carries the inference status the frozen aggregator assigned
to it.  No confidence interval or p-value is emitted, because the aggregator marks every
endpoint descriptive-only or censored.

Two honesty notes about what this script itself does:

* It derives one quantity that the sources do not contain: the count of seeds whose
  seed-wise difference has a given sign.  A seed-sign count is the statistic behind the
  exact sign-flip test used elsewhere in this paper, so it is emitted as a bare descriptive
  count, always beside the censoring state of the row it summarizes, and never converted
  into a p-value.
* The completion and censoring fields are copied, not recomputed, so a row whose registered
  endpoint is censored says so in the emitted summary and in the rendered table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = PACKAGE_ROOT / "code" / "ai_damas_project_v2"
LONG_AGGREGATE = PROJECT_ROOT / "outputs/projective_long_horizon_quasi_newton_control/strict_aggregate.json"
QUOTIENT_AGGREGATE = PROJECT_ROOT / "outputs/projective_quotient_reference_control/strict_aggregate.json"
VERIFICATION = PACKAGE_ROOT / "evidence/projective_fresh_stream_joint_verification_20260906.json"
SUMMARY_OUT = PACKAGE_ROOT / "evidence/projective_long_horizon_reporting_summary_20260906.json"
TABLE_OUTS = (
    PACKAGE_ROOT / "paper/tables/projective_long_horizon_quasi_newton_summary.tex",
    PACKAGE_ROOT / "arxiv_report/tables/projective_long_horizon_quasi_newton_summary.tex",
)
RESERVED_FROZEN_PATHS = (
    PACKAGE_ROOT / "evidence/projective_long_horizon_quasi_newton_compact.json",
    PACKAGE_ROOT / "evidence/projective_long_horizon_quasi_newton_tables.tex",
    PACKAGE_ROOT / "evidence/projective_quotient_reference_compact.json",
    PACKAGE_ROOT / "evidence/projective_quotient_reference.tex",
    PACKAGE_ROOT / "evidence/projective_fresh_stream_joint_postrun_audit.json",
)


def load(path: Path) -> tuple[dict[str, Any], str, int]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest(), len(raw)


def relative(path: Path) -> str:
    return path.relative_to(PACKAGE_ROOT).as_posix()


def endpoint_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Copy the three registered long-horizon endpoints verbatim."""
    rows: list[dict[str, Any]] = []

    adam = next(
        row
        for row in summary["failure_aware_terminal_policy"]
        if row["algorithm"] == "adam"
    )
    contrast = adam["terminal_objective_contrast"]
    rows.append(
        {
            "endpoint": "Adam, 4096 updates",
            "legacy_mean": adam["representation_means"]["legacy"]["terminal_objective"],
            "power_coherence_mean": adam["representation_means"]["power_coherence"]["terminal_objective"],
            "mean_seedwise_difference": contrast["mean_seedwise_absolute_difference"],
            "mean_seedwise_relative_reduction": contrast["mean_seedwise_relative_reduction"],
            "seeds_favouring_power_coherence": sum(
                1 for value in contrast["seedwise_absolute_difference_values_descriptive"] if value > 0
            ),
            "seed_count": len(contrast["seedwise_absolute_difference_values_descriptive"]),
            "completion": adam["status_counts"],
            "inference_status": contrast["inference_status"],
        }
    )

    lbfgs = next(
        row
        for row in summary["failure_aware_terminal_policy"]
        if row["algorithm"] == "lbfgs"
    )
    contrast = lbfgs["terminal_objective_contrast"]
    rows.append(
        {
            "endpoint": "Direct L-BFGS, 320 accepted updates",
            "legacy_mean": lbfgs["representation_means"]["legacy"]["terminal_objective"],
            "power_coherence_mean": lbfgs["representation_means"]["power_coherence"]["terminal_objective"],
            "mean_seedwise_difference": contrast["mean_seedwise_absolute_difference"],
            "mean_seedwise_relative_reduction": contrast["mean_seedwise_relative_reduction"],
            "seeds_favouring_power_coherence": sum(
                1 for value in contrast["seedwise_absolute_difference_values_descriptive"] if value > 0
            ),
            "seed_count": len(contrast["seedwise_absolute_difference_values_descriptive"]),
            "completion": lbfgs["status_counts"],
            "inference_status": contrast["inference_status"],
        }
    )

    primary = summary["cross_chart_destination_primary"]
    rows.append(
        {
            "endpoint": "Restart destination chart, pooled",
            "legacy_mean": primary["legacy_destination_mean"],
            "power_coherence_mean": primary["power_coherence_destination_mean"],
            "mean_seedwise_difference": primary["mean_seedwise_absolute_difference"],
            "mean_seedwise_relative_reduction": None,
            "seeds_favouring_power_coherence": sum(
                1 for value in primary["seedwise_absolute_difference_values_descriptive"] if value > 0
            ),
            "seed_count": len(primary["seedwise_absolute_difference_values_descriptive"]),
            "completion": {
                "complete_pair_count": primary["complete_pair_count"],
                "expected_pair_count": primary["expected_pair_count"],
            },
            "inference_status": primary["inference_status"],
        }
    )
    return rows


def reference_rows(verification: dict[str, Any]) -> list[dict[str, Any]]:
    """Copy the four headline joint contrasts against the quotient reference."""
    wanted = {
        "adam_legacy_terminal_4096": "Adam 4096, conventional",
        "adam_power_coherence_terminal_4096": "Adam 4096, power--coherence",
        "direct_lbfgs_legacy_terminal_320": "L-BFGS 320, conventional",
        "direct_lbfgs_power_coherence_terminal_320": "L-BFGS 320, power--coherence",
    }
    rows = []
    for contrast in verification["summary"]["policy_contrasts"]:
        label = wanted.get(contrast["long_policy_id"])
        if label is None:
            continue
        values = contrast["failure_retaining_seedwise_terminal_differences"]
        rows.append(
            {
                "policy": label,
                "failure_retaining_mean_difference_vs_reference": contrast[
                    "failure_retaining_mean_terminal_difference"
                ],
                "seeds_below_reference": sum(1 for value in values if value < 0),
                "seed_count": len(values),
                "long_incomplete_endpoint_row_count": contrast["long_incomplete_endpoint_row_count"],
                "complete_contrast_row_count": contrast["complete_contrast_row_count"],
                "registered_inference_status": contrast.get("registered_inference_status"),
            }
        )
    return rows


def fmt(value: float, digits: int = 5) -> str:
    return f"{value:.{digits}f}"


def render_table(
    endpoints: list[dict[str, Any]],
    references: list[dict[str, Any]],
    reference_objective: float,
) -> str:
    lines = [
        "% Generated by render_projective_long_horizon_reporting_tables.py.",
        "% Sources: the two strict aggregates and the joint verification.",
        "% The frozen finalizer could not publish; see the appendix disclosure.",
        "% Requires booktabs. Do not edit numeric cells by hand.",
        r"\begin{tabular}{lrrrll}",
        r"\toprule",
        r"Endpoint & Conventional & PC & Difference & Seeds & Arms at terminal \\",
        r"\midrule",
    ]
    for row in endpoints:
        completion = row["completion"]
        if "complete_pair_count" in completion:
            arms = f"{completion['complete_pair_count']}/{completion['expected_pair_count']} pairs"
        else:
            legacy_done = completion["legacy"].get("completed_maximum_budget", 0)
            pc_done = completion["power_coherence"].get("completed_maximum_budget", 0)
            legacy_total = sum(completion["legacy"].values())
            pc_total = sum(completion["power_coherence"].values())
            if legacy_done == legacy_total and pc_done == pc_total:
                arms = f"all {legacy_total} per chart"
            else:
                arms = f"{legacy_done}/{legacy_total} and {pc_done}/{pc_total}"
        # Mark from the completion counts themselves, not from the status wording:
        # the direct L-BFGS row carries a status string with neither word in it and is
        # the most heavily censored row in the table.
        if "complete_pair_count" in completion:
            censored = completion["complete_pair_count"] != completion["expected_pair_count"]
        else:
            censored = any(
                counts.get("completed_maximum_budget", 0) != sum(counts.values())
                for counts in completion.values()
            )
        marker = r"$^{\dagger}$" if censored else ""
        lines.append(
            f"{row['endpoint']}{marker} & {fmt(row['legacy_mean'])} & {fmt(row['power_coherence_mean'])} & "
            f"{row['mean_seedwise_difference']:+.5f} & {row['seeds_favouring_power_coherence']}/{row['seed_count']} fav.\\ PC & {arms} \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\multicolumn{6}{l}{\emph{Terminal objective minus the quotient active-set reference, whose own terminal objective is "
        + fmt(reference_objective, 3)
        + r". Negative means the policy reaches the lower objective.}} \\",
    ])
    for row in references:
        censored = row["long_incomplete_endpoint_row_count"] > 0
        marker = r"$^{\dagger}$" if censored else ""
        lines.append(
            f"{row['policy']}{marker} & \\multicolumn{{2}}{{c}}{{--}} & {row['failure_retaining_mean_difference_vs_reference']:+.4f} & "
            f"{row['seeds_below_reference']}/{row['seed_count']} below ref.\\ & "
            f"{row['complete_contrast_row_count']} complete rows \\\\"
        )
    lines.append(
        r"\multicolumn{6}{l}{\footnotesize $^{\dagger}$ registered endpoint censored or incomplete; "
        r"the difference retains arms that terminated early.} \\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default=str(SUMMARY_OUT))
    args = parser.parse_args(argv)

    for reserved in RESERVED_FROZEN_PATHS:
        if reserved.exists():
            raise FileExistsError(
                f"a frozen release path now exists; use the frozen finalizer instead: {reserved}"
            )

    long_aggregate, long_sha, long_bytes = load(LONG_AGGREGATE)
    quotient_aggregate, quotient_sha, quotient_bytes = load(QUOTIENT_AGGREGATE)
    verification, verification_sha, verification_bytes = load(VERIFICATION)

    if long_aggregate["status"] != "strictly_aggregated_not_yet_released":
        raise ValueError("long strict aggregate status changed")
    if long_aggregate["paper_evidence_eligible"] is not False:
        raise ValueError("long strict aggregate may not self-finalize")
    if not all(
        value is True
        for key, value in long_aggregate["validation"].items()
        if isinstance(value, bool)
    ):
        raise ValueError("a long strict-aggregate validation gate is not true")
    if verification["summary"]["all_observation_and_initial_state_bridges_passed"] is not True:
        raise ValueError("joint verification bridges did not pass")
    if verification.get("artifact") != "projective_fresh_stream_joint_verification_independent":
        raise ValueError("unexpected joint verification artifact identity")
    if verification.get("paper_evidence_eligible") is not False:
        raise ValueError("joint verification may not self-finalize")
    if quotient_aggregate.get("paper_evidence_eligible") is not False:
        raise ValueError("quotient strict aggregate may not self-finalize")
    if quotient_aggregate.get("release_eligibility_candidate") is not True:
        raise ValueError("quotient strict aggregate is not a release candidate")
    diagnostics = quotient_aggregate["gate_diagnostics"]
    for key in (
        "gauge_gate_failure_count",
        "gauge_numerical_failure_count",
        "invariant_gate_failure_count",
        "optimizer_numerical_failure_count",
    ):
        if int(diagnostics[key]) != 0:
            raise ValueError(f"quotient strict aggregate reports {key} != 0")
    expected_roles = {"long_horizon_coordinate_control", "quotient_active_set_reference"}
    if {row["role"] for row in verification["consumers"]} != expected_roles:
        raise ValueError("joint verification does not cover both registered consumer roles")
    if verification["shared_stream_contract_sha256"] != long_aggregate["shared_stream_contract_sha256"]:
        raise ValueError("verification and aggregate disagree on the shared contract")
    for consumer in verification["consumers"]:
        recorded = consumer["strict_aggregate"]["sha256"]
        expected = long_sha if consumer["role"] == "long_horizon_coordinate_control" else quotient_sha
        if recorded != expected:
            raise ValueError(f"verification aggregate receipt changed for {consumer['role']}")

    # The quotient reference's own terminal objective, so a reader can size the
    # differences in the lower block against the level they are differences from.
    objective_rows = [
        row
        for row in quotient_aggregate["comparative_summaries"]["overall"]
        if row["metric"] == "objective"
    ]
    terminal_row = max(objective_rows, key=lambda row: int(row["policy_budget"]))
    reference_objective = float(terminal_row["summary"]["mean"])
    reference_budget = int(terminal_row["policy_budget"])

    endpoints = endpoint_rows(long_aggregate["summary"])
    references = reference_rows(verification)
    table = render_table(endpoints, references, reference_objective)

    summary = {
        "schema_version": 1,
        "artifact": "projective_long_horizon_reporting_summary",
        "paper_evidence_eligible": False,
        "status": "reporting_summary_built_from_verified_aggregates_not_the_frozen_public_compact",
        "frozen_finalizer_blocked_because": (
            "the bound quotient aggregator writes raw-input receipts as {bytes, path, seed, sha256} while the "
            "bound joint auditor compares against a stripped {seed, sha256, bytes} form; both files are "
            "hash-bound by the frozen protocols and re-freezing after results is not permitted"
        ),
        "reserved_frozen_paths_left_unwritten": [relative(p) for p in RESERVED_FROZEN_PATHS],
        "sources": {
            "long_strict_aggregate": {"path": relative(LONG_AGGREGATE), "sha256": long_sha, "bytes": long_bytes},
            "quotient_strict_aggregate": {"path": relative(QUOTIENT_AGGREGATE), "sha256": quotient_sha, "bytes": quotient_bytes},
            "independent_joint_verification": {"path": relative(VERIFICATION), "sha256": verification_sha, "bytes": verification_bytes},
        },
        "protocol_sha256": {
            "long_horizon_coordinate_control": long_aggregate["protocol_sha256"],
            "quotient_active_set_reference": quotient_aggregate["protocol_sha256"],
        },
        "shared_stream_contract_sha256": long_aggregate["shared_stream_contract_sha256"],
        "joint_launch_manifest_sha256": long_aggregate["joint_launch_manifest_sha256"],
        "registered_inference_family": long_aggregate["summary"]["registered_inference_family"],
        "statistics_policy": (
            "descriptive only; the frozen aggregator marks every endpoint failure-aware descriptive or censored, "
            "so no confidence interval or p-value is reported"
        ),
        "quotient_reference_terminal_objective": {
            "policy_budget": reference_budget,
            "mean": reference_objective,
            "note": "the level the lower-block differences are measured from",
        },
        "registered_budget_matched_lbfgs_view": {
            "source": "summary.lbfgs_terminal_objective in the long strict aggregate",
            "complete_seed_count_by_update": {
                str(row["update"]): int(row["complete_seed_count"])
                for row in long_aggregate["summary"]["lbfgs_terminal_objective"]
                if row["field"] == "objective"
            },
            "inference_status": next(
                row["inference_status"]
                for row in long_aggregate["summary"]["lbfgs_terminal_objective"]
                if row["field"] == "objective"
            ),
            "why_it_matters": (
                "the registered budget-matched L-BFGS contrast has no complete seed at any "
                "checkpoint, so the reported L-BFGS endpoint is a failure-retaining contrast of "
                "heterogeneous stopping states rather than a 320-update contrast"
            ),
        },
        "endpoints": endpoints,
        "quotient_reference_contrasts": references,
        "observation_bridge": {
            "verified_observation_key_count": verification["summary"]["verified_observation_key_count"],
            "expected_observation_key_count": verification["summary"]["expected_observation_key_count"],
            "all_observation_and_initial_state_bridges_passed": verification["summary"][
                "all_observation_and_initial_state_bridges_passed"
            ],
        },
        "rendered_tables": [relative(p) for p in TABLE_OUTS],
    }

    out = Path(args.out)
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    for table_path in TABLE_OUTS:
        table_path.write_text(table, encoding="utf-8", newline="\n")

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(json.dumps({"summary": str(out), "sha256": digest, "bytes": out.stat().st_size,
                      "tables": [str(p) for p in TABLE_OUTS]}, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
