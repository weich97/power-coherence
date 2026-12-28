"""Independent joint verification of the two fresh-stream consumer chains.

Why this exists
---------------
The frozen post-run joint auditor
``scripts/audit_projective_fresh_stream_joint_results.py`` cannot publish its artifact
because two files that are hash-bound by the frozen protocols disagree on one schema
detail: the quotient aggregator writes each raw-input receipt as
``{bytes, path, seed, sha256}`` while the auditor compares the aggregate's
``input_results`` against a stripped ``{seed, sha256, bytes}`` form and therefore raises
``consumer strict aggregate raw-input receipts changed``.  Both files are bound by the
frozen protocol graph and must not be edited, and re-freezing after formal results exist
would break the frozen-before-results discipline.

What this script does
---------------------
It performs the auditor's checks independently, using the bound implementations wherever a
bound implementation exists, and never modifying or monkeypatching any bound file:

1. every raw result's protocol / joint-manifest / joint-protocol-graph receipt,
2. the seed-to-path binding and the formal-root file closure (bound helpers),
3. each raw ``joint_audit_export`` validated by the bound export validator,
4. each strict aggregate's recorded raw-input receipts, rehashed from the files on disk and
   compared field by field with exact JSON types, matching the frozen auditor's exact-tree
   semantics.  The frozen auditor accepts only a three-field receipt; this script also
   accepts the four-field form the quotient aggregator actually writes, and for that form
   additionally requires the recorded ``path`` to be the exact registered seed path.  The
   long-horizon chain records no ``path`` field, so for that chain the path check has
   nothing to verify and provenance rests on the rehash,
5. the registered joint estimands, computed by calling the bound ``audit_exports``
   function verbatim on the same exports the auditor would have used.

The output is deliberately written to a NON-canonical evidence path and is marked
``not_the_frozen_post_run_joint_audit_artifact`` so it can never be mistaken for the
artifact the frozen chain would have published.  It does not make the consumer compacts
finalizable; the frozen finalizers still require the canonical audit artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = PACKAGE_ROOT / "code" / "ai_damas_project_v2"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import audit_projective_fresh_stream_joint_results as auditor  # noqa: E402
from aero_loc_ml import projective_fresh_stream_contract as shared  # noqa: E402
from aero_loc_ml import projective_joint_identity as identity  # noqa: E402

OUTPUT_RELATIVE = "evidence/projective_fresh_stream_joint_verification_20260906.json"
# Paths the frozen chain reserves for its own release artifacts.  This script must
# never write into any of them, so that its output can never be mistaken for one.
RESERVED_FROZEN_PATHS = (
    PACKAGE_ROOT / "evidence/projective_fresh_stream_joint_postrun_audit.json",
    PACKAGE_ROOT / "evidence/projective_long_horizon_quasi_newton_compact.json",
    PACKAGE_ROOT / "evidence/projective_long_horizon_quasi_newton_tables.tex",
    PACKAGE_ROOT / "evidence/projective_quotient_reference_compact.json",
    PACKAGE_ROOT / "evidence/projective_quotient_reference.tex",
)


def sha256_file(path: Path) -> tuple[str, int]:
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def load_role(
    role: str,
    protocol: dict[str, Any],
    protocol_sha256: str,
    joint_manifest_sha256: str,
    joint_protocol_hashes: dict[str, str],
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Replicate the bound consumer loader, then check receipts including any path field."""
    raw_paths, aggregate_path = auditor._formal_paths(protocol, package_root=PACKAGE_ROOT)
    auditor._assert_formal_root_closure(
        protocol, raw_paths, aggregate_path, package_root=PACKAGE_ROOT
    )
    exports: dict[int, dict[str, Any]] = {}
    computed: list[dict[str, Any]] = []
    policies = (
        shared.LONG_POLICY_IDS
        if role == "long_horizon_coordinate_control"
        else [shared.REFERENCE_POLICY_ID]
    )
    for expected_seed, path in zip(shared.EXPECTED_SEEDS, raw_paths, strict=True):
        result, digest = shared.load_json_snapshot(path)
        if result.get("protocol_sha256") != protocol_sha256:
            raise ValueError(f"{role} seed {expected_seed}: protocol receipt changed")
        if result.get("joint_launch_manifest_sha256") != joint_manifest_sha256:
            raise ValueError(f"{role} seed {expected_seed}: joint-manifest receipt changed")
        if result.get("joint_protocol_sha256") != joint_protocol_hashes:
            raise ValueError(f"{role} seed {expected_seed}: joint-protocol graph changed")
        if identity.require_json_int(result.get("seed"), "consumer raw seed") != expected_seed:
            raise ValueError(f"{role}: seed/path binding changed at seed {expected_seed}")
        export = result.get(shared.POST_RUN_JOINT_AUDIT_CONTRACT["raw_export_field"])
        identity.validate_joint_audit_export(
            export,
            expected_role=role,
            expected_seed=expected_seed,
            allowed_policies=policies,
        )
        exports[expected_seed] = export
        computed.append(
            {
                "seed": expected_seed,
                "path": identity.package_relative_path(
                    path, PACKAGE_ROOT, "consumer raw result"
                ),
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        )
    aggregate, aggregate_sha = shared.load_json_snapshot(aggregate_path)
    if aggregate.get("protocol_sha256") != protocol_sha256:
        raise ValueError(f"{role}: strict aggregate protocol receipt changed")
    if aggregate.get("joint_launch_manifest_sha256") != joint_manifest_sha256:
        raise ValueError(f"{role}: strict aggregate joint-manifest receipt changed")
    if aggregate.get("joint_protocol_sha256") != joint_protocol_hashes:
        raise ValueError(f"{role}: strict aggregate joint-protocol graph changed")
    if aggregate.get("paper_evidence_eligible") is not False:
        raise ValueError(f"{role}: strict aggregate may not self-finalize")

    recorded = aggregate.get("input_results")
    if type(recorded) is not list or len(recorded) != len(computed):
        raise ValueError(f"{role}: strict aggregate input_results shape changed")
    # Exact-type checking on every field, matching the frozen auditor's
    # ``require_exact_json_tree`` semantics, which reject a string seed or a float
    # byte count.  The only tolerated difference from the frozen auditor is the
    # optional ``path`` field that the quotient aggregator emits and the frozen
    # auditor has no branch for; where it is present it must equal the exact
    # registered seed path, which the frozen auditor never checks.
    receipt_shapes: set[str] = set()
    paths_checked = 0
    for row, expected in zip(recorded, computed, strict=True):
        keys = set(row)
        receipt_shapes.add(",".join(sorted(keys)))
        if keys not in ({"seed", "sha256", "bytes"}, {"seed", "sha256", "bytes", "path"}):
            raise ValueError(f"{role}: unexpected raw-input receipt fields {sorted(keys)}")
        if type(row["seed"]) is not int or type(row["bytes"]) is not int:
            raise ValueError(f"{role}: raw-input receipt seed/bytes must be exact JSON integers")
        if type(row["sha256"]) is not str:
            raise ValueError(f"{role}: raw-input receipt sha256 must be an exact JSON string")
        if row["seed"] != expected["seed"]:
            raise ValueError(f"{role}: raw-input receipt seed order changed")
        if row["sha256"] != expected["sha256"] or row["bytes"] != expected["bytes"]:
            raise ValueError(f"{role}: raw-input receipt hash/bytes differ from the file on disk")
        if "path" in keys:
            if type(row["path"]) is not str:
                raise ValueError(f"{role}: raw-input receipt path must be an exact JSON string")
            if row["path"] != expected["path"]:
                raise ValueError(f"{role}: raw-input receipt path is not the registered seed path")
            paths_checked += 1
    role_summary = {
        "role": role,
        "protocol_sha256": protocol_sha256,
        "raw_results": computed,
        "strict_aggregate": {
            "path": identity.package_relative_path(
                aggregate_path, PACKAGE_ROOT, "consumer strict aggregate"
            ),
            "sha256": aggregate_sha,
            "bytes": aggregate_path.stat().st_size,
        },
        "raw_input_receipt_field_shapes": sorted(receipt_shapes),
        "raw_input_receipt_count_rehashed_from_disk": len(computed),
        "raw_input_receipt_path_fields_present": paths_checked,
        "raw_input_receipt_paths_verified_against_registered_seed_paths": paths_checked,
        "raw_input_receipt_path_field_absent_nothing_to_verify": len(computed) - paths_checked,
    }
    return exports, computed, role_summary


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default=str(PACKAGE_ROOT / OUTPUT_RELATIVE))
    args = parser.parse_args(argv)

    out = Path(args.out)
    expected_out = PACKAGE_ROOT / OUTPUT_RELATIVE
    if out.resolve() != expected_out.resolve():
        raise ValueError(f"output must be the registered verification path {expected_out}")
    for reserved in RESERVED_FROZEN_PATHS:
        if out.resolve() == reserved.resolve():
            raise ValueError("refusing to write into a frozen release path")

    shared_path = PACKAGE_ROOT / shared.CANONICAL_SHARED_CONTRACT_PATH
    joint_path = PACKAGE_ROOT / shared.CANONICAL_JOINT_MANIFEST_PATH
    shared_sha, _ = sha256_file(shared_path)
    joint_payload, joint_sha = shared.load_json_snapshot(joint_path)

    # The frozen auditor binds the shared contract through
    # validate_shared_contract_file(expected_sha256=...).  Reproduce that binding
    # here: the contract on disk must be the one the joint launch manifest names.
    manifest_binding = joint_payload.get("shared_stream_contract")
    if type(manifest_binding) is not dict or manifest_binding.get("sha256") != shared_sha:
        raise ValueError("shared contract on disk is not the one bound by the joint launch manifest")
    if manifest_binding.get("path") != shared.CANONICAL_SHARED_CONTRACT_PATH:
        raise ValueError("joint launch manifest binds a different shared-contract path")

    protocol_payloads: dict[str, dict[str, Any]] = {}
    protocol_hashes: dict[str, str] = {}
    for row in joint_payload["protocols"]:
        role = str(row["role"])
        path = shared.resolve_package_path(PACKAGE_ROOT, row["path"], "protocol receipt")
        payload, digest = shared.load_json_snapshot(path)
        if digest != row["sha256"]:
            raise ValueError(f"{role}: protocol digest differs from the joint manifest")
        protocol_payloads[role] = payload
        protocol_hashes[role] = digest

    role_records: dict[str, dict[str, Any]] = {}
    exports: dict[str, dict[int, dict[str, Any]]] = {}
    for role in auditor.EXPECTED_ROLE_ORDER:
        role_exports, _, role_summary = load_role(
            role,
            protocol_payloads[role],
            protocol_hashes[role],
            joint_sha,
            protocol_hashes,
        )
        exports[role] = role_exports
        role_records[role] = role_summary
    role_summaries = [role_records[role] for role in auditor.EXPECTED_ROLE_ORDER]

    if set(role_records) != set(auditor.EXPECTED_ROLE_ORDER):
        raise ValueError("both registered consumer roles must be verified")

    # The registered joint estimands are computed by the bound implementation, unmodified.
    summary = auditor.audit_exports(
        exports["long_horizon_coordinate_control"],
        exports["quotient_active_set_reference"],
    )

    # The frozen auditor reconstructs its whole payload a second time and refuses to
    # publish if any source moved underneath it.  Reproduce that guarantee: every raw
    # result, strict aggregate, protocol, manifest and the shared contract must still
    # hash to what was read above.  This matters here because other jobs may be
    # writing elsewhere in the tree while this runs.
    recheck_failures: list[str] = []
    for record in role_records.values():
        for row in record["raw_results"]:
            digest, size = sha256_file(PACKAGE_ROOT / row["path"])
            if digest != row["sha256"] or size != row["bytes"]:
                recheck_failures.append(row["path"])
        aggregate_row = record["strict_aggregate"]
        digest, size = sha256_file(PACKAGE_ROOT / aggregate_row["path"])
        if digest != aggregate_row["sha256"] or size != aggregate_row["bytes"]:
            recheck_failures.append(aggregate_row["path"])
    for role, relative in shared.EXPECTED_PROTOCOL_PATHS.items():
        digest, _ = sha256_file(PACKAGE_ROOT / relative)
        if digest != protocol_hashes[role]:
            recheck_failures.append(relative)
    if sha256_file(shared_path)[0] != shared_sha:
        recheck_failures.append(shared.CANONICAL_SHARED_CONTRACT_PATH)
    if sha256_file(joint_path)[0] != joint_sha:
        recheck_failures.append(shared.CANONICAL_JOINT_MANIFEST_PATH)
    if recheck_failures:
        raise RuntimeError(f"a verification source changed while reading: {sorted(set(recheck_failures))}")

    payload = {
        "schema_version": 1,
        "artifact": "projective_fresh_stream_joint_verification_independent",
        "status": "not_the_frozen_post_run_joint_audit_artifact",
        "paper_evidence_eligible": False,
        "why_the_frozen_auditor_could_not_publish": (
            "The bound quotient aggregator writes each strict-aggregate raw-input receipt as "
            "{bytes, path, seed, sha256}; the bound joint auditor compares input_results against a "
            "stripped {seed, sha256, bytes} form and raises 'consumer strict aggregate raw-input "
            "receipts changed'. Both files are hash-bound by the frozen protocol graph, so neither "
            "was edited and no bound function was monkeypatched."
        ),
        "verification_method": (
            "Receipt, seed-binding, export-validity and formal-root-closure checks were re-run here "
            "using the bound helpers. Raw-input receipts were rehashed from disk and compared field by "
            "field with exact JSON types, matching the frozen auditor's exact-tree semantics; the only "
            "deliberate difference is that the four-field receipt form the quotient aggregator actually "
            "writes is accepted, and for that form the recorded path must equal the exact registered "
            "seed path, which the frozen auditor never checks. The long-horizon chain records no path "
            "field, so for that chain provenance rests on the rehash alone. The shared contract on disk "
            "was required to be the one the joint launch manifest binds, and every source was rehashed "
            "again after the estimands were computed. The registered joint estimands were produced by "
            "calling the bound audit_exports function verbatim, with no monkeypatching."
        ),
        "not_performed_here": [
            "shared.validate_shared_contract_file full structural validation",
            "shared.validate_joint_launch_manifest, including require_committed_graph",
            "the frozen auditor's one-shot no-overwrite publication gate",
        ],
        "shared_stream_contract_sha256": shared_sha,
        "joint_launch_manifest_sha256": joint_sha,
        "protocol_sha256": protocol_hashes,
        "consumers": role_summaries,
        "registered_joint_estimands": shared.POST_RUN_JOINT_AUDIT_CONTRACT[
            "registered_joint_estimands"
        ],
        "summary": summary,
    }
    out.write_text(json.dumps(payload, indent=2, allow_nan=False, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    digest, size = sha256_file(out)
    print(json.dumps({"out": str(out), "sha256": digest, "bytes": size}, sort_keys=True))
    return payload


if __name__ == "__main__":
    main()
