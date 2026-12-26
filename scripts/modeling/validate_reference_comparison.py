from __future__ import annotations

import sys

from pathlib import Path

from reference_comparison import (
    REPORT_DIR,
    MODEL_IDS,
    assess_comparison,
    preflight,
    render_markdown,
    verify_digest,
    read_json,
    canonical_json,
    file_digest,
    require,
)


def validate_comparison_report(
    report_dir=REPORT_DIR,
):

    report_dir = Path(report_dir)

    json_path = (
        report_dir
        / "reference_comparison_report.json"
    )

    markdown_path = (
        report_dir
        / "reference_comparison_report.md"
    )

    before = {
        "json": file_digest(json_path),
        "markdown": file_digest(markdown_path),
    }

    original = read_json(json_path)

    verify_digest(
        original,
        "report_digest",
    )

    require(
        set(original["model_results"])
        == set(MODEL_IDS),
        "Unexpected model comparison inventory.",
    )

    require(
        original["candidate_model_count"] == 4,
        "Unexpected candidate model count.",
    )

    bootstrap = original["participant_bootstrap"]

    require(
        bootstrap["participant_count"] == 45
        and bootstrap["requested_repetitions"] == 1000
        and bootstrap["valid_repetitions"]
        + bootstrap["skipped_repetitions"]
        == 1000,
        "Bootstrap inventory mismatch.",
    )

    require(
        len(bootstrap["paired_auc_differences"]) == 6,
        "Paired comparison count mismatch.",
    )

    importance = original["permutation_importance"]

    for model_id in MODEL_IDS:

        rows = importance["feature_importances"][
            model_id
        ]

        require(
            len(rows) == 12
            and all(
                len(row["repeated_auc_drops"]) == 10
                for row in rows
            ),
            "Unexpected permutation importance inventory.",
        )

    boundaries = original["verification_boundaries"]

    for field in (
        "new_model_training_performed",
        "test_predictive_evaluation_performed",
        "hyperparameter_tuning_performed",
        "clinical_assessment",
    ):

        require(
            boundaries[field] is False,
            f"Invalid research boundary: {field}.",
        )

    require(
        markdown_path.read_text(
            encoding="utf-8"
        ) == render_markdown(original),
        "Markdown report content mismatch.",
    )

    reconstructed = assess_comparison()

    require(
        canonical_json(original)
        == canonical_json(reconstructed),
        "Comparison reconstruction mismatch.",
    )

    require(
        before == {
            "json": file_digest(json_path),
            "markdown": file_digest(markdown_path),
        },
        "Comparison report files changed during validation.",
    )

    return original


def main():

    print("=" * 65)
    print("C4 - COMPARATIVE REPORT VALIDATION")
    print("=" * 65)

    try:

        preflight()

        report = validate_comparison_report()

        print("\nReport integrity: PASSED")
        print("Candidate inventory: PASSED")
        print("Common validation partition: PASSED")
        print("Participant bootstrap inventory: PASSED")
        print("Paired comparisons: PASSED")
        print("Permutation importance inventory: PASSED")
        print("Deterministic report reconstruction: PASSED")
        print("Report preservation: PASSED")
        print("Model artifact preservation: PASSED")

        print(
            "Provisional reference model:",
            report["model_selection"]["selected_model_id"],
        )

        print("Test predictive evaluation: false")
        print("Clinical assessment: false")

        print(
            "Overall status:",
            report["overall_status"],
        )

        return 0

    except Exception as error:

        print(
            f"VALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())