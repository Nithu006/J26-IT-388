
from __future__ import annotations

import sys

from integration_independence import (
    INTERFACE_VERSION,
    run_independence_suite,
    write_reports,
)


def main():

    print("=" * 65)
    print(
        "C4 - INTEGRATION INDEPENDENCE VALIDATION"
    )
    print("=" * 65)

    print(
        "\nExternal integration: "
        "HYPOTHETICAL FIXTURES ONLY"
    )

    try:

        report = run_independence_suite()

        for result in report["scenarios"]:

            print(
                f"[{result['status']}] "
                f"{result['scenario_id']} - "
                f"{result['name']}"
            )

            if result["error"]:

                print(
                    f"    Error: {result['error']}"
                )

        json_path, markdown_path = (
            write_reports(report)
        )

        summary = report["summary"]

        print("\n" + "=" * 65)
        print("INTEGRATION INDEPENDENCE SUMMARY")
        print("=" * 65)

        print(
            "Interface version:",
            INTERFACE_VERSION,
        )

        print(
            "Total scenarios:",
            summary["total_scenarios"],
        )

        print(
            "Passed:",
            summary["passed"],
        )

        print(
            "Failed:",
            summary["failed"],
        )

        print(
            "Dataset and contract assets:",
            summary["assets_before"],
        )

        print(
            "Asset preservation:",
            (
                "PASSED"
                if summary["asset_preservation"]
                else "FAILED"
            ),
        )

        print(
            "Previous regression baseline:",
            report["previous_regression_baseline"],
        )

        print(
            "Actual upstream compatibility: "
            "NOT VERIFIED"
        )

        print(
            "Actual trained model execution: false"
        )

        print(
            "Actual explanation generation: false"
        )

        print(
            "Clinical assessment: false"
        )

        print(
            "\nOverall status:",
            report["overall_status"],
        )

        print(
            "\nJSON report:",
            json_path,
        )

        print(
            "Markdown report:",
            markdown_path,
        )

        return (
            0
            if report["overall_status"]
            == "PASS_WITH_LIMITATIONS"
            else 1
        )

    except Exception as error:

        print(
            f"\nVALIDATION FAILED: "
            f"{type(error).__name__}: {error}"
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
