import calendar
import csv
import json
import math

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from validate_images import main as validate_images


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"

SCHEMA_DIR = ROOT_DIR / "data" / "schemas"

DATASET_PATH = DATA_DIR / "behavioral_features.jsonl"

SCHEMA_PATH = (
    SCHEMA_DIR / "behavioral_features.schema.json"
)

TIMEZONE = ZoneInfo("Asia/Colombo")


# =========================================================
# FILE UTILITIES
# =========================================================

def load_csv(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


def load_jsonl(path):

    records = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():

                continue

            try:

                records.append(json.loads(line))

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON at line {line_number}: "
                    f"{error}"
                ) from error

    return records


def parse_datetime(value):

    result = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if result.tzinfo is None:

        raise ValueError(
            "Timezone-aware datetime required."
        )

    return result


def approximately_equal(actual, expected):

    return (
        actual is not None
        and math.isclose(
            actual,
            expected,
            rel_tol=0,
            abs_tol=0.0001
        )
    )


# =========================================================
# SCHEMA VALIDATION
# =========================================================

def validate_schema(records):

    with open(
        SCHEMA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        schema = json.load(file)

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker()
    )

    errors = []

    if not records:

        errors.append(
            "Behavioral dataset is empty."
        )

    for index, record in enumerate(records, 1):

        for error in validator.iter_errors(record):

            field = ".".join(
                str(item)
                for item in error.absolute_path
            )

            errors.append(
                f"Record {index}, {field}: "
                f"{error.message}"
            )

    return errors


# =========================================================
# WINDOW VALIDATION
# =========================================================

def validate_window(record, participant):

    errors = []

    window_id = record["window_id"]

    start = parse_datetime(
        record["window_start"]
    ).astimezone(TIMEZONE)

    end = parse_datetime(
        record["window_end"]
    ).astimezone(TIMEZONE)

    if start >= end:

        return [
            f"{window_id}: Invalid time window."
        ]

    quality = record["data_quality"]

    duration = end - start

    if duration.total_seconds() % 86400 != 0:

        errors.append(
            f"{window_id}: Window must contain whole days."
        )

    expected_days = duration.days

    if quality["expected_days"] != expected_days:

        errors.append(
            f"{window_id}: Incorrect expected_days."
        )

    if record["window_type"] == "calendar_month":

        month_days = calendar.monthrange(
            start.year,
            start.month
        )[1]

        if (
            start.day != 1
            or end.day != 1
            or start.hour != 0
            or end.hour != 0
            or start.minute != 0
            or end.minute != 0
            or start.second != 0
            or end.second != 0
            or start.microsecond != 0
            or end.microsecond != 0
            or expected_days != month_days
        ):

            errors.append(
                f"{window_id}: Invalid calendar-month window."
            )

    elif record["window_type"] == "weekly":

        if expected_days != 7:

            errors.append(
                f"{window_id}: Weekly window must be 7 days."
            )

    elif record["window_type"] == "rolling_30_days":

        if expected_days != 30:

            errors.append(
                f"{window_id}: Rolling window must be 30 days."
            )

    enrolled_at = parse_datetime(
        participant["enrolled_at"]
    ).astimezone(TIMEZONE)

    eligible_days = max(
        0,
        (end - max(start, enrolled_at)).days
    )

    if quality["covered_days"] > eligible_days:

        errors.append(
            f"{window_id}: Coverage includes "
            "ineligible pre-enrollment days."
        )

    return errors


# =========================================================
# DATA QUALITY VALIDATION
# =========================================================

def validate_data_quality(record):

    errors = []

    window_id = record["window_id"]

    quality = record["data_quality"]

    expected = quality["expected_days"]

    covered = quality["covered_days"]

    missing = quality["missing_days"]

    if covered > expected:

        errors.append(
            f"{window_id}: Covered days exceed expected days."
        )

    if covered + missing != expected:

        errors.append(
            f"{window_id}: Coverage day counts are inconsistent."
        )

    if not approximately_equal(
        quality["coverage_ratio"],
        covered / expected
    ):

        errors.append(
            f"{window_id}: Incorrect coverage ratio."
        )

    if covered == 0:

        expected_status = "unavailable"

    elif covered == expected:

        expected_status = "complete"

    else:

        expected_status = "partial"

    if quality["coverage_status"] != expected_status:

        errors.append(
            f"{window_id}: Incorrect coverage status."
        )

    return errors


# =========================================================
# FEATURE VALIDATION
# =========================================================

def validate_features(record):

    errors = []

    window_id = record["window_id"]

    features = record["features"]

    covered = record["data_quality"]["covered_days"]

    if covered == 0:

        if any(
            value is not None
            for value in features.values()
        ):

            errors.append(
                f"{window_id}: Unavailable windows "
                "must contain null features."
            )

        return errors

    posts = features["post_count"]

    active_days = features["active_days"]

    late_night = features["late_night_post_count"]

    interactions = features["interaction_count"]

    # Current synthetic contract requires all counts
    # when coverage is available.

    required_counts = [
        posts,
        active_days,
        late_night,
        interactions
    ]

    if any(value is None for value in required_counts):

        return [
            f"{window_id}: Missing required synthetic counts."
        ]

    if active_days > covered:

        errors.append(
            f"{window_id}: Active days exceed covered days."
        )

    if active_days > posts:

        errors.append(
            f"{window_id}: Active days exceed post count."
        )

    if posts > 0 and active_days == 0:

        errors.append(
            f"{window_id}: Posts exist without active days."
        )

    if late_night > posts:

        errors.append(
            f"{window_id}: Late-night posts exceed total posts."
        )

    if not approximately_equal(
        features["posts_per_day"],
        posts / covered
    ):

        errors.append(
            f"{window_id}: Incorrect posts_per_day."
        )

    if not approximately_equal(
        features["interactions_per_day"],
        interactions / covered
    ):

        errors.append(
            f"{window_id}: Incorrect interactions_per_day."
        )

    if posts == 0:

        if features["late_night_post_ratio"] is not None:

            errors.append(
                f"{window_id}: Ratio must be null "
                "when post count is zero."
            )

    else:

        if not approximately_equal(
            features["late_night_post_ratio"],
            late_night / posts
        ):

            errors.append(
                f"{window_id}: Incorrect late-night ratio."
            )

    return errors


# =========================================================
# REGISTRY AND PROVENANCE VALIDATION
# =========================================================

def validate_relationships(
    record,
    participants,
    observations
):

    errors = []

    window_id = record["window_id"]

    participant_id = record["participant_id"]

    participant = participants.get(participant_id)

    if participant is None:

        return [
            f"{window_id}: Participant "
            f"'{participant_id}' does not exist."
        ]

    if participant["consent_status"] != "granted":

        errors.append(
            f"{window_id}: Participant consent unavailable."
        )

    if participant["participant_status"] != "active":

        errors.append(
            f"{window_id}: Participant is not active."
        )

    if record["data_origin"] != "synthetic":

        errors.append(
            f"{window_id}: Only synthetic records allowed."
        )

    if record["data_origin"] != participant["data_origin"]:

        errors.append(
            f"{window_id}: Data origin mismatch."
        )

    aggregation_origin = record[
        "data_quality"
    ]["aggregation_origin"]

    source_ids = record["source_observation_ids"]

    if aggregation_origin == "simulated_aggregate":

        if source_ids:

            errors.append(
                f"{window_id}: Simulated aggregates "
                "must not claim observed-event provenance."
            )

    elif aggregation_origin == "observed_events":

        if not source_ids:

            errors.append(
                f"{window_id}: Observed aggregate "
                "requires source observations."
            )

    start = parse_datetime(record["window_start"])

    end = parse_datetime(record["window_end"])

    for observation_id in source_ids:

        observation = observations.get(
            observation_id
        )

        if observation is None:

            errors.append(
                f"{window_id}: Observation "
                f"'{observation_id}' does not exist."
            )

            continue

        if observation["participant_id"] != participant_id:

            errors.append(
                f"{window_id}: Observation participant mismatch."
            )

        if observation["source_platform"] not in record[
            "source_platforms"
        ]:

            errors.append(
                f"{window_id}: Observation platform mismatch."
            )

        if observation["data_origin"] != record["data_origin"]:

            errors.append(
                f"{window_id}: Observation origin mismatch."
            )

        content_time = observation["content_created_at"]

        if not content_time:

            errors.append(
                f"{window_id}: Observation time is unknown."
            )

        else:

            timestamp = parse_datetime(content_time)

            if not start <= timestamp < end:

                errors.append(
                    f"{window_id}: Observation outside window."
                )

    errors.extend(
        validate_window(record, participant)
    )

    return errors


# =========================================================
# DUPLICATE AND OVERLAP VALIDATION
# =========================================================

def validate_dataset_structure(records):

    errors = []

    window_ids = Counter(
        record["window_id"]
        for record in records
    )

    for window_id, count in window_ids.items():

        if count > 1:

            errors.append(
                f"Duplicate window ID: {window_id}"
            )

    grouped = defaultdict(list)

    for record in records:

        key = (
            record["participant_id"],
            record["window_type"],
            tuple(sorted(record["source_platforms"])),
            record["feature_version"]
        )

        grouped[key].append(record)

    for key, windows in grouped.items():

        windows.sort(
            key=lambda item: parse_datetime(
                item["window_start"]
            )
        )

        seen_intervals = set()

        previous_end = None

        for window in windows:

            start = parse_datetime(
                window["window_start"]
            )

            end = parse_datetime(
                window["window_end"]
            )

            interval = (start, end)

            if interval in seen_intervals:

                errors.append(
                    f"{window['window_id']}: Duplicate time window."
                )

            seen_intervals.add(interval)

            # Rolling windows may intentionally overlap.

            if (
                window["window_type"] != "rolling_30_days"
                and previous_end is not None
                and start < previous_end
            ):

                errors.append(
                    f"{window['window_id']}: Overlapping window."
                )

            if previous_end is None:

                previous_end = end

            else:

                previous_end = max(previous_end, end)

    return errors


# =========================================================
# DATASET SUMMARY
# =========================================================

def print_summary(records):

    participant_counts = Counter(
        record["participant_id"]
        for record in records
    )

    coverage_counts = Counter(
        record["data_quality"]["coverage_status"]
        for record in records
    )

    print("\nBEHAVIORAL DATASET SUMMARY")
    print("-" * 50)

    print(
        f"Total behavioral windows: {len(records)}"
    )

    print(
        f"Total participants: {len(participant_counts)}"
    )

    print("\nWindows per participant:")

    for key, count in sorted(
        participant_counts.items()
    ):

        print(f"  {key}: {count}")

    print("\nCoverage status:")

    for key, count in sorted(
        coverage_counts.items()
    ):

        print(f"  {key}: {count}")

    mean_coverage = sum(
        record["data_quality"]["coverage_ratio"]
        for record in records
    ) / len(records)

    print(
        f"\nMean window coverage: "
        f"{mean_coverage:.2%}"
    )

    print("\nData origin: synthetic")

    print(
        "Aggregation origin: simulated_aggregate"
    )


# =========================================================
# MAIN VALIDATION PIPELINE
# =========================================================

def main():

    print("=" * 50)
    print("C4 - BEHAVIORAL DATASET VALIDATION")
    print("=" * 50)

    previous_result = validate_images()

    if previous_result not in (0, None):

        print(
            "\nPrevious dataset validation failed."
        )

        return 1

    participants = {
        record["participant_id"]: record
        for record in load_csv(
            DATA_DIR / "participants.csv"
        )
    }

    observations = {
        record["observation_id"]: record
        for record in load_csv(
            DATA_DIR / "observations.csv"
        )
    }

    records = load_jsonl(DATASET_PATH)

    errors = validate_schema(records)

    if not errors:

        try:

            errors.extend(
                validate_dataset_structure(records)
            )

            for record in records:

                errors.extend(
                    validate_relationships(
                        record,
                        participants,
                        observations
                    )
                )

                errors.extend(
                    validate_data_quality(record)
                )

                errors.extend(
                    validate_features(record)
                )

        except (ValueError, TypeError) as error:

            errors.append(
                f"Invalid dataset value: {error}"
            )

    if errors:

        print("\nBEHAVIORAL VALIDATION FAILED")

        for error in errors:

            print(f" - {error}")

        print(
            f"\nTotal errors: {len(errors)}"
        )

        return 1

    print("\nBEHAVIORAL VALIDATION PASSED")

    print_summary(records)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())