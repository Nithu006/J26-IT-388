import calendar
import csv
import json
import random

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "synthetic"

PARTICIPANTS_PATH = DATA_DIR / "participants.csv"

OUTPUT_PATH = DATA_DIR / "behavioral_features.jsonl"

TIMEZONE_NAME = "Asia/Colombo"

YEAR = 2026

RANDOM_SEED = 42

FEATURE_VERSION = "behavior-v0.1.0"


# =========================================================
# PARTICIPANT REGISTRY
# =========================================================

def load_participants():

    with open(
        PARTICIPANTS_PATH,
        "r",
        encoding="utf-8-sig"
    ) as file:

        participants = list(csv.DictReader(file))

    return [
        participant
        for participant in participants
        if (
            participant["data_origin"] == "synthetic"
            and participant["participant_status"] == "active"
            and participant["consent_status"] == "granted"
        )
    ]


# =========================================================
# MONTHLY WINDOW GENERATION
# =========================================================

def get_month_window(year, month):

    timezone = ZoneInfo(TIMEZONE_NAME)

    start = datetime(
        year,
        month,
        1,
        tzinfo=timezone
    )

    if month == 12:

        end = datetime(
            year + 1,
            1,
            1,
            tzinfo=timezone
        )

    else:

        end = datetime(
            year,
            month + 1,
            1,
            tzinfo=timezone
        )

    return start, end


# =========================================================
# SYNTHETIC BEHAVIOR PROFILES
# =========================================================

def get_behavior_profile(
    participant_id,
    month,
    rng
):

    if participant_id == "P001":

        posts = max(
            4,
            40 - month * 3
        )

        night_ratio = min(
            0.65,
            0.08 + month * 0.04
        )

        interactions = max(
            5,
            70 - month * 4
        )

    elif participant_id == "P002":

        posts = 25

        night_ratio = min(
            0.75,
            0.05 + month * 0.05
        )

        interactions = 40

    elif participant_id == "P003":

        posts = 28

        night_ratio = 0.10

        interactions = 55

    elif participant_id == "P004":

        if 4 <= month <= 7:

            posts = 8
            night_ratio = 0.35
            interactions = 15

        else:

            posts = 30
            night_ratio = 0.12
            interactions = 50

    elif participant_id == "P005":

        posts = 22

        night_ratio = 0.15

        interactions = 35

    elif participant_id == "P006":

        posts = 10 + month * 3

        night_ratio = 0.10

        interactions = 20 + month * 4

    else:

        posts = 20

        night_ratio = 0.10

        interactions = 30

    posts = max(
        0,
        posts + rng.randint(-3, 3)
    )

    interactions = max(
        0,
        interactions + rng.randint(-5, 5)
    )

    return posts, night_ratio, interactions


# =========================================================
# DATA COVERAGE SIMULATION
# =========================================================

def get_covered_days(
    participant_id,
    month,
    expected_days,
    eligible_days
):

    # Simulate unavailable data.

    if participant_id == "P005" and month in [3, 8]:

        return 0

    # Simulate partial coverage.

    if participant_id == "P005" and month in [5, 10]:

        return min(12, eligible_days)

    if participant_id == "P002" and month == 6:

        return min(20, eligible_days)

    return min(expected_days, eligible_days)


# =========================================================
# FEATURE GENERATION
# =========================================================

def generate_features(
    participant_id,
    month,
    expected_days,
    covered_days,
    rng
):

    if covered_days == 0:

        return {
            "post_count": None,
            "active_days": None,
            "posts_per_day": None,
            "late_night_post_count": None,
            "late_night_post_ratio": None,
            "interaction_count": None,
            "interactions_per_day": None
        }

    posts, night_ratio, interactions = (
        get_behavior_profile(
            participant_id,
            month,
            rng
        )
    )

    coverage_ratio = covered_days / expected_days

    # Simulate counts within the covered period only.

    posts = round(posts * coverage_ratio)

    interactions = round(
        interactions * coverage_ratio
    )

    active_days = min(
        covered_days,
        posts,
        max(0, round(posts * 0.75))
    )

    if posts > 0:

        active_days = max(1, active_days)

    late_night_posts = min(
        posts,
        round(posts * night_ratio)
    )

    return {
        "post_count": posts,

        "active_days": active_days,

        "posts_per_day": round(
            posts / covered_days,
            4
        ),

        "late_night_post_count": late_night_posts,

        "late_night_post_ratio": (
            round(late_night_posts / posts, 4)
            if posts > 0
            else None
        ),

        "interaction_count": interactions,

        "interactions_per_day": round(
            interactions / covered_days,
            4
        )
    }


# =========================================================
# DATA QUALITY METADATA
# =========================================================

def build_data_quality(
    expected_days,
    covered_days
):

    if covered_days == 0:

        status = "unavailable"

    elif covered_days == expected_days:

        status = "complete"

    else:

        status = "partial"

    return {
        "expected_days": expected_days,

        "covered_days": covered_days,

        "missing_days": (
            expected_days - covered_days
        ),

        "coverage_ratio": round(
            covered_days / expected_days,
            4
        ),

        "coverage_status": status,

        "aggregation_origin": "simulated_aggregate"
    }


# =========================================================
# BUILD BEHAVIORAL WINDOW
# =========================================================

def build_window(
    window_number,
    participant,
    month,
    rng
):

    participant_id = participant["participant_id"]

    start, end = get_month_window(
        YEAR,
        month
    )

    expected_days = calendar.monthrange(
        YEAR,
        month
    )[1]

    enrolled_at = datetime.fromisoformat(
        participant["enrolled_at"].replace(
            "Z",
            "+00:00"
        )
    ).astimezone(
        ZoneInfo(TIMEZONE_NAME)
    )

    # Exclude days before enrollment.
    # The enrollment day is also excluded when enrollment
    # occurs after midnight.

    eligible_start = max(
        start,
        enrolled_at
    )

    eligible_days = max(
        0,
        (end - eligible_start).days
    )

    covered_days = get_covered_days(
        participant_id,
        month,
        expected_days,
        eligible_days
    )

    features = generate_features(
        participant_id,
        month,
        expected_days,
        covered_days,
        rng
    )

    return {
        "window_id": f"WIN{window_number:03d}",

        "participant_id": participant_id,

        "window_start": start.isoformat(),

        "window_end": end.isoformat(),

        "window_type": "calendar_month",

        "timezone": TIMEZONE_NAME,

        "source_platforms": [
            "facebook"
        ],

        "source_observation_ids": [],

        "features": features,

        "data_quality": build_data_quality(
            expected_days,
            covered_days
        ),

        "feature_version": FEATURE_VERSION,

        "data_origin": "synthetic",

        "is_clinical_assessment": False
    }


# =========================================================
# MAIN PIPELINE
# =========================================================

def main():

    print("=" * 50)
    print("C4 - SYNTHETIC BEHAVIORAL DATASET")
    print("=" * 50)

    rng = random.Random(RANDOM_SEED)

    participants = load_participants()

    if not participants:

        raise ValueError(
            "No eligible synthetic participants found."
        )

    records = []

    window_number = 1

    for participant in participants:

        for month in range(1, 13):

            record = build_window(
                window_number,
                participant,
                month,
                rng
            )

            records.append(record)

            window_number += 1

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )

    print("\nGENERATION COMPLETED")

    print(
        f"Total participants: {len(participants)}"
    )

    print("Windows per participant: 12")

    print(
        f"Total behavioral windows: {len(records)}"
    )

    print(f"Random seed: {RANDOM_SEED}")

    print(
        f"Output: {OUTPUT_PATH.relative_to(ROOT_DIR)}"
    )


if __name__ == "__main__":

    main()