import json

from evaluation.benchmark import (
    DEFAULT_CASES,
    load_cases,
    percentage,
    percentile,
    response_matches,
)


def test_evaluation_cases_are_valid() -> None:
    cases = load_cases(DEFAULT_CASES)

    assert len(cases) == 18
    assert len({case["id"] for case in cases}) == len(cases)


def test_response_matching_checks_required_and_forbidden_content() -> None:
    passed, reasons = response_matches(
        "Вы предпочитаете кофе.",
        {"response_any": ["коф"], "response_forbidden": ["storage_unavailable"]},
    )
    failed, failed_reasons = response_matches(
        "storage_unavailable",
        {"response_any": ["коф"]},
    )

    assert passed is True
    assert reasons == []
    assert failed is False
    assert len(failed_reasons) == 2


def test_response_matching_rejects_exposed_reasoning() -> None:
    passed, reasons = response_matches("<think>hidden reasoning</think>Готово.", {})

    assert passed is False
    assert reasons == ["forbidden response content: ['<think>', '</think>']"]


def test_summary_helpers_use_nearest_rank_and_exact_percentages() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0
    assert percentage(2, 3) == 66.7
    assert percentage(0, 0) == 0.0


def test_cases_file_is_valid_json() -> None:
    raw = DEFAULT_CASES.read_text(encoding="utf-8")

    assert isinstance(json.loads(raw), list)
