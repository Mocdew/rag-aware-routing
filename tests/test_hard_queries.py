"""Recompute the figures in the harder NexusCloud questions from the documented rules."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from math import ceil
from pathlib import Path

import pytest

from rag_router.dataset import BenchmarkItem, QueryKind
from rag_router.jsonl import read_jsonl
from rag_router.labeling.checks import contains_fact, has_required_facts

BENCHMARK = Path(__file__).resolve().parents[1] / "data" / "benchmark"
PRO, OLD_PRO, OVERAGE, OLD_OVERAGE = 49, 59, 0.80, 1.10
RETRIES = [30, 120, 600, 1800, 7200, 21600, 43200, 86400]


def money(value: float) -> str:
    return f"{value:.2f}".removesuffix(".00")


def day(start: date, days: int) -> str:
    return (start + timedelta(days=days)).isoformat()


def card(gross: float, count: int, rate: float, markup: float = 0.0) -> float:
    left = gross * (1 - markup)
    return left - left * rate - 0.30 * count


def transfer_fee(amount: float) -> float:
    return min(amount * 0.008, 5)


def volume_discount(fee: float) -> float:
    rate = 0.15 if fee >= 10_000 else 0.10 if fee >= 5_000 else 0.05 if fee >= 2_000 else 0
    return fee * (1 - rate)


def extra(calls: int, included: int, price: float) -> float:
    return max(calls - included, 0) / 10_000 * price


def instant(amount: float, rate: float = 0.01, cap: float = 25) -> float:
    return min(amount * rate, cap)


def monitoring(rates: list[float]) -> tuple[int, int]:
    """Month numbers (from 1) in which monitoring starts and the reserve is lifted."""
    start = next(i for i in range(1, len(rates)) if min(rates[i - 1 : i + 1]) > 0.9)
    end = next(i for i in range(start + 3, len(rates)) if max(rates[i - 2 : i + 1]) < 0.65)
    return start + 1, end + 1


STARTER_NET = card(1500, 10, 0.029, 0.015)
MONTHS = ["march", "april", "may", "june", "july", "august", "september", "october", "november"]
ENTER, LIFT = monitoring([0.92, 0.89, 0.95, 0.91, 0.64, 0.66, 0.5, 0.6, 0.64])
THIRD_RETRY = datetime(2026, 1, 1, 14) + timedelta(seconds=sum(RETRIES[:3]), minutes=90)
LAST_RETRY = datetime(2026, 1, 5, 6) + timedelta(seconds=sum(RETRIES))  # 5 January is a Monday

EXPECTED: dict[str, list[str]] = {
    "25 international card payments": [money(card(12_000, 25, 0.039, 0.01))],
    "three bank transfers": [money(3100 - sum(map(transfer_fee, (400, 700, 2000))))],
    "lost a dispute over a $480": [money(480 + 15 + 480 * 0.029 + 0.30)],
    "captured a $900 domestic": [money(900 * 0.029 + 0.30)],
    "captured a $650 domestic": [money(650 * 0.029 + 0.30)],
    "10 domestic card payments": [money(STARTER_NET - instant(STARTER_NET))],
    "80 domestic card payments": [money(card(40_000, 80, 0.024) * 0.95)],
    "two PrivateLink endpoints": [money(volume_discount(5500) + 600)],
    "signed 18 months ago": [money(volume_discount(10_000) * 0.9 + 300)],
    "$4,900 monthly list fee": [money(volume_discount(4900) - volume_discount(5000))],
    "3,000,000 read events": [money(volume_discount(2000) + 3_000_000 / 10_000 * 0.10)],
    "down for 500 minutes": [money(volume_discount(3000) * 0.25)],
    "largest whole number of downtime": [f"{int(43_200 * 0.0005)} minutes"],
    "450,000 API calls in May 2025": [
        money(OLD_PRO + extra(450_000, 300_000, OLD_OVERAGE) + PRO)
    ],
    "bought an annual Pro plan on 1 April 2025": [
        "$"
        + money(
            extra(700_000, 300_000, OLD_OVERAGE) + extra(700_000, 300_000, OVERAGE)
        )
    ],
    "Workspace A bought": [
        "$" + money(extra(600_000, 300_000, OVERAGE) - extra(600_000, 500_000, OVERAGE))
    ],
    "24,000 ordinary API calls": [f"{24_000 // 400 - 24_000 // 600} minutes"],
    "single $2,600 instant payout": ["$" + money(instant(2600, 0.015, 40) - instant(2600))],
    "15 days left in a 30-day month": [money(PRO / 2 + PRO + extra(620_000, 500_000, OVERAGE))],
    "registered nonprofit will use Pro for two years": [money(PRO * 24 * (0.30 - 0.15))],
    "needs 320,000 more operations": [
        money(PRO + 16 * OVERAGE + 16 * OVERAGE / 2),
        str(ceil(160_000 / 5000)),
    ],
    "each JSON line is 12 KB": [f"{ceil(18_000 / min(5000, 50_000 // 12))} files"],
    "48 ledger export calls": [f"{(300 + 48 * 5) // 60} minutes"],
    "test of 1,800 ordinary API calls": [f"{1800 // 30} minutes", f"{1800 * 60 // 3000} seconds"],
    "list 90,000 records": [str(90_000 // 200), f"{90_000 // 200 * 60 // 600} seconds"],
    "lists 30,000 records": [str((30_000 / 25 - 30_000 / 200) / 60)],
    "first failed on Monday at 06:00:00": [
        LAST_RETRY.strftime("%A").lower(),
        LAST_RETRY.strftime("%H:%M:%S"),
    ],
    "first failed at 14:00:00": [THIRD_RETRY.strftime("%H:%M:%S")],
    "closed on 3 February 2026": [day(date(2026, 2, 3), 60), day(date(2026, 2, 3), 90)],
    "both disputed on 25 January 2026": [day(date(2026, 1, 25), 14), day(date(2026, 1, 25), 9)],
    "another on 5 September 2025": [day(date(2025, 8, 31), 120), day(date(2025, 9, 5), 180)],
    "API version 2025-09": ["2027-09", "2027-03"],
    "last verified on 12 March 2024": [day(date(2026, 3, 12), 30)],
    "3,650 consecutive days": [
        f"{ceil(3650 / 366)} exports",
        f"{ceil(10 / 3) * 15} minutes",
        "15 minutes",
    ],
    "Pro become cheaper than Starter": [money(PRO / (0.015 - 0.010))],
    "$2,000 invoice": [money(2000 * 0.039 + 0.30 - transfer_fee(2000))],
    "March 0.92%": [f"after {MONTHS[ENTER - 1]}", f"after {MONTHS[LIFT - 1]}"],
    "steady 20,000 API calls": [
        f"day {500_000 * 8 // 10 // 20_000}",
        "$" + money(PRO + extra(600_000, 500_000, OVERAGE)),
    ],
    "exactly 8 events per hour": [str(8 * 70 - 500), "oldest"],
    "mTLS client certificate on 1 January 2026": [
        day(date(2026, 1, 1), 398),
        day(date(2026, 1, 1), 368),
    ],
}


@pytest.fixture(scope="module")
def hard() -> list[BenchmarkItem]:
    items = read_jsonl(BENCHMARK / "queries.jsonl", BenchmarkItem)
    return [i for i in items if i.source == "nexus-hard"]


def test_every_calculated_figure_is_recomputed(hard: list[BenchmarkItem]) -> None:
    reasoning = [i for i in hard if i.kind is QueryKind.REASONING]
    assert len(reasoning) == len(EXPECTED) == 40
    for fragment, facts in EXPECTED.items():
        (item,) = [i for i in reasoning if fragment in i.query]
        assert len(facts) == len(item.required_facts), item.query
        for fact, alternatives in zip(facts, item.required_facts, strict=True):
            assert any(contains_fact(fact, alt) for alt in alternatives), (item.query, fact)
        assert has_required_facts(item.reference_answer, item.required_facts), item.query


def test_hard_questions_never_answer_themselves(hard: list[BenchmarkItem]) -> None:
    for item in hard:
        assert not has_required_facts(item.query, item.required_facts), item.query
        assert not item.is_unanswerable and item.gold_doc_ids
