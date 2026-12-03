"""Shared test data: a short SYNTHETIC policy written for these tests (not any insurer's wording)."""
import pytest

POLICY = {
    "D1-p2-1": {"clause": "2.1", "text": "2.1 Sum Insured: Rs. 5,00,000 per policy year."},
    "D1-p3-1": {"clause": "4.2", "text": "4.2 Co-payment. Plan A (age 18 to 45): a co-payment of 10% of the "
                                       "admissible claim applies to every claim."},
    "D1-p3-2": {"clause": "4.3", "text": "4.3 Plan B (age 61 and above): a co-payment of 20% of the admissible "
                                       "claim applies to every claim."},
    "D1-p4-1": {"clause": "5.1", "text": "5.1 Room rent is payable up to 1% of the Sum Insured per day."},
    "D1-p5-1": {"clause": "6.2", "text": "6.2 Expenses for cataract are not covered during the first two (2) "
                                       "years of the policy. Initial waiting period: thirty days."},
    "D1-p5-2": {"text": "The waiting period does not apply to accidents."},       # a passage with no clause
}


@pytest.fixture
def policy():
    return {k: dict(v) for k, v in POLICY.items()}
