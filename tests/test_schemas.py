import pytest

from pydantic import ValidationError
from api.schemas import CustomerFeatures


def test_valid_customer(valid_customer):
    customer = CustomerFeatures(**valid_customer)

    assert customer.model_dump() == valid_customer


@pytest.mark.parametrize("field, value", [
    ("tenure", -1),
    ("MonthlyCharges", -10.0),
    ("TotalCharges", -100.0),
    ("SeniorCitizen", 2),
    ("gender", "Unknown"),
    ("Contract", "Invalid contract"),
    ("InternetService", "Unknown")
])
def test_invalid_customer(valid_customer, field, value):
    valid_customer[field] = value

    with pytest.raises(ValidationError):
        CustomerFeatures(**valid_customer)