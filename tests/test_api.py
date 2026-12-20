
from src.week4_api import app
from src.week4_api import RecommendationRequest


def test_api_title():

    assert "H&M" in app.title


def test_request_schema():

    request = RecommendationRequest(
        customer_id="test_customer",
        top_k=10
    )

    assert request.customer_id == "test_customer"
    assert request.top_k == 10


def test_default_top_k():

    request = RecommendationRequest(
        customer_id="test_customer"
    )

    assert request.top_k == 10
