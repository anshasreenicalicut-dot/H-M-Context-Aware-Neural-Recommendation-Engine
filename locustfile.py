
from locust import HttpUser, task, between
import os


CUSTOMER_ID = os.getenv(
    "LOCUST_CUSTOMER_ID",
    "YOUR_REAL_CUSTOMER_ID"
)


class RecommendationUser(HttpUser):

    wait_time = between(1, 3)

    @task
    def recommendation_request(self):

        self.client.post(
            "/recommend",
            json={
                "customer_id": CUSTOMER_ID,
                "top_k": 10
            }
        )
