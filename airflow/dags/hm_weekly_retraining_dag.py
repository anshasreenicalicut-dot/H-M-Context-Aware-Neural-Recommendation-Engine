
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator


default_args = {
    "owner": "hm-recommendation",
    "retries": 1,
    "retry_delay": timedelta(minutes=10)
}


with DAG(
    dag_id="hm_weekly_model_retraining",
    default_args=default_args,
    description="Weekly H&M Two-Tower model retraining",
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False
) as dag:

    train_model = BashOperator(
        task_id="train_two_tower_model",

        bash_command=(
            "cd /path/to/HM_Recommendation && "
            "python -m src.run_week2"
        )
    )

    refresh_index = BashOperator(
        task_id="refresh_item_embeddings",

        bash_command=(
            "cd /path/to/HM_Recommendation && "
            "python -m src.run_week3 export"
        )
    )

    train_model >> refresh_index
