
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator


default_args = {
    "owner": "hm-recommendation",
    "retries": 1,
    "retry_delay": timedelta(minutes=5)
}


with DAG(
    dag_id="hm_daily_embedding_refresh",
    default_args=default_args,
    description="Daily H&M recommendation embedding refresh",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False
) as dag:

    refresh_embeddings = BashOperator(
        task_id="refresh_item_embeddings",

        bash_command=(
            "cd /path/to/HM_Recommendation && "
            "python -m src.run_week3 export"
        )
    )
