"""Registers scheduled deployments for the two real flows. Demonstrated by
serving them against a Prefect server and checking the UI/API lists the
schedules - this process does not itself keep running in production here
(no always-on server for this project), so treat this as "the schedules are
defined and demonstrably registrable", not "a scheduler is live 24/7".

Usage: python orchestration/deploy.py
"""
from prefect import serve

from flows import continuous_training, data_prep_pipeline

if __name__ == "__main__":
    data_prep_deployment = data_prep_pipeline.to_deployment(
        name="weekly-data-prep",
        cron="0 3 * * 1",  # Monday 03:00
        tags=["mlops"],
    )
    continuous_training_deployment = continuous_training.to_deployment(
        name="daily-continuous-training-check",
        cron="0 6 * * *",  # every day 06:00
        tags=["mlops"],
    )
    serve(data_prep_deployment, continuous_training_deployment)
