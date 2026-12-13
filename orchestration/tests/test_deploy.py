import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from orchestration import deploy


def test_build_deployments_returns_the_two_expected_deployments():
    data_prep_deployment, continuous_training_deployment = deploy.build_deployments()

    assert data_prep_deployment.name == "weekly-data-prep"
    assert data_prep_deployment.schedules[0].schedule.cron == "0 3 * * 1"
    assert "mlops" in data_prep_deployment.tags

    assert continuous_training_deployment.name == "daily-continuous-training-check"
    assert continuous_training_deployment.schedules[0].schedule.cron == "0 6 * * *"
    assert "mlops" in continuous_training_deployment.tags
