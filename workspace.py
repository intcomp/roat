from contextvars import ContextVar

from oat.env_runner.libero_runner import LiberoRunner
from oat.workspace.train_policy import TrainPolicyWorkspace


_training_workspace = ContextVar("training_workspace")


class TrainPairedPolicyWorkspace(TrainPolicyWorkspace):
    def run(self):
        token = _training_workspace.set(self)
        try:
            return super().run()
        finally:
            _training_workspace.reset(token)


class TrainingLiberoRunner(LiberoRunner):
    """Use the reference run's rollout start while reusing OAT's training loop."""

    def run(self, policy, **kwargs):
        if _training_workspace.get().epoch < 49:
            return {}
        return super().run(policy, **kwargs)
