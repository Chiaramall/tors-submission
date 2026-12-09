# pylint: disable=arguments-differ, unused-argument
from typing import Any, Set

import torch
from torch import Tensor
from warprec.evaluation.metrics.base_metric import TopKMetric
from warprec.utils.enums import MetricBlock
from warprec.utils.registry import metric_registry


@metric_registry.register("UserCoverage")
class UserCoverage(TopKMetric):
    """The UserCoverage@k metric counts the number of users
       that received at least one recommendation.

    Attributes:
        users (Tensor): The number of users evaluated.

    Args:
        k (int): The cutoff.
        *args (Any): The argument list.
        dist_sync_on_step (bool): Torchmetrics parameter.
        **kwargs (Any): The keyword argument dictionary.
    """

    _REQUIRED_COMPONENTS: Set[MetricBlock] = {
        MetricBlock.BINARY_RELEVANCE,
        MetricBlock.VALID_USERS,
    }

    users: Tensor

    def __init__(
        self, k: int, *args: Any, dist_sync_on_step: bool = False, **kwargs: Any
    ):
        super().__init__(k, dist_sync_on_step)
        self.add_state("users", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, **kwargs: Any):
        """Updates the metric state with the new batch of predictions."""
        
        device = preds.device

        # 2. Move the metric state to the correct device
        self.users = self.users.to(device)

        # 3. Get the tensors from the arguments and move them to the correct device
        target: Tensor = kwargs.get("binary_relevance", torch.zeros_like(preds)).to(device)
        users = kwargs.get("valid_users", self.valid_users(target))

        # Handle the case where 'users' is not a tensor
        if not isinstance(users, torch.Tensor):
            users = torch.tensor(users, device=device, dtype=torch.float)
        else:
            users = users.to(device)

        # 4. Update the state (both tensors are on the same device)
        self.users += users

    def compute(self):
        """Computes the final metric value."""
        user_coverage = int(self.users.item())
        return {self.name: user_coverage}
