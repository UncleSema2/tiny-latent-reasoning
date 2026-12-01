"""BF16 AdamW with compensated updates for the HyLaR RL recipe."""

import torch


class CompensatedAdamW(torch.optim.Optimizer):
    """AdamW with BF16 moments and a BF16 Kahan compensation buffer.

    This matches the optimizer settings in the released HyLaR RL recipe.
    """

    def __init__(
        self, params, lr=1e-6, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ):
        if (
            lr < 0
            or eps < 0
            or weight_decay < 0
            or any(not 0 <= beta < 1 for beta in betas)
        ):
            raise ValueError("Invalid AdamW hyperparameters")
        super().__init__(
            params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        )

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for state in self.state.values():
            for name in ("exp_avg", "exp_avg_sq", "compensation"):
                if name in state:
                    state[name] = state[name].to(dtype=torch.bfloat16)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError(
                        "CompensatedAdamW does not support sparse gradients"
                    )
                state = self.state[parameter]
                if not state:
                    state["step"] = torch.tensor(0.0)
                    state["exp_avg"] = torch.zeros_like(parameter, dtype=torch.bfloat16)
                    state["exp_avg_sq"] = torch.zeros_like(
                        parameter, dtype=torch.bfloat16
                    )
                    state["compensation"] = torch.zeros_like(
                        parameter, dtype=torch.bfloat16
                    )
                state["step"] += 1
                step = state["step"]
                average, variance, compensation = (
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    state["compensation"],
                )
                if group["weight_decay"]:
                    parameter.mul_(1 - group["lr"] * group["weight_decay"])
                average.mul_(beta1).add_(gradient, alpha=1 - beta1)
                variance.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                step_size = group["lr"] / (1 - beta1**step)
                denominator = (variance.sqrt() / (1 - beta2**step).sqrt()).add_(
                    group["eps"]
                )
                compensation.addcdiv_(average, denominator, value=-step_size)
                previous = parameter.detach().clone()
                parameter.add_(compensation)
                compensation.add_(previous.sub_(parameter))
        return loss
