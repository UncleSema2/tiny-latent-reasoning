"""Training utilities for HyLaR supervised cold start."""

from transformers import Trainer


def parameter_groups(model, decay_names, learning_rate, canvas_lr, weight_decay):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = canvas_lr if name.startswith("canvas_compressor.") else learning_rate
        decay = weight_decay if name in decay_names else 0.0
        groups.setdefault((lr, decay), []).append(parameter)
    return [
        {"params": parameters, "lr": lr, "weight_decay": decay}
        for (lr, decay), parameters in groups.items()
    ]


class CanvasTrainer(Trainer):
    def __init__(self, *args, canvas_lr=1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.canvas_lr = canvas_lr

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            model = self.model if model is None else model
            groups = parameter_groups(
                model,
                set(self.get_decay_parameter_names(model)),
                self.args.learning_rate,
                self.canvas_lr,
                self.args.weight_decay,
            )
            optimizer_cls, options = self.get_optimizer_cls_and_kwargs(self.args, model)
            self.optimizer = optimizer_cls(groups, **options)
        return self.optimizer

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        outputs = model(**inputs)
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]
