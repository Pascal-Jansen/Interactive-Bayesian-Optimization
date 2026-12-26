# goal_weights.py: optimize a weighted goal over several objectives that may change during a study.
#
# Used by mobo.py when init.config.goalWeighting is true. Every design is rated on every objective
# and each objective keeps its own model, so earlier ratings stay valid when the goal changes: only
# the weights of the models' predictions change. The client changes the goal with
#   {"type": "goal", "weights": {"<objective key>": number, ...}}
# A new goal applies from the next suggestion that starts after the message was read.
#
# Weights act on the normalized [-1, 1] maximize scale of the objectives: a weight is the value of an
# objective's whole range (low to high), relative to the other objectives. They are scaled to sum to 1.
#
# Standard library only at import, so the module loads in the stub-only CI environment.

import math

CONFIG_KEY = "goalWeighting"
LOG_FILENAME = "GoalWeightsPerEvaluation.csv"
SUPPORT = "goal"  # announced with every design, like person_choice.SUPPORTS


def normalize_weights(weights, names):
    """Weights as a list in the order of ``names``, scaled to sum to 1 (ValueError if unusable)."""
    if not isinstance(weights, dict) or set(weights) != set(names):
        raise ValueError(f"The goal needs one weight for each objective {list(names)}, got {weights!r}.")
    values = []
    for name in names:
        value = weights[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"The goal weight of '{name}' must be a finite number >= 0, got {value!r}.")
        values.append(float(value))
    total = sum(values)
    if not 0 < total < math.inf:
        raise ValueError(f"The goal weights must have a finite sum above 0, got {weights!r}.")
    return [value / total for value in values]


class Goal:
    """The current goal: ``weights`` (sum 1), in the order of the objectives."""

    def __init__(self, objectives, names):
        self.names = list(names)
        self.weights = normalize_weights(
            {name: objective.get("weight", 1.0) for name, objective in zip(self.names, objectives)}, self.names)

    def handle_message(self, msg):
        """Take the weights of a ``goal`` message; other messages are ignored."""
        if msg.get("type") == "goal":
            self.weights = normalize_weights(msg.get("weights"), self.names)
            print("Goal changed:", dict(zip(self.names, self.weights)), flush=True)

    def acquisition(self, names, model, sampler, X_baseline, constraints=None):
        """qLogNEI of the weighted sum; ``names`` is a bo_library namespace.

        ``constraints`` are those of person_choice.acquisition_options(). They read model outputs after
        the objectives (limited outcomes, acceptance), which have weight 0 in the sum.
        """
        import torch

        weights = torch.zeros(model.num_outputs, dtype=torch.double)
        weights[:len(self.weights)] = torch.tensor(self.weights, dtype=torch.double)
        return names.qLogNoisyExpectedImprovement(
            model=model, X_baseline=X_baseline, sampler=sampler, prune_baseline=True,
            objective=names.LinearMCObjective(weights), constraints=constraints,
        )

    def best_flags(self, values, allowed):
        """'TRUE' for the first ``allowed`` row with the highest weighted sum, 'FALSE' for the others.

        ``values`` is a numpy matrix whose first columns are the normalized objectives.
        """
        scores = (values[:, :len(self.weights)] @ self.weights).tolist()
        best = max((i for i, ok in enumerate(allowed) if ok), key=scores.__getitem__, default=None)
        return ["TRUE" if i == best else "FALSE" for i in range(len(scores))]
