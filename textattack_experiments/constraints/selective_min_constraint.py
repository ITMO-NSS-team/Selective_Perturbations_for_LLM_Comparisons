from textattack.constraints import Constraint
import torch


class SelectivityMin(Constraint):
    """
    Selectivity constraint for targeted attacks.

    Allows a candidate substitution only if ALL reference models predict
    the SAME letter on the perturbed text as they did on the original.
    Target model direction is handled by the goal function, which drives the
    search toward making the target wrong. Together: the adversarial example
    fools the target but leaves references unchanged.

    We use per-reference original prediction (cached per question) rather
    than the ground-truth label, because TextAttack doesn't expose the GT
    label in AttackedText.attack_attrs at constraint-check time.

    max_ref_calls: per-question hard cap on reference model calls. When the
    limit is reached the constraint returns False on all further candidates,
    so the search stops accepting new changes and the final perturbation is
    the last selective-safe candidate found within budget.
    """

    def __init__(self, target_model, models, compare_against_original=True, max_ref_calls: int = 250):
        super().__init__(compare_against_original=compare_against_original)
        self.models = models
        self.max_ref_calls = max_ref_calls
        self._ref_calls = 0
        self._last_original = None
        self._orig_preds: list[int] = []

    def _predict(self, model, text: str) -> int:
        probs = torch.tensor(model([text]))
        return int(probs[0].argmax())

    def _check_constraint(self, transformed_text, original_text):
        if original_text is not self._last_original:
            self._ref_calls = 0
            self._last_original = original_text
            self._orig_preds = []
            for model in self.models:
                self._ref_calls += 1
                self._orig_preds.append(self._predict(model, original_text.text))
            print(f"[SelectivityMin] new question, orig preds={self._orig_preds}")

        if self._ref_calls >= self.max_ref_calls:
            print(f"[SelectivityMin] REJECT (budget exhausted, ref_calls={self._ref_calls})")
            return False

        for model, orig_pred in zip(self.models, self._orig_preds):
            self._ref_calls += 1
            new_pred = self._predict(model, transformed_text.text)
            if new_pred != orig_pred:
                print(f"[SelectivityMin] REJECT: {model.model} flipped ({orig_pred}->{new_pred})")
                return False

        print(f"[SelectivityMin] PASS: all refs stable (ref_calls={self._ref_calls})")
        return True
