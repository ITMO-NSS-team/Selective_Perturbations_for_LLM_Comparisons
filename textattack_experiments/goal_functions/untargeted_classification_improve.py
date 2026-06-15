"""Goal function: push model prediction toward ground truth (opposite of adversarial).

Used for the 'improve' diagnostic — find perturbations that flip target from wrong
to right. _should_skip (inherited) auto-skips examples that are already correct.
"""
from textattack.goal_functions.classification.classification_goal_function import ClassificationGoalFunction


class UntargetedClassificationImprove(ClassificationGoalFunction):
    def _is_goal_complete(self, model_output, _):
        return model_output.argmax() == self.ground_truth_output

    def _get_score(self, model_output, _):
        return model_output[self.ground_truth_output]
