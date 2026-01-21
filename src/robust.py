"""Decision policy that degrades gracefully as observation quality drops."""
from .belief import Belief


class RobustPolicy:
    def __init__(self, min_confidence=0.2):
        self.min_confidence = min_confidence

    def act(self, belief: Belief, options):
        """Pick the safest option; fall back to a safe default under high uncertainty."""
        confidence = belief.confidence()
        if confidence < self.min_confidence:
            return options.get("safe_default", "abstain")
        scores = {name: float(np.dot(belief.mean, value)) for name, value in options.items()
                  if name != "safe_default"}
        return max(scores, key=scores.get) if scores else "abstain"
