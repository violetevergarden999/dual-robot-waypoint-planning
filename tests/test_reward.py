import unittest

from waypoint_rl.domain import FailureReason
from waypoint_rl.reward import EpisodeMetrics, calculate_terminal_reward


class RewardTests(unittest.TestCase):
    def _failed_metrics(self, reason: FailureReason) -> EpisodeMetrics:
        return EpisodeMetrics(
            target_count=2,
            total_target_count=7,
            completed=False,
            timed_out=False,
            normalized_time=0.2,
            normalized_length=0.3,
            normalized_clearance_penalty=0.4,
            normalized_smoothness=0.1,
            failure_reason=reason,
        )

    def test_all_failure_reasons_use_identical_reward(self) -> None:
        rewards = {
            calculate_terminal_reward(self._failed_metrics(reason))
            for reason in FailureReason
        }
        self.assertEqual(len(rewards), 1)

    def test_completion_is_better_than_partial_timeout(self) -> None:
        completed = EpisodeMetrics(7, 7, True, False, 0.5, 0.4, 0.1, 0.1)
        timeout = EpisodeMetrics(6, 7, False, True, 1.0, 0.4, 0.1, 0.1)
        self.assertGreater(
            calculate_terminal_reward(completed),
            calculate_terminal_reward(timeout),
        )


if __name__ == "__main__":
    unittest.main()

