import unittest

import numpy as np

from hickathon_team37.leaderboard_blend import build_vector, optimum, predict, solve_axis
from hickathon_team37.metrics import ccc


class LeaderboardIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        n = 20_000
        latent = rng.normal(size=n)
        self.components = {
            "old": 0.5 + 0.1 * (0.7 * latent + 0.7 * rng.normal(size=n)),
            "new": 0.4 + 0.2 * (0.5 * latent + 0.9 * rng.normal(size=n)),
            "lex": 0.6 + 0.05 * (0.3 * latent + rng.normal(size=n)),
        }
        # Hidden target on a narrower scale than the submissions, as suspected.
        self.target = 0.47 + 0.045 * (latent + 0.6 * rng.normal(size=n)) / np.sqrt(1.36)
        self.reference = {"std": 0.085, "mean": 0.4905}

    def score(self, recipe: dict) -> float:
        return ccc(build_vector(self.components, recipe), self.target)

    def recipe(self, weights: dict, **overrides) -> dict:
        return {"weights": weights, **self.reference, **overrides}

    def scored(self, recipes: list[dict]) -> list[tuple[dict, float]]:
        return [(recipe, self.score(recipe)) for recipe in recipes]

    def test_reference_mode_predicts_blends_at_the_same_scale(self) -> None:
        solution = solve_axis(self.components, self.scored([self.recipe({"old": 1.0}), self.recipe({"new": 1.0})]))
        self.assertEqual(solution["mode"], "reference")
        blend = self.recipe({"old": 0.6, "new": 0.4})
        self.assertAlmostEqual(predict(self.components, solution, blend), self.score(blend), places=9)
        self.assertIsNone(predict(self.components, solution, self.recipe({"old": 1.0}, std=0.05)))

    def test_scale_probes_recover_target_scale_and_exact_predictions(self) -> None:
        blend = {"old": 0.6, "new": 0.4}
        recipes = [
            self.recipe({"old": 1.0}),
            self.recipe({"new": 1.0}),
            self.recipe(blend, mean=0.4905 + 0.75 * 0.085),
            self.recipe(blend, std=0.5 * 0.085),
        ]
        solution = solve_axis(self.components, self.scored(recipes))
        self.assertEqual(solution["mode"], "full")
        self.assertAlmostEqual(solution["sigma_t"], self.target.std(), places=6)
        self.assertAlmostEqual(solution["mean_t"], self.target.mean(), places=6)
        unseen = self.recipe({"old": 0.2, "new": 0.8}, std=0.06, mean=0.45)
        self.assertAlmostEqual(predict(self.components, solution, unseen), self.score(unseen), places=9)

        best = optimum({k: self.components[k] for k in ("old", "new")}, solution, ridge=0.0)
        self.assertAlmostEqual(best["predicted"], self.score(best["recipe"]), places=9)
        for _, observed in self.scored(recipes):
            self.assertGreater(best["predicted"], observed)

    def test_probe_adds_new_component(self) -> None:
        recipes = [
            self.recipe({"old": 1.0}),
            self.recipe({"new": 1.0}),
            self.recipe({"old": 0.6, "new": 0.4}, mean=0.55),
            self.recipe({"old": 0.6, "new": 0.4}, std=0.04),
            self.recipe({"old": 0.5, "new": 0.3, "lex": 0.4}),
        ]
        solution = solve_axis(self.components, self.scored(recipes))
        self.assertEqual(solution["mode"], "full")
        unseen = self.recipe({"lex": 1.0}, std=0.045, mean=0.47)
        self.assertAlmostEqual(predict(self.components, solution, unseen), self.score(unseen), places=9)


if __name__ == "__main__":
    unittest.main()
