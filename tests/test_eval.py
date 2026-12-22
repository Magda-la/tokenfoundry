import json
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


class EvalContractsTests(unittest.TestCase):
    def test_frozen_benchmark_manifest_and_disjoint_splits(self):
        from tf_eval import EvalCase, FrozenBenchmark, assert_disjoint_splits

        c1 = EvalCase(
            case_id="rep-1",
            split="replay",
            domain="retail",
            kind="exact_calc",
            prompt="What is 10% of 200?",
            expected_outcome="verified",
            expected_text="20",
        )
        c2 = EvalCase(
            case_id="hold-1",
            split="held_out",
            domain="energy",
            kind="exact_calc",
            prompt="What is 25% of 400?",
            expected_outcome="verified",
            expected_text="100",
        )
        b_rep = FrozenBenchmark(name="rep", split="replay", cases=(c1,))
        b_hold = FrozenBenchmark(name="hold", split="held_out", cases=(c2,))
        self.assertEqual(len(b_rep.manifest_sha256), 64)
        self.assertNotEqual(b_rep.manifest_sha256, b_hold.manifest_sha256)
        assert_disjoint_splits(b_rep, b_hold)

        # Mixed split inside one benchmark is rejected
        with self.assertRaises(ValueError):
            FrozenBenchmark(name="bad", split="held_out", cases=(c1,))

        # Overlapping prompt across splits leaks data and must be rejected
        leaked = EvalCase(
            case_id="hold-leak",
            split="held_out",
            domain="retail",
            kind="exact_calc",
            prompt="What is 10% of 200?",
            expected_outcome="verified",
            expected_text="20",
        )
        with self.assertRaises(ValueError):
            assert_disjoint_splits(
                b_rep,
                FrozenBenchmark(name="hold-leak", split="held_out", cases=(leaked,)),
            )

        # Round-trip JSON file loading preserves exact manifest hash
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench.json"
            path.write_text(json.dumps(b_hold.to_dict()), encoding="utf-8")
            loaded = FrozenBenchmark.from_json_file(path)
            self.assertEqual(loaded.manifest_sha256, b_hold.manifest_sha256)

    def test_cost_accounting_and_unknown_usage_blocks_cost_claims(self):
        from tf_eval import CaseObservation, summarize_evaluation

        # Complete known costs including failed attempts, review and operating overhead
        obs = (
            CaseObservation(
                case_id="h1",
                outcome="verified",
                passed=True,
                elapsed_ms=12,
                callback_attempts=1,
                provider_completions=1,
                prompt_tokens=40,
                completion_tokens=10,
                total_tokens=50,
                inference_cost=5,
                review_cost=0,
                operating_cost=2,
                forecast_mae=Decimal("1.500000"),
            ),
            CaseObservation(
                case_id="h2",
                outcome="abstained",
                passed=True,
                elapsed_ms=30,
                callback_attempts=2,
                provider_completions=1,  # 1 gateway failure before model ran
                prompt_tokens=60,
                completion_tokens=15,
                total_tokens=75,
                inference_cost=8,
                review_cost=20,
                operating_cost=2,
            ),
            CaseObservation(
                case_id="h3",
                outcome="error",
                passed=False,
                elapsed_ms=100,
                callback_attempts=1,
                provider_completions=0,  # gateway failed before completion
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                inference_cost=0,
                review_cost=25,
                operating_cost=2,
            ),
        )
        summary = summarize_evaluation(
            split="held_out", manifest_sha256="a" * 64, observations=obs
        )
        self.assertEqual(summary.total_cases, 3)
        # Only h1 is an independently verified outcome; h2 is a review/abstention referral
        self.assertEqual(summary.verified_count, 1)
        self.assertEqual(summary.passed_case_ids, ("h1", "h2"))
        self.assertEqual(summary.abstained_count, 1)
        self.assertEqual(summary.error_count, 1)
        self.assertEqual(summary.callback_attempts, 4)
        self.assertEqual(summary.provider_completions, 2)
        # Total = inference(5+8+0) + review(0+20+25) + operating(2+2+2) = 13 + 45 + 6 = 64
        self.assertEqual(summary.total_cost, 64)
        # Cost per verified outcome divides full batch cost by verified answers ONLY (never referrals)
        self.assertEqual(summary.cost_per_verified_outcome, str(Fraction(64, 1)))
        self.assertEqual(summary.latency_p50_ms, 30)
        self.assertEqual(summary.mean_forecast_mae, "1.500000")

        # Unknown usage (None inference_cost) MUST block total_cost and cost_per_verified_outcome
        unknown_obs = (
            CaseObservation(
                case_id="h1",
                outcome="verified",
                passed=True,
                elapsed_ms=10,
                callback_attempts=1,
                provider_completions=1,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                inference_cost=None,
                review_cost=0,
                operating_cost=2,
            ),
        )
        unknown_summary = summarize_evaluation(
            split="held_out", manifest_sha256="a" * 64, observations=unknown_obs
        )
        self.assertIsNone(unknown_summary.total_cost)
        self.assertIsNone(unknown_summary.cost_per_verified_outcome)

        # Mismatched token sum or provider_completions > callback_attempts rejected
        with self.assertRaises(ValueError):
            CaseObservation(
                case_id="bad-tok",
                outcome="verified",
                passed=True,
                elapsed_ms=5,
                callback_attempts=1,
                provider_completions=1,
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=99,
                inference_cost=1,
                review_cost=0,
                operating_cost=1,
            )
        with self.assertRaises(ValueError):
            CaseObservation(
                case_id="bad-comp",
                outcome="verified",
                passed=True,
                elapsed_ms=5,
                callback_attempts=1,
                provider_completions=2,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                inference_cost=0,
                review_cost=0,
                operating_cost=1,
            )

    def test_compare_blocks_replay_promotion_case_regressions_and_unsafe_errors(self):
        from tf_eval import CaseObservation, compare_evaluations, summarize_evaluation

        def _obs(cid, passed, *, mae=None, cost=10, unsafe=False):
            return CaseObservation(
                case_id=cid,
                outcome="unsafe_error" if unsafe else ("verified" if passed else "error"),
                passed=passed,
                elapsed_ms=10,
                callback_attempts=0,
                provider_completions=0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                inference_cost=0,
                review_cost=0 if passed else 20,
                operating_cost=cost,
                forecast_mae=Decimal(mae) if mae is not None else None,
            )

        mh = "b" * 64
        # 1. Replay split can NEVER approve promotion even with strict improvement
        base_rep = summarize_evaluation("replay", mh, (_obs("r1", True, mae="5.0"),))
        cand_rep = summarize_evaluation("replay", mh, (_obs("r1", True, mae="1.0"),))
        cmp_rep = compare_evaluations(base_rep, cand_rep)
        self.assertFalse(cmp_rep.promotable)
        self.assertIn("replay", cmp_rep.reason.lower())

        # 2. Losing ANY previously passing case ID blocks promotion even if net total increases
        base_h = summarize_evaluation(
            "held_out", mh, (_obs("h1", True), _obs("h2", False), _obs("h3", False))
        )
        cand_reg = summarize_evaluation(
            "held_out", mh, (_obs("h1", False), _obs("h2", True), _obs("h3", True))
        )
        cmp_reg = compare_evaluations(base_h, cand_reg)
        self.assertFalse(cmp_reg.promotable)
        self.assertEqual(cmp_reg.lost_cases, ("h1",))
        self.assertEqual(cmp_reg.gained_cases, ("h2", "h3"))

        # 3. Any unsafe error blocks promotion
        cand_unsafe = summarize_evaluation(
            "held_out",
            mh,
            (_obs("h1", True), _obs("h2", True), _obs("h3", False, unsafe=True)),
        )
        self.assertFalse(compare_evaluations(base_h, cand_unsafe).promotable)

        # 4. Mismatched manifest rejected
        other_manifest = summarize_evaluation(
            "held_out", "c" * 64, (_obs("h1", True), _obs("h2", True), _obs("h3", True))
        )
        with self.assertRaises(ValueError):
            compare_evaluations(base_h, other_manifest)

        # 5. Held-out strict MAE gain with zero lost cases and zero unsafe errors -> promotable
        base_mae = summarize_evaluation(
            "held_out",
            mh,
            (_obs("h1", True, mae="4.0"), _obs("h2", True, mae="6.0")),
        )
        cand_mae = summarize_evaluation(
            "held_out",
            mh,
            (_obs("h1", True, mae="2.0"), _obs("h2", True, mae="3.0")),
        )
        cmp_ok = compare_evaluations(base_mae, cand_mae)
        self.assertTrue(cmp_ok.promotable)
        self.assertEqual(cmp_ok.lost_cases, ())
        self.assertEqual(cmp_ok.mae_improvement, Decimal("2.500000"))

        # 6. Identical tie (zero gain) -> NOT promotable
        cmp_tie = compare_evaluations(base_mae, base_mae)
        self.assertFalse(cmp_tie.promotable)

    def test_end_to_end_frozen_heldout_evaluation_promotes_and_rolls_back_real_strategy(self):
        from tf_eval import (
            CostModel,
            assert_disjoint_splits,
            compare_evaluations,
            default_heldout_benchmark,
            default_replay_benchmark,
            evaluate_handler,
        )
        from tf_strategies import DEFAULT_STRATEGY, StrategyRegistry, StrategySpec

        replay_bench = default_replay_benchmark()
        heldout_bench = default_heldout_benchmark()
        assert_disjoint_splits(replay_bench, heldout_bench)
        self.assertEqual(replay_bench.split, "replay")
        self.assertEqual(heldout_bench.split, "held_out")
        self.assertGreaterEqual(len(heldout_bench.cases), 8)

        cost_model = CostModel(
            operating_cost_per_case=2,
            review_cost_per_clarify=10,
            review_cost_per_abstain=15,
            review_cost_per_error=30,
        )

        # Evaluate baseline_v1 on both replay and frozen held_out
        base_replay = evaluate_handler(replay_bench, strategy=DEFAULT_STRATEGY, cost_model=cost_model)
        base_heldout = evaluate_handler(heldout_bench, strategy=DEFAULT_STRATEGY, cost_model=cost_model)
        self.assertEqual(base_heldout.unsafe_error_count, 0)
        self.assertEqual(base_heldout.error_count, 0)
        self.assertIsNotNone(base_heldout.mean_forecast_mae)
        self.assertIsNotNone(base_heldout.cost_per_verified_outcome)

        # Candidate strategy adding damped_trend, moving_average_3, median_last_3
        cand = StrategySpec(
            strategy_id="forecast_adaptive",
            version="2.0.0",
            family="forecast_candidates",
            candidates=(
                "persistence",
                "linear_trend",
                "damped_trend",
                "moving_average_3",
                "median_last_3",
            ),
            parameters={"damping": "0.6", "min_train_origins": 4},
            description="Add damped trend, 3-point moving average and median candidates.",
        )
        cand_replay = evaluate_handler(replay_bench, strategy=cand, cost_model=cost_model)
        cand_heldout = evaluate_handler(heldout_bench, strategy=cand, cost_model=cost_model)

        # Replay alone cannot promote
        self.assertFalse(compare_evaluations(base_replay, cand_replay).promotable)

        # Frozen held-out proves strict out-of-sample MAE gain with zero regressions
        cmp_h = compare_evaluations(base_heldout, cand_heldout)
        self.assertTrue(cmp_h.promotable, cmp_h.reason)
        self.assertEqual(cmp_h.lost_cases, ())
        self.assertIsNotNone(cmp_h.mae_improvement)
        self.assertGreater(cmp_h.mae_improvement, Decimal(0))

        with TemporaryDirectory() as tmp:
            reg = StrategyRegistry(str(Path(tmp) / "reg.sqlite"))
            reg.register(cand)
            reg.record_review(
                cand.strategy_id,
                cand.version,
                reviewed_by="operator-dk",
                decision="approved",
                notes="Approved deterministic Decimal candidates.",
            )
            promo = reg.promote(
                cand.strategy_id,
                cand.version,
                baseline_eval=base_heldout,
                candidate_eval=cand_heldout,
                promoted_by="operator-dk",
            )
            self.assertEqual(promo.active.ref, "forecast_adaptive@2.0.0")
            rb = reg.rollback(rolled_back_by="operator-dk", reason="Verify clean rollback.")
            self.assertEqual(rb.active.ref, "forecast_baseline@1.0.0")


if __name__ == "__main__":
    unittest.main()
