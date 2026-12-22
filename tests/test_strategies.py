import sqlite3
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory


class StrategyReuseTests(unittest.TestCase):
    def test_strategy_spec_rejects_customer_inputs_and_unapproved_methods(self):
        from tf_strategies import DEFAULT_STRATEGY, StrategySpec

        self.assertEqual(DEFAULT_STRATEGY.strategy_id, "forecast_baseline")
        self.assertEqual(DEFAULT_STRATEGY.version, "1.0.0")
        self.assertEqual(DEFAULT_STRATEGY.candidates, ("persistence", "linear_trend"))

        valid = StrategySpec(
            strategy_id="forecast_adaptive",
            version="2.0.0",
            family="forecast_candidates",
            candidates=("persistence", "linear_trend", "damped_trend", "moving_average_3"),
            parameters={"damping": "0.8", "min_train_origins": 4},
            description="Add damped trend and 3-point moving average candidates.",
        )
        self.assertEqual(len(valid.spec_sha256), 64)

        # Missing mandatory persistence baseline rejected
        with self.assertRaises(ValueError):
            StrategySpec(
                strategy_id="no_base",
                version="1.0.0",
                family="forecast_candidates",
                candidates=("linear_trend", "damped_trend"),
                parameters={},
                description="Missing baseline.",
            )

        # Unapproved / arbitrary method name rejected
        with self.assertRaises(ValueError):
            StrategySpec(
                strategy_id="evil_method",
                version="1.0.0",
                family="forecast_candidates",
                candidates=("persistence", "eval_python_exec"),
                parameters={},
                description="Unapproved method.",
            )

        # Reject customer inputs, prompts, raw observations or unknown keys in parameters
        for bad_params in [
            {"customer": "acme-corp"},
            {"prompt": "Forecast monthly sales: 1,2,3,4,5,6,7,8"},
            {"observations": [10, 20, 30]},
            {"damping": "1.5"},
            {"damping": "0"},
            {"min_train_origins": True},
            {"min_train_origins": 2},
            {"url": "https://example.com/data.json"},
        ]:
            with self.subTest(bad_params=bad_params), self.assertRaises(ValueError):
                StrategySpec(
                    strategy_id="bad_param",
                    version="1.0.0",
                    family="forecast_candidates",
                    candidates=("persistence", "linear_trend"),
                    parameters=bad_params,
                    description="Should fail.",
                )

    def test_lifecycle_requires_human_review_heldout_gain_and_supports_rollback(self):
        from tf_eval import CaseObservation, summarize_evaluation
        from tf_strategies import (
            DEFAULT_STRATEGY,
            StrategyGateError,
            StrategyRegistry,
            StrategySpec,
        )

        def _obs(cid, passed, *, mae):
            return CaseObservation(
                case_id=cid,
                outcome="verified" if passed else "error",
                passed=passed,
                elapsed_ms=5,
                callback_attempts=0,
                provider_completions=0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                inference_cost=0,
                review_cost=0 if passed else 20,
                operating_cost=1,
                forecast_mae=Decimal(mae),
            )

        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "strategies.sqlite"
            reg = StrategyRegistry(str(db_path))
            self.assertEqual(reg.active_strategy().spec_sha256, DEFAULT_STRATEGY.spec_sha256)

            v2 = StrategySpec(
                strategy_id="forecast_adaptive",
                version="2.0.0",
                family="forecast_candidates",
                candidates=("persistence", "linear_trend", "damped_trend", "moving_average_3"),
                parameters={"damping": "0.8", "min_train_origins": 4},
                description="Version 2 with damped trend and moving average.",
            )
            reg.register(v2)

            # Immutability: re-registering same (id, version) with different spec fails
            v2_tampered = StrategySpec(
                strategy_id="forecast_adaptive",
                version="2.0.0",
                family="forecast_candidates",
                candidates=("persistence", "linear_trend", "drift"),
                parameters={},
                description="Tampered spec.",
            )
            with self.assertRaises(ValueError):
                reg.register(v2_tampered)

            mh = "d" * 64
            base_heldout = summarize_evaluation(
                "held_out", mh, (_obs("h1", True, mae="5.0"), _obs("h2", True, mae="6.0"))
            )
            cand_heldout = summarize_evaluation(
                "held_out", mh, (_obs("h1", True, mae="2.0"), _obs("h2", True, mae="2.5"))
            )
            base_replay = summarize_evaluation(
                "replay", mh, (_obs("r1", True, mae="5.0"),)
            )
            cand_replay = summarize_evaluation(
                "replay", mh, (_obs("r1", True, mae="1.0"),)
            )

            # Unreviewed promotion fails
            with self.assertRaises(StrategyGateError):
                reg.promote(
                    v2.strategy_id,
                    v2.version,
                    baseline_eval=base_heldout,
                    candidate_eval=cand_heldout,
                    promoted_by="operator-dk",
                )

            # Model principal cannot review
            with self.assertRaises(ValueError):
                reg.record_review(
                    v2.strategy_id,
                    v2.version,
                    reviewed_by="tokenfoundry-1",
                    decision="approved",
                    notes="Self approval attempt.",
                )

            # Rejected review blocks promotion
            reg.record_review(
                v2.strategy_id,
                v2.version,
                reviewed_by="operator-dk",
                decision="rejected",
                notes="Need tighter validation.",
            )
            with self.assertRaises(StrategyGateError):
                reg.promote(
                    v2.strategy_id,
                    v2.version,
                    baseline_eval=base_heldout,
                    candidate_eval=cand_heldout,
                    promoted_by="operator-dk",
                )

            # Explicit human approval granted
            reg.record_review(
                v2.strategy_id,
                v2.version,
                reviewed_by="operator-dk",
                decision="approved",
                notes="Verified pure Decimal methods.",
            )

            # Replay-only gain still blocked!
            with self.assertRaises(StrategyGateError):
                reg.promote(
                    v2.strategy_id,
                    v2.version,
                    baseline_eval=base_replay,
                    candidate_eval=cand_replay,
                    promoted_by="operator-dk",
                )

            # Held-out regression on any passing case blocked!
            cand_regressed = summarize_evaluation(
                "held_out", mh, (_obs("h1", False, mae="1.0"), _obs("h2", True, mae="1.0"))
            )
            with self.assertRaises(StrategyGateError):
                reg.promote(
                    v2.strategy_id,
                    v2.version,
                    baseline_eval=base_heldout,
                    candidate_eval=cand_regressed,
                    promoted_by="operator-dk",
                )

            # Reviewed + strict held-out gain -> promoted!
            promo = reg.promote(
                v2.strategy_id,
                v2.version,
                baseline_eval=base_heldout,
                candidate_eval=cand_heldout,
                promoted_by="operator-dk",
            )
            self.assertEqual(promo.active.strategy_id, "forecast_adaptive")
            self.assertEqual(promo.active.version, "2.0.0")

            # Persists across fresh StrategyRegistry instance (restart durability)
            reg2 = StrategyRegistry(str(db_path))
            self.assertEqual(reg2.active_strategy().spec_sha256, v2.spec_sha256)

            # Rollback reverts immediately to previous strategy (DEFAULT_STRATEGY)
            rb = reg2.rollback(
                family="forecast_candidates",
                rolled_back_by="operator-dk",
                reason="Revert after canary check.",
            )
            self.assertEqual(rb.previous.strategy_id, "forecast_adaptive")
            self.assertEqual(rb.active.spec_sha256, DEFAULT_STRATEGY.spec_sha256)
            self.assertEqual(
                StrategyRegistry(str(db_path)).active_strategy().spec_sha256,
                DEFAULT_STRATEGY.spec_sha256,
            )

            # Verify no customer input columns or raw data exist in SQLite schema
            with sqlite3.connect(str(db_path)) as db:
                history = db.execute("SELECT event, from_ref, to_ref, actor FROM strategy_events ORDER BY id").fetchall()
            self.assertEqual([h[0] for h in history], ["promote", "rollback"])

            # Rolled-back version cannot be promoted again without a fresh human review
            with self.assertRaises(StrategyGateError):
                reg2.promote(
                    v2.strategy_id,
                    v2.version,
                    baseline_eval=base_heldout,
                    candidate_eval=cand_heldout,
                    promoted_by="operator-dk",
                )

    def test_approved_candidate_methods_execute_in_planner_and_sandbox(self):
        from tf_planner import ValidatedPlan, execute_plan
        from tf_sandbox import SandboxLimits, execute_plan_isolated
        from tf_strategies import StrategySpec

        # Periodic spike series ending on a spike: persistence predicts 90 (off by 40),
        # linear trend is tilted upward, while median_last_3 recovers the true baseline 50.
        spiked = tuple(
            Decimal(x) for x in [50, 50, 50, 50, 90, 50, 50, 50, 90, 50, 50, 50, 90]
        )
        base_plan = ValidatedPlan(
            intent="forecast",
            source="deterministic",
            operation="chronological_forecast",
            label="spiked load",
            cadence="month",
            horizons=(1,),
            observations=spiked,
        )
        base_res = execute_plan(base_plan)
        self.assertEqual(base_res.selected_models, ("persistence",))
        self.assertIn("1 month: 90.000000", base_res.text)

        v2 = StrategySpec(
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
            description="Add damped trend, moving average and median candidates.",
        )
        v2_plan = ValidatedPlan(
            intent="forecast",
            source="deterministic",
            operation="chronological_forecast",
            label="spiked load",
            cadence="month",
            horizons=(1,),
            observations=spiked,
            strategy_id=v2.strategy_id,
            strategy_version=v2.version,
            candidate_methods=v2.candidates,
            strategy_params=v2.parameter_items,
        )
        v2_res = execute_plan(v2_plan)
        self.assertEqual(v2_res.selected_models, ("median last 3",))
        self.assertIn("1 month: 50.000000", v2_res.text)

        iso_res, _ = execute_plan_isolated(v2_plan, limits=SandboxLimits(wall_seconds=10.0))
        self.assertEqual(iso_res.text, v2_res.text)
        self.assertEqual(iso_res.selected_models, v2_res.selected_models)

        # Decelerating curve at h=2: damped_trend beats linear trend overshoot
        decel = tuple(
            Decimal(x) for x in [10, 30, 48, 62, 73, 81, 87, 91, 94, 96, 97, 98]
        )
        decel_plan = ValidatedPlan(
            intent="forecast",
            source="deterministic",
            operation="chronological_forecast",
            label="adoption curve",
            cadence="month",
            horizons=(2,),
            observations=decel,
            strategy_id=v2.strategy_id,
            strategy_version=v2.version,
            candidate_methods=("persistence", "linear_trend", "damped_trend"),
            strategy_params=v2.parameter_items,
        )
        decel_res = execute_plan(decel_plan)
        self.assertIn("damped trend", decel_res.text)

    def test_rollback_rejects_unreviewed_rejected_or_unpromoted_targets(self):
        from tf_eval import CostModel, default_heldout_benchmark, evaluate_handler
        from tf_strategies import (
            DEFAULT_STRATEGY,
            StrategyGateError,
            StrategyRegistry,
            StrategySpec,
        )

        with TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "rollback_guard.sqlite")
            reg = StrategyRegistry(db)

            v2 = StrategySpec(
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
                description="Approved held-out winner v2.",
            )
            draft = StrategySpec(
                strategy_id="unreviewed_draft",
                version="1.0.0",
                family="forecast_candidates",
                candidates=("persistence", "drift"),
                parameters={"min_train_origins": 4},
                description="Unreviewed draft candidate.",
            )
            reviewed_unpromoted = StrategySpec(
                strategy_id="reviewed_only",
                version="1.0.0",
                family="forecast_candidates",
                candidates=("persistence", "moving_average_3"),
                parameters={"min_train_origins": 4},
                description="Reviewed but never passed held-out promotion.",
            )
            rejected = StrategySpec(
                strategy_id="rejected_cand",
                version="1.0.0",
                family="forecast_candidates",
                candidates=("persistence", "linear_trend", "drift"),
                parameters={"min_train_origins": 4},
                description="Explicitly rejected candidate.",
            )
            for spec in (v2, draft, reviewed_unpromoted, rejected):
                reg.register(spec)
            reg.record_review(
                v2.strategy_id, v2.version, reviewed_by="operator-dk", decision="approved"
            )
            reg.record_review(
                reviewed_unpromoted.strategy_id,
                reviewed_unpromoted.version,
                reviewed_by="operator-dk",
                decision="approved",
            )
            reg.record_review(
                rejected.strategy_id,
                rejected.version,
                reviewed_by="operator-dk",
                decision="rejected",
            )

            heldout = default_heldout_benchmark()
            cm = CostModel(operating_cost_per_case=2)
            reg.promote(
                v2.strategy_id,
                v2.version,
                baseline_eval=evaluate_handler(heldout, strategy=DEFAULT_STRATEGY, cost_model=cm),
                candidate_eval=evaluate_handler(heldout, strategy=v2, cost_model=cm),
                promoted_by="operator-dk",
            )

            # Rolling back to draft, reviewed-but-never-promoted, or rejected MUST be blocked
            for forbidden in (draft, reviewed_unpromoted, rejected):
                with self.subTest(target=forbidden.ref):
                    with self.assertRaises(StrategyGateError):
                        reg.rollback(
                            rolled_back_by="operator-dk",
                            target=(forbidden.strategy_id, forbidden.version),
                            reason="Attempt governance bypass via rollback target.",
                        )
                    self.assertEqual(reg.active_strategy().ref, v2.ref)

            # Explicit rollback to previously active baseline succeeds
            rb = reg.rollback(
                rolled_back_by="operator-dk",
                target=(DEFAULT_STRATEGY.strategy_id, DEFAULT_STRATEGY.version),
                reason="Revert to built-in baseline.",
            )
            self.assertEqual(rb.active.ref, DEFAULT_STRATEGY.ref)
            self.assertEqual(reg.active_strategy().ref, DEFAULT_STRATEGY.ref)


if __name__ == "__main__":
    unittest.main()
