"""核对加权分位数算子与截尾判定的协议约定。"""
import math
import random
import unittest
from dataclasses import replace

from materials import manifest, read
from wqops import (
    AUTO, EXCEED, INF, MANUAL, PASS, PENDING, RECHECK,
    Bounds, CalibrationIndex, Engine, Evidence, Row,
    check_drift, censor_value, judge_workpiece, parse_row,
    quantile_bounds, quantile_view, run_capture, soft_clip,
    specs_from_doc, verify_consistent, weighted_quantile,
)


def rows_of(doc):
    return [parse_row(r) for r in doc["rows"]]


def fresh_engine(doc):
    eng = Engine(capacity=doc["active_cells"],
                 refinements=doc["refinements"],
                 block_read_limit=doc["block_read_limit"],
                 check_profiles=doc["check_profiles"],
                 drift_band=tuple(doc["drift_band"]),
                 retention=max(w for _, _, w, _ in doc["requests"]))
    eng.load(rows_of(doc))
    return eng


class QuantileProtocolTest(unittest.TestCase):
    def test_inverse_cdf_meaning(self):
        # 最小使累计权重大于或等于 p*总权重 的值
        self.assertEqual(weighted_quantile([(1.0, 1), (2.0, 1)], 0.5), 1.0)
        self.assertEqual(weighted_quantile([(1.0, 1), (2.0, 1)], 0.75), 2.0)
        self.assertEqual(weighted_quantile([(1.0, 1), (2.0, 1)], 1.0), 2.0)
        self.assertEqual(weighted_quantile([(10.0, 1), (20.0, 3)], 0.5), 20.0)

    def test_domain_and_empty(self):
        for bad in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                weighted_quantile([(1.0, 1)], bad)
        self.assertIsNone(weighted_quantile([], 0.5))
        self.assertIsNone(weighted_quantile([(1.0, 0)], 0.5))  # 缺测不增加样本质量

    def test_interval_bounds_on_capture(self):
        doc = manifest()
        eng = fresh_engine(doc)
        view = eng.explain("*", 0.75, now=7, width=6)
        self.assertEqual(view.bounds, Bounds(4.0, 5.0))
        self.assertEqual(view.total_weight, 11)
        # 下界由 z4 的下端 4 越线：越线前累计 6，越线后 9，目标 8.25
        self.assertEqual(view.lower.value, 4.0)
        self.assertEqual(view.lower.contributors, ("z4",))
        self.assertEqual(view.lower.cum_before, 6)
        self.assertEqual(view.lower.cum_after, 9)
        self.assertAlmostEqual(view.lower.target, 8.25)
        self.assertEqual(view.upper.value, 5.0)
        self.assertEqual(view.samples, ("z1", "z2", "z3", "z4", "z5"))

    def test_bounds_contain_every_latent_assignment(self):
        rng = random.Random(20261201)
        for _ in range(300):
            n = rng.randint(1, 12)
            rows = []
            for i in range(n):
                a = rng.uniform(-5, 5)
                rows.append(Row(f"r{i}", "L", 0.0, a, a + rng.uniform(0, 4),
                                rng.randint(1, 4), "blk"))
            p = rng.choice([0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
            bnd = quantile_bounds(rows, p)
            for _ in range(25):
                q = weighted_quantile(
                    [(rng.uniform(r.lo, r.hi), r.weight) for r in rows], p)
                self.assertLessEqual(bnd.lo, q)
                self.assertLessEqual(q, bnd.hi)

    def test_midpoint_can_flip_verdict(self):
        # 把区间中点当已观察会给出一个任何一致赋值下都不成立的严格次序
        rows = [Row("r1", "L", 0.0, 1.0, 1.0, 1, "b"),
                Row("r2", "L", 0.0, 2.0, 4.0, 1, "b"),
                Row("r3", "L", 0.0, 10.0, 10.0, 1, "b")]
        bnd = quantile_bounds(rows, 0.5)
        self.assertEqual(bnd, Bounds(2.0, 4.0))
        mid_q = weighted_quantile([((r.lo + r.hi) / 2, r.weight) for r in rows], 0.5)
        self.assertEqual(mid_q, 3.0)
        a, b = Bounds(3.5, 3.5), Bounds(2.5, 2.5)
        # 中点视角：A 超限、B 通过；可证明视角：两者都待核
        self.assertGreater(a.lo, mid_q)
        self.assertLessEqual(b.hi, mid_q)
        self.assertEqual(judge_workpiece(a, None, bnd), PENDING)
        self.assertEqual(judge_workpiece(b, None, bnd), PENDING)
        # 同一潜在观测的两种合法赋值给出相反结论
        q_low = weighted_quantile([(1.0, 1), (2.0, 1), (10.0, 1)], 0.5)
        q_high = weighted_quantile([(1.0, 1), (4.0, 1), (10.0, 1)], 0.5)
        self.assertEqual((q_low, q_high), (2.0, 4.0))
        self.assertTrue(a.lo > q_low and b.lo > q_low)        # 都超限
        self.assertTrue(a.hi <= q_high and b.hi <= q_high)    # 都未超限

    def test_window_edges(self):
        idx = CalibrationIndex(8)
        idx.add(Row("a", "L", 1.0, 0.0, 0.0, 1, "b"))
        idx.add(Row("b", "L", 7.0, 0.0, 0.0, 1, "b"))
        idx.add(Row("c", "R", 3.0, 0.0, 0.0, 1, "b"))
        self.assertEqual({r.rid for r in idx.window("L", 7, 6)}, {"a"})  # [1,7)
        self.assertEqual({r.rid for r in idx.window("*", 7, 6)}, {"a", "c"})


class JudgementTest(unittest.TestCase):
    def test_threshold_contact_counts_not_exceeded(self):
        thr = Bounds(4.5, 4.5)
        self.assertEqual(judge_workpiece(Bounds(4.0, 4.5), None, thr), PASS)
        self.assertEqual(judge_workpiece(Bounds(4.5, 4.6), None, thr), PENDING)
        self.assertEqual(judge_workpiece(Bounds(4.6, 5.0), None, thr), EXCEED)

    def test_dual_thresholds(self):
        own, glob = Bounds(4.0, 5.0), Bounds(4.5, 4.5)
        self.assertEqual(judge_workpiece(Bounds(4.6, 4.6), own, glob), EXCEED)
        self.assertEqual(judge_workpiece(Bounds(3.9, 4.0), own, glob), PASS)
        self.assertEqual(judge_workpiece(Bounds(4.2, 4.4), own, glob), PENDING)
        self.assertEqual(judge_workpiece(Bounds(1.0, 1.0), None, None), PENDING)

    def test_soft_clip_keeps_ranges(self):
        rows = [Row("s", "L", 0.0, 6.0, INF, 1, "b"),
                Row("t", "L", 0.0, 1.1, 1.6, 1, "b")]
        out = soft_clip(rows, Bounds(4.5, 4.5))
        self.assertEqual(out["s"], Bounds(4.5, 4.5))   # 饱和端被截到分位点
        self.assertEqual(out["t"], Bounds(1.1, 1.6))   # 低于分位点保持原区间
        out2 = soft_clip(rows, Bounds(1.25, 1.25))
        self.assertEqual(out2["t"], Bounds(1.1, 1.25))  # 保留所有可能的 min 范围

    def test_drift_band_inclusive(self):
        rep = check_drift("L", Bounds(1.0, 1.0), Bounds(2.0, 2.0), (-1.0, 0.5))
        self.assertEqual(rep.diff, Bounds(-1.0, -1.0))
        self.assertTrue(rep.guaranteed)  # 端点接触算在带内
        rep2 = check_drift("L", Bounds(1.0, 2.0), Bounds(2.0, 2.0), (-1.0, 0.5))
        self.assertEqual(rep2.diff, Bounds(-1.0, 0.0))
        self.assertTrue(rep2.guaranteed)
        rep3 = check_drift("L", Bounds(1.0, 2.5), Bounds(2.0, 2.0), (-1.0, 0.4))
        self.assertFalse(rep3.guaranteed)
        self.assertFalse(check_drift("L", None, Bounds(1, 1), (0, 1)).guaranteed)


class IndexTest(unittest.TestCase):
    def test_weight_correction_replaces_not_deducts(self):
        doc = manifest()
        eng = fresh_engine(doc)
        self.assertTrue(eng.correct_weight("z5", 1))
        self.assertEqual(eng.index.get("z5").weight, 1)
        # 总质量 11 -> 10；若把旧新两份都扣掉会得到 8
        view = eng.explain("*", 0.75, now=7, width=6)
        self.assertEqual(view.total_weight, 10)
        # 同权幂等：不重复扣减，也不递增版本
        v = eng.version
        self.assertFalse(eng.correct_weight("z5", 1))
        self.assertEqual(eng.version, v)
        self.assertEqual(eng.index_space().corrections, 1)
        self.assertFalse(eng.correct_weight("nobody", 1))

    def test_eviction_keeps_next_true_rank(self):
        idx = CalibrationIndex(8)
        idx.add(Row("old-peak", "L", 0.0, 3.0, INF, 1, "b"))   # 旧极值（饱和）
        idx.add(Row("next", "L", 1.0, 2.0, 2.0, 1, "b"))
        idx.add(Row("low", "L", 2.0, 1.0, 1.0, 1, "b"))
        self.assertEqual(quantile_bounds(idx.window("L", 3, 10), 1.0),
                         Bounds(3.0, INF))
        idx.evict_before(1.0)  # 旧极值滑出
        self.assertEqual(quantile_bounds(idx.window("L", 3, 10), 1.0),
                         Bounds(2.0, 2.0))  # 保住下一个真实顺位

    def test_active_space_bounded_under_churn(self):
        idx = CalibrationIndex(32)
        for cycle in range(200):
            for i in range(6):
                idx.add(Row(f"r{cycle}-{i}", "L", float(cycle * 10 + i),
                            0.0, 1.0, 1, "b"))
            idx.evict_before(cycle * 10 - 20)
        st = idx.stats()
        self.assertEqual(st.active, len(idx))
        self.assertLessEqual(st.slots, st.capacity)
        self.assertLessEqual(st.high_water, st.capacity)
        self.assertGreater(st.evictions, 1000)      # 确实发生了大量增删
        self.assertLess(st.slots, 40)               # 槽位复用，不无限累积废片

    def test_row_validation(self):
        with self.assertRaises(ValueError):
            Row("x", "L", 0.0, 2.0, 1.0, 1, "b")   # 端点颠倒
        with self.assertRaises(ValueError):
            Row("x", "L", 0.0, 1.0, 1.0, -1, "b")  # 负权


class CaptureFlowTest(unittest.TestCase):
    """按 samples/capture.json 重放完整时间线。"""

    @classmethod
    def setUpClass(cls):
        cls.doc = manifest()
        cls.eng = run_capture(cls.doc)

    def test_request_answers_across_windows(self):
        answers = {(r["lane"], r["p"], r["now"]): r["bounds"]
                   for r in self.eng.request_log}
        self.assertEqual(answers[("*", 0.75, 7)], Bounds(4.0, 5.0))
        self.assertEqual(answers[("left", 0.5, 7)], Bounds(1.25, 1.25))
        # 更正与过期后的新时间窗重放
        self.assertEqual(answers[("*", 0.75, 9)], Bounds(4.6, 4.6))

    def test_batch_decisions_and_shared_budget(self):
        dec = self.eng._last_decisions
        self.assertEqual(dec["work-22|right"].decision, EXCEED)
        self.assertEqual(dec["work-22|right"].routing, RECHECK)
        self.assertEqual(dec["work-13|*"].decision, PENDING)
        self.assertEqual(dec["work-13|right"].decision, PENDING)
        self.assertEqual(dec["work-21|left"].decision, PENDING)
        # 公共补读额度：整批只读一次 block_r，三个工件共享
        cons = self.eng.consumption()
        self.assertEqual(cons["per_batch_limit"], 1)
        self.assertEqual(cons["total_reads"], 1)
        self.assertEqual(cons["blocks"], {"block_r": ["z4"]})
        # 超限证据：本线与混线分位点同为 4.5（同一份补读记录推出）
        ev = dec["work-22|right"].evidence
        self.assertEqual(ev.own, Bounds(4.5, 4.5))
        self.assertEqual(ev.glob, Bounds(4.5, 4.5))
        self.assertEqual(ev.blocks, ("block_r",))

    def test_drift_gating(self):
        drift = self.eng._last_drift
        self.assertTrue(drift["right"].guaranteed)
        self.assertEqual(drift["right"].diff, Bounds(0.0, 0.0))
        # 左线筛查尺度漂得太远，不能按混线规则自动分流
        self.assertFalse(drift["left"].guaranteed)
        self.assertEqual(drift["left"].diff, Bounds(-3.25, -2.9))

    def test_soft_clip_output(self):
        clip = self.eng._last_clip
        self.assertEqual(clip["*@0.75"]["z5"], Bounds(4.5, 4.5))  # 饱和端被截
        self.assertEqual(clip["*@0.75"]["z2"], Bounds(1.1, 1.6))
        self.assertEqual(clip["left@0.5"]["z2"], Bounds(1.1, 1.25))

    def test_rejudge_after_correction_and_expire(self):
        # 证据缩窄后：单探头档案改判通过（接触阈值归未超限）
        self.assertNotIn("work-13|*", self.eng.pending)
        # 本线门限仍不可判：保持待核
        self.assertIn("work-13|right", self.eng.pending)
        self.assertIn("work-21|left", self.eng.pending)
        rejudge_events = [e for e in self.eng.events if e.kind == "rejudge"]
        passed = [e for e in rejudge_events
                  if e.detail["record"] == "work-13|*"]
        self.assertEqual(len(passed), 1)
        self.assertEqual(passed[0].detail["decision"], PASS)
        self.assertEqual(passed[0].detail["evidence"].glob, Bounds(4.6, 4.6))
        kept = [e for e in rejudge_events
                if e.detail["record"] == "work-13|right"]
        self.assertEqual(kept[0].detail["reason"], "undecidable")

    def test_auto_recheck_events_never_revoked(self):
        exceed = [e for e in self.eng.events
                  if e.kind == "decision"
                  and e.detail["record"].decision == EXCEED]
        self.assertEqual(len(exceed), 1)
        self.assertEqual(exceed[0].detail["record"].wid, "work-22")
        # 日志只追加：序号连续
        seqs = [e.seq for e in self.eng.events]
        self.assertEqual(seqs, list(range(len(seqs))))

    def test_index_space_after_expire(self):
        st = self.eng.index_space()
        self.assertEqual(st.capacity, 64)
        self.assertEqual(st.active, 5)       # z1 滑出窗口被淘汰
        self.assertEqual(st.evictions, 1)
        self.assertEqual(st.corrections, 1)
        self.assertEqual(st.resolutions, 1)
        self.assertEqual(st.high_water, 6)


class FullReadConsistencyTest(unittest.TestCase):
    def test_partial_decisions_agree_with_full_read(self):
        doc = manifest()
        eng = fresh_engine(doc)
        eng.calibrate(7, [("*", 6, 0.75), ("left", 6, 0.5)])
        specs = specs_from_doc(doc, 7)
        results = eng.evaluate_batch(specs, 7)
        full = eng.debug_full_read(7, specs)
        self.assertEqual(verify_consistent(results, full), [])
        # 全量可读档下：work-22 超限，work-13 仍跨阈待核
        self.assertEqual(full["work-22|right"][0], EXCEED)
        self.assertEqual(full["work-13|*"][0], PENDING)

    def test_refinements_match_source_blocks(self):
        doc = manifest()
        blocks = {name: set(read(name).tolist()) for name in doc["tensors"]}
        for rid, value in doc["refinements"].items():
            row = next(r for r in doc["rows"] if r[0] == rid)
            self.assertIn(value, blocks[row[6]])


class RejudgeRuleTest(unittest.TestCase):
    def _ev(self, version, own, glob, work):
        return Evidence(version, own, glob, work, (), 7.0, 6.0)

    def test_narrowing_rule(self):
        old = self._ev(2, Bounds(4, 5), Bounds(4, 5), Bounds(4.6, 4.6))
        # 各分量不宽且版本更新：允许
        self.assertTrue(Engine._narrowed(
            old, self._ev(3, Bounds(4, 5), Bounds(4.5, 4.5), Bounds(4.6, 4.6))))
        # 版本相同且无任何分量更窄：不允许
        self.assertFalse(Engine._narrowed(old, old))
        # 某分量变宽，即使版本更新也不允许
        self.assertFalse(Engine._narrowed(
            old, self._ev(3, Bounds(3.5, 5.5), Bounds(4.5, 4.5), Bounds(4.6, 4.6))))
        # 版本相同但某分量严格更窄：允许
        self.assertTrue(Engine._narrowed(
            old, self._ev(2, Bounds(4, 5), Bounds(4.5, 4.5), Bounds(4.6, 4.6))))

    def test_rejudge_refuses_widened_evidence(self):
        doc = manifest()
        eng = fresh_engine(doc)
        eng.calibrate(7, [("*", 6, 0.75), ("left", 6, 0.5)])
        eng.evaluate_batch(specs_from_doc(doc, 7), 7)
        rec = eng.pending["work-13|*"]
        # 直接构造一份变宽的证据：规则必须拒绝改判
        wider = Evidence(rec.evidence.version + 1, None,
                         Bounds(4.0, 5.0), rec.work, (), 7.0, 6.0)
        self.assertFalse(Engine._narrowed(rec.evidence, wider))

    def test_reprobe_requires_narrower_interval(self):
        doc = manifest()
        eng = run_capture(doc)
        self.assertIn("work-13|right", eng.pending)
        # 更宽的重读：拒绝，证据不变
        out = eng.reprobe("work-13", 4.0, 4.8)
        self.assertEqual(out["work-13|right"], PENDING)
        self.assertEqual(eng.pending["work-13|right"].work, Bounds(4.25, 4.6))
        # 更窄但仍跨阈：接受证据，保持待核
        out = eng.reprobe("work-13", 4.3, 4.55)
        self.assertEqual(out["work-13|right"], PENDING)
        # 进一步缩窄到接触阈值：改判通过
        out = eng.reprobe("work-13", 4.3, 4.5)
        self.assertEqual(out["work-13|right"], PASS)
        self.assertNotIn("work-13|right", eng.pending)


class BatchDeclarationTest(unittest.TestCase):
    def test_recipe_weights_keep_integer_mass(self):
        rows = [Row("a", "left", 0.0, 1.0, 1.0, 1, "b"),
                Row("b", "left", 0.0, 2.0, 2.0, 2, "b"),
                Row("c", "right", 0.0, 10.0, 10.0, 2, "b"),
                Row("d", "right", 0.0, 11.0, 11.0, 2, "b")]
        # 本线分位点关于整体倍率不变：总权 3 -> 9，越线点仍在 2
        eng = Engine(capacity=8)
        eng.load(rows, recipe_weights={"left": 3})
        self.assertEqual(quantile_bounds(eng.index.window("left", 1, 2), 0.5),
                         Bounds(2.0, 2.0))
        eng0 = Engine(capacity=8)
        eng0.load(rows)
        self.assertEqual(quantile_bounds(eng0.index.window("left", 1, 2), 0.5),
                         Bounds(2.0, 2.0))
        # 混线视图按配方权重重新计质量：left 占 9/13，分位点从 10 移到 2
        self.assertEqual(quantile_bounds(eng.index.window("*", 1, 2), 0.5),
                         Bounds(2.0, 2.0))
        self.assertEqual(quantile_bounds(eng0.index.window("*", 1, 2), 0.5),
                         Bounds(10.0, 10.0))

    def test_two_range_declarations(self):
        ranges = [(0.0, 3.0), (3.0, 6.0)]
        self.assertEqual(censor_value(4.5, ranges), Bounds(3.0, 6.0))
        self.assertEqual(censor_value(7.0, ranges), Bounds(6.0, INF))    # 明确饱和
        self.assertEqual(censor_value(-1.0, ranges), Bounds(-INF, 0.0))
        with self.assertRaises(ValueError):
            censor_value(1.0, [(0, 1), (1, 2), (2, 3)])  # 至多两个量程
        eng = Engine(capacity=8)
        eng.load([Row("s", "L", 0.0, 7.0, 7.0, 1, "b")], ranges=ranges)
        self.assertEqual(eng.index.get("s").hi, INF)


if __name__ == "__main__":
    unittest.main()
