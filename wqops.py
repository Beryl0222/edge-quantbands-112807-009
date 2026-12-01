"""带权分位数算子与随同运行的截尾判定（可直接嵌入模型推理）。

协议要点（与 README 一致）：

* 行 = (id, lane, t, lo, hi, weight, source_block)。[lo, hi] 是关于潜在值的闭区间
  约束；明确饱和用半无限区间（"inf"）；缺测（零权）不增加样本质量。
* p 分位数 = 最小使累计权重大于或等于 p*总权重 的值，p ∈ (0,1]。累计比较用
  有理数精确进行，避免浮点乘积在边界上翻转顺位。
* 分位点关于每个潜在观测单调不减，因此区间数据的可证明上下界分别由所有观测
  取下端 / 上端得到。绝不把区间中点当作已观察——那会在截尾后翻转工件顺序。
* 观察窗口 [now-width, now)；lane "*" 表示混线视图（全体产线）。
* 工件严格高于阈值判超限，接触阈值归在未超限一侧。联线工件须同时通过本线与
  混线门限：任一门限给出超限证据即进复检，两者都证明未超限才通过，否则待核。
* 一次批评估内所有查询共享同一补读覆盖层：同一潜在观测取相同值。补读额度按批
  公共计算，依赖同一源块的工件共享读取，不能各自耗光额度。
* 本线与混线分位点的差值区间由同一份（可能已补读的）记录用区间运算推出，含无法
  消除的不确定性时保守出界；整段落在 drift_band 内才允许按混线规则自动分流。
* 待核工件只允许在证据进一步缩窄后改判通过或超限；自动复检事件只追加、不撤销。

本模块只依赖标准库，可在推理路径直接调用。
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, is_dataclass, replace
from fractions import Fraction
from pathlib import Path

__all__ = [
    "INF", "PASS", "EXCEED", "PENDING", "AUTO", "MANUAL", "RECHECK",
    "parse_bound", "Bounds", "Row", "parse_row", "censor_value",
    "weighted_quantile", "Crossing", "QuantileView", "quantile_view",
    "quantile_bounds", "soft_clip", "judge_workpiece",
    "DriftReport", "check_drift",
    "ProbeSpec", "Evidence", "Decision", "PendingRecord", "Event",
    "IndexStats", "CalibrationIndex", "Overlay", "Engine",
    "specs_from_doc", "run_capture", "verify_consistent", "to_plain",
]

INF = math.inf

# 判定结论
PASS = "pass"        # 通过：证据表明响应未超限（接触阈值归此侧）
EXCEED = "exceed"    # 超限：证据表明响应严格高于阈值，自动进复检
PENDING = "pending"  # 待核：现有证据不可判

# 分流去向
AUTO = "auto"        # 自动分流（混线规则，漂移带已保证）
MANUAL = "manual"    # 交复检班判定
RECHECK = "recheck"  # 自动复检事件（有超限证据，不可撤销）


# ---------------------------------------------------------------- 基础类型

def parse_bound(x) -> float:
    """把协议里的端点（数值或 "inf"/"-inf" 字符串）解析为浮点。"""
    if isinstance(x, str):
        s = x.strip().lower()
        if s in ("inf", "+inf", "infinity"):
            return INF
        if s in ("-inf", "-infinity"):
            return -INF
        return float(s)
    return float(x)


@dataclass(frozen=True)
class Bounds:
    """分位点、差值或工件响应的上下界，lo <= hi，端点可为半无限。"""
    lo: float
    hi: float

    @property
    def width(self) -> float:
        if self.lo == self.hi:
            return 0.0
        return self.hi - self.lo

    @property
    def exact(self) -> bool:
        return self.lo == self.hi

    def contains(self, x: float) -> bool:
        return self.lo <= x <= self.hi


@dataclass(frozen=True)
class Row:
    """一条校准观测：潜在值落在 [lo, hi]，weight 为正整数质量（0 表示缺测）。"""
    rid: str
    lane: str
    t: float
    lo: float
    hi: float
    weight: int
    block: str

    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError(f"区间端点颠倒 {self.rid}: [{self.lo}, {self.hi}]")
        if isinstance(self.weight, bool) or not isinstance(self.weight, int):
            raise ValueError(f"权重须为整数 {self.rid}: {self.weight!r}")
        if self.weight < 0:
            raise ValueError(f"权重须非负 {self.rid}: {self.weight}")

    @property
    def exact(self) -> bool:
        return self.lo == self.hi


def parse_row(raw) -> Row:
    """按 rows 协议解析一行：id、lane、t、lo、hi、weight、source_block。"""
    rid, lane, t, lo, hi, weight, block = raw
    return Row(str(rid), str(lane), float(t), parse_bound(lo), parse_bound(hi),
               int(weight), str(block))


def censor_value(v: float, ranges) -> Bounds:
    """准确值按量程声明退化为区间：命中哪个量程就取哪个量程；超出所有声明
    量程的端点按明确饱和处理为半无限区间。ranges 至多两个（两个量程的声明）。"""
    ranges = list(ranges)
    if len(ranges) > 2:
        raise ValueError("至多两个量程的声明")
    for a, b in ranges:
        if a <= v <= b:
            return Bounds(float(a), float(b))
    lo_min = min(a for a, _ in ranges)
    hi_max = max(b for _, b in ranges)
    if v > hi_max:
        return Bounds(hi_max, INF)
    if v < lo_min:
        return Bounds(-INF, lo_min)
    return Bounds(float(v), float(v))  # 量程间隙内保持准确值


# ---------------------------------------------------------------- 分位数算子

def weighted_quantile(pairs, p: float):
    """最小使累计权重大于或等于 p*总权重 的值，p ∈ (0,1]；无正权重返回 None。

    pairs 产出 (值, 权)。累计比较用有理数精确进行（p 按给定浮点的精确值）。
    """
    if not 0 < p <= 1:
        raise ValueError(f"p 属于 (0,1]，得到 {p!r}")
    items = sorted((float(v), w) for v, w in pairs if w > 0)
    if not items:
        return None
    total = sum(w for _, w in items)
    fp = Fraction(p)
    num, den = fp.numerator, fp.denominator
    acc = 0
    for v, w in items:
        acc += w
        if acc * den >= num * total:
            return v
    return items[-1][0]


@dataclass(frozen=True)
class Crossing:
    """一侧界如何得到：越线值、越线前后累计权、门限目标和取到该值的行。"""
    value: float
    cum_before: int
    cum_after: int
    target: float
    contributors: tuple


@dataclass(frozen=True)
class QuantileView:
    """分位点上下界连同证据（复检方可据此核对界如何得到）。"""
    p: float
    total_weight: int
    bounds: Bounds | None
    lower: Crossing | None
    upper: Crossing | None
    samples: tuple  # 参与（正质量）行 id


def _crossing(items, p: float, total: int) -> Crossing:
    fp = Fraction(p)
    num, den = fp.numerator, fp.denominator
    acc = 0
    for v, w, rid in items:
        prev = acc
        acc += w
        if acc * den >= num * total:
            contributors = tuple(sorted(r for vv, _, r in items if vv == v))
            return Crossing(v, prev, acc, float(fp * total), contributors)
    v, w, rid = items[-1]  # 浮点目标兜底，理论上不可达
    return Crossing(v, acc - w, acc, float(fp * total), (rid,))


def quantile_view(rows, p: float) -> QuantileView:
    """同一批区间行在 p 处的可证明分位点上下界及证据。

    分位点关于每个潜在观测单调不减：全体取下端得下界，全体取上端得上界。
    """
    if not 0 < p <= 1:
        raise ValueError(f"p 属于 (0,1]，得到 {p!r}")
    rows = [r for r in rows if r.weight > 0]
    if not rows:
        return QuantileView(p, 0, None, None, None, ())
    total = sum(r.weight for r in rows)
    lo_items = sorted((r.lo, r.weight, r.rid) for r in rows)
    hi_items = sorted((r.hi, r.weight, r.rid) for r in rows)
    lower = _crossing(lo_items, p, total)
    upper = _crossing(hi_items, p, total)
    return QuantileView(p, total, Bounds(lower.value, upper.value), lower, upper,
                        tuple(sorted(r.rid for r in rows)))


def quantile_bounds(rows, p: float) -> Bounds | None:
    """分位点的可证明上下界；无正质量样本返回 None。"""
    return quantile_view(rows, p).bounds


def soft_clip(rows, bounds: Bounds) -> dict:
    """软截尾输出：保留每个区间所有可能的 min(响应, 分位点) 的范围。

    min 关于两个参数都单调不减，因此范围为 [min(lo, 下界), min(hi, 上界)]。
    """
    return {r.rid: Bounds(min(r.lo, bounds.lo), min(r.hi, bounds.hi)) for r in rows}


# ---------------------------------------------------------------- 截尾判定

def judge_workpiece(work: Bounds, own: Bounds | None, glob: Bounds | None) -> str:
    """联线工件的双门限判定。

    严格高于阈值判超限（任一门限给出证据即超限）；接触阈值归未超限；
    所有在场的门限都证明未超限才通过；否则待核。门限缺失（None）不参与。
    """
    thresholds = [t for t in (own, glob) if t is not None]
    if not thresholds:
        return PENDING
    if any(work.lo > t.hi for t in thresholds):
        return EXCEED
    if all(work.hi <= t.lo for t in thresholds):
        return PASS
    return PENDING


@dataclass(frozen=True)
class DriftReport:
    """某产线的混线准入差值报告：本线分位 − 混线分位 的可证明范围。"""
    lane: str
    own: Bounds | None
    glob: Bounds | None
    diff: Bounds | None
    band: tuple
    guaranteed: bool  # diff 整段落在带内（两端含）才可按混线规则自动分流


def check_drift(lane: str, own: Bounds | None, glob: Bounds | None, band) -> DriftReport:
    """差值区间由同一份记录用区间运算推出（两个分位点共享的潜在观测取相同值），
    含无法消除的不确定性时保守出界。"""
    band = (float(band[0]), float(band[1]))
    if own is None or glob is None:
        return DriftReport(lane, own, glob, None, band, False)
    diff = Bounds(own.lo - glob.hi, own.hi - glob.lo)
    guaranteed = band[0] <= diff.lo and diff.hi <= band[1]
    return DriftReport(lane, own, glob, diff, band, guaranteed)


# ---------------------------------------------------------------- 在线索引

@dataclass(frozen=True)
class IndexStats:
    """索引活性空间：容量、在用、回收槽、水位与累计维护次数。"""
    capacity: int
    active: int
    free: int
    slots: int
    high_water: int
    corrections: int
    resolutions: int
    evictions: int


class CalibrationIndex:
    """有界活性空间的行索引。

    槽位复用（淘汰即回收），同 id 新行就地替代旧行；权重订正以新权替代旧权，
    同权幂等，绝不把一份观测扣两次；滑出旧极值后由排序扫描保住下一个真实顺位。
    """

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("索引容量须为正")
        self.capacity = int(capacity)
        self._rows: list = []          # 槽位：Row 或 None（已回收）
        self._free: list = []          # 回收待复用的槽位号
        self._pos: dict = {}           # rid -> 槽位号
        self.high_water = 0
        self.corrections = 0
        self.resolutions = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._pos)

    def _slot(self) -> int:
        if self._free:
            return self._free.pop()
        if len(self._rows) >= self.capacity:
            raise OverflowError("索引活性空间已满，请先淘汰或扩容")
        self._rows.append(None)
        self.high_water = max(self.high_water, len(self._rows))
        return len(self._rows) - 1

    def add(self, row: Row):
        """新增；同 id 新行替代旧行（不占新槽、不重复计质量）。"""
        if row.rid in self._pos:
            self._rows[self._pos[row.rid]] = row
            return
        i = self._slot()
        self._rows[i] = row
        self._pos[row.rid] = i

    def get(self, rid: str) -> Row | None:
        i = self._pos.get(rid)
        return None if i is None else self._rows[i]

    def correct_weight(self, rid: str, weight: int) -> bool:
        """权重订正：以新权替代旧权；同权幂等返回 False；未知 id 返回 False。"""
        i = self._pos.get(rid)
        if i is None:
            return False
        row = self._rows[i]
        if row.weight == weight:
            return False
        self._rows[i] = replace(row, weight=weight)
        self.corrections += 1
        return True

    def resolve(self, rid: str, value: float) -> bool:
        """把区间观测解为准确值（必须落在原区间内）；幂等返回 False。"""
        i = self._pos.get(rid)
        if i is None:
            return False
        row = self._rows[i]
        v = float(value)
        if not row.lo <= v <= row.hi:
            raise ValueError(f"解出的准确值须落在原区间内 {rid}: {v} 不在 [{row.lo}, {row.hi}]")
        if row.lo == v and row.hi == v:
            return False
        self._rows[i] = replace(row, lo=v, hi=v)
        self.resolutions += 1
        return True

    def evict_before(self, t_min: float) -> list:
        """淘汰 t < t_min 的行并回收槽位；返回被淘汰的行 id。"""
        gone = [r.rid for r in self._rows if r is not None and r.t < t_min]
        for rid in gone:
            i = self._pos.pop(rid)
            self._rows[i] = None
            self._free.append(i)
        self.evictions += len(gone)
        return gone

    def window(self, lane: str, now: float, width: float) -> list:
        """观察窗口 [now-width, now)；lane "*" 取全体产线。"""
        lo_t = now - width
        return [r for r in self._rows
                if r is not None and lo_t <= r.t < now
                and (lane == "*" or r.lane == lane)]

    def rows(self) -> list:
        return [r for r in self._rows if r is not None]

    def stats(self) -> IndexStats:
        return IndexStats(self.capacity, len(self._pos), len(self._free),
                          len(self._rows), self.high_water,
                          self.corrections, self.resolutions, self.evictions)


# ---------------------------------------------------------------- 在线引擎

class Overlay:
    """一次批评估内共享的补读覆盖层：同一潜在观测在所有查询中取相同值。"""

    def __init__(self, values=None):
        self.values = dict(values or {})

    def extended(self, extra: dict) -> "Overlay":
        return Overlay({**self.values, **extra})

    def apply_row(self, row: Row) -> Row:
        v = self.values.get(row.rid)
        return replace(row, lo=v, hi=v) if v is not None else row

    def apply(self, rows) -> list:
        return [self.apply_row(r) for r in rows]


@dataclass(frozen=True)
class ProbeSpec:
    """一个待截尾工件：lane 为 "*" 表示仅混线档案（p_own 为 None）。"""
    wid: str
    lane: str
    work: Bounds
    p_own: float | None
    p_glob: float

    @property
    def key(self) -> str:
        return f"{self.wid}|{self.lane}"


@dataclass(frozen=True)
class Evidence:
    """一次判定所依据的证据：校准版本、两路分位界、工件区间、消费的补读块。"""
    version: int
    own: Bounds | None
    glob: Bounds | None
    work: Bounds
    blocks: tuple
    now: float
    width: float


@dataclass(frozen=True)
class Decision:
    """一个工件的判定结论与分流去向。"""
    key: str
    wid: str
    lane: str
    decision: str
    routing: str
    own: Bounds | None
    glob: Bounds | None
    evidence: Evidence


@dataclass
class PendingRecord:
    """待核工件档案：保留判定时的证据，供重判时校验证据是否进一步缩窄。"""
    key: str
    wid: str
    lane: str
    p_own: float | None
    p_glob: float
    work: Bounds
    evidence: Evidence


@dataclass(frozen=True)
class Event:
    """只追加的审计事件。"""
    seq: int
    kind: str
    version: int
    now: float | None
    detail: dict


class Engine:
    """在线截尾引擎：校准版本、公共补读额度、待核档案与只追加事件日志。

    - calibrate/expire 推进时间窗；correct-weight/resolve 更正校准并递增版本，
      更正后的校准对下一次推理生效。
    - evaluate_batch 用一份公共补读额度评估同批在等工件，依赖同一源块的工件
      共享读取。
    - rejudge/reprobe 只允许在证据进一步缩窄后把待核改成通过或超限；自动复检
      （超限）事件永不撤销。
    """

    def __init__(self, *, capacity: int, refinements=None, block_read_limit: int = 0,
                 check_profiles=None, drift_band=(-INF, INF), retention=None):
        self.index = CalibrationIndex(capacity)
        self.refinements = {str(k): float(v) for k, v in (refinements or {}).items()}
        self.block_read_limit = int(block_read_limit)
        self.check_profiles = {str(k): (float(v[0]), float(v[1]))
                               for k, v in (check_profiles or {}).items()}
        self.drift_band = (float(drift_band[0]), float(drift_band[1]))
        if self.drift_band[0] > self.drift_band[1]:
            raise ValueError("drift_band 端点颠倒")
        self.retention = retention  # 滑窗保留宽度；expire 时淘汰更早的行
        self.version = 0
        self.now = None
        self._widths: dict = {}
        self.calibrations: dict = {}
        self.request_log: list = []
        self.events: list = []
        self.pending: dict = {}
        self._reads: dict = {}
        self._read_count = 0
        self._batches = 0
        self._last_decisions = None
        self._last_drift = None
        self._last_clip = None

    # ---- 装载与维护 ----

    def load(self, rows, *, recipe_weights=None, ranges=None):
        """装载校准批。recipe_weights: {lane: 正整数倍率}（配方权重，保持整数
        质量）；ranges: 至多两个量程声明，准确值按声明退化为区间。"""
        recipe_weights = {str(k): int(v) for k, v in (recipe_weights or {}).items()}
        for lane, mult in recipe_weights.items():
            if mult <= 0:
                raise ValueError(f"配方权重须为正整数 {lane}: {mult}")
        if ranges is not None and len(list(ranges)) > 2:
            raise ValueError("至多两个量程的声明")
        for r in rows:
            mult = recipe_weights.get(r.lane, 1)
            row = r if mult == 1 else replace(r, weight=r.weight * mult)
            if ranges is not None and row.exact:
                b = censor_value(row.lo, ranges)
                row = replace(row, lo=b.lo, hi=b.hi)
            self.index.add(row)

    def correct_weight(self, rid: str, weight: int) -> bool:
        weight = int(weight)
        if weight < 0:
            raise ValueError("权重须非负")
        changed = self.index.correct_weight(rid, weight)
        if changed:
            self.version += 1
        self._emit("correct-weight", self.now,
                   {"rid": rid, "weight": weight, "changed": changed})
        return changed

    def resolve(self, rid: str) -> bool:
        if rid not in self.refinements:
            raise KeyError(f"没有可用的精化值 {rid}")
        changed = self.index.resolve(rid, self.refinements[rid])
        if changed:
            self.version += 1
        self._emit("resolve", self.now,
                   {"rid": rid, "value": self.refinements[rid], "changed": changed})
        return changed

    def expire(self, now: float) -> list:
        """校准引用过期：推进时钟，按保留宽度淘汰滑出的行；下一次推理用新校准。"""
        self.now = now
        self.version += 1
        gone = self.index.evict_before(now - self.retention) if self.retention else []
        self._emit("expire", now, {"evicted": gone})
        return gone

    # ---- 校准与查询 ----

    def calibrate(self, now: float, queries) -> dict:
        """固化当前版本的分位视图。queries: [(lane, width, p)]。"""
        self.now = now
        self.version += 1
        for lane, width, p in queries:
            lane, width, p = str(lane), float(width), float(p)
            view = quantile_view(self.index.window(lane, now, width), p)
            self.calibrations[(lane, p)] = view
            self._widths[lane] = width
            self.request_log.append({"now": now, "lane": lane, "width": width,
                                     "p": p, "bounds": view.bounds,
                                     "version": self.version, "view": view})
        self._emit("calibrate", now,
                   {"queries": [(l, w, p) for l, w, p in queries]})
        return self.calibrations

    def explain(self, lane: str, p: float, now=None, width=None) -> QuantileView:
        """查询某视图的上下限如何得到（越线值、累计权、参与行）。"""
        now = self.now if now is None else now
        if now is None:
            raise ValueError("缺少时间上下文")
        width = self._width_for(lane) if width is None else width
        return quantile_view(self.index.window(lane, now, width), p)

    def _width_for(self, lane: str) -> float:
        if lane in self._widths:
            return self._widths[lane]
        if "*" in self._widths:
            return self._widths["*"]
        if self.retention is not None:
            return self.retention
        raise ValueError("缺少窗口宽度上下文")

    def _bounds(self, lane: str, p: float | None, now: float, overlay: Overlay):
        if p is None:
            return None
        rows = overlay.apply(self.index.window(lane, now, self._width_for(lane)))
        return quantile_bounds(rows, p)

    # ---- 批评估 ----

    def _judge_spec(self, spec: ProbeSpec, now: float, overlay: Overlay):
        own = self._bounds(spec.lane, spec.p_own, now, overlay)
        glob = self._bounds("*", spec.p_glob, now, overlay)
        return judge_workpiece(spec.work, own, glob), own, glob

    def _candidate_blocks(self, now: float, overlay: Overlay) -> dict:
        rows = overlay.apply(self.index.window("*", now, self._width_for("*")))
        out: dict = {}
        for r in rows:
            if r.rid in overlay.values or r.exact:
                continue
            v = self.refinements.get(r.rid)
            if v is None:
                continue
            if not r.lo <= v <= r.hi:
                raise ValueError(f"精化值越出原区间 {r.rid}: {v} 不在 [{r.lo}, {r.hi}]")
            out.setdefault(r.block, {})[r.rid] = v
        return out

    def evaluate_batch(self, probes, now: float) -> dict:
        """用一份公共补读额度评估同批在等工件。

        所有查询共享同一覆盖层；补读按块计费，依赖同一源块的工件共享读取；
        每次读取必须让已决工件数或漂移保证数严格变好，否则不耗额度。
        """
        self.now = now
        probes = list(probes)
        overlay = Overlay()
        reads: dict = {}
        while True:
            states = {s.key: self._judge_spec(s, now, overlay) for s in probes}
            decided = sum(1 for d, _, _ in states.values() if d != PENDING)
            drift_ok = sum(1 for r in self.drift_report(now, overlay).values()
                           if r.guaranteed)
            if len(reads) >= self.block_read_limit:
                break
            candidates = self._candidate_blocks(now, overlay)
            best = None
            for block in sorted(candidates):
                trial = overlay.extended(candidates[block])
                t_states = {s.key: self._judge_spec(s, now, trial) for s in probes}
                t_decided = sum(1 for d, _, _ in t_states.values() if d != PENDING)
                t_drift = sum(1 for r in self.drift_report(now, trial).values()
                              if r.guaranteed)
                key = (t_decided, t_drift)
                if key <= (decided, drift_ok):
                    continue
                if best is None or key > best[0]:
                    best = (key, block)
            if best is None:
                break
            block = best[1]
            overlay = overlay.extended(candidates[block])
            reads[block] = sorted(candidates[block])
            self._read_count += 1
            self._reads.setdefault(block, []).extend(sorted(candidates[block]))
        self._batches += 1

        drift = self.drift_report(now, overlay)
        results = {}
        for spec in probes:
            decision, own, glob = states[spec.key]
            ev = Evidence(self.version, own, glob, spec.work, tuple(sorted(reads)),
                          now, self._width_for(spec.lane))
            routing = self._routing(decision, spec.lane, drift)
            rec = Decision(spec.key, spec.wid, spec.lane, decision, routing,
                           own, glob, ev)
            results[spec.key] = rec
            self._emit("decision", now, {"record": rec})
            if decision == PENDING:
                self.pending[spec.key] = PendingRecord(
                    spec.key, spec.wid, spec.lane, spec.p_own, spec.p_glob,
                    spec.work, ev)
        clip = self.soft_clip_output(now, overlay)
        self._emit("clip", now, {"reads": reads, "drift": drift, "soft_clip": clip})
        self._last_decisions = results
        self._last_drift = drift
        self._last_clip = clip
        return results

    def _routing(self, decision: str, lane: str, drift: dict) -> str:
        if decision == EXCEED:
            return RECHECK   # 有超限证据：自动复检事件，不可撤销
        if decision == PENDING:
            return MANUAL    # 待核：交复检班
        if lane == "*":
            return AUTO
        rep = drift.get(lane)
        # 只有能保证本线与混线分位差落在允许带内，才可按混线规则自动分流
        return AUTO if (rep is not None and rep.guaranteed) else MANUAL

    def drift_report(self, now: float, overlay: Overlay = None) -> dict:
        overlay = overlay or Overlay()
        reports = {}
        for lane, (p_own, p_glob) in sorted(self.check_profiles.items()):
            own = self._bounds(lane, p_own, now, overlay)
            glob = self._bounds("*", p_glob, now, overlay)
            reports[lane] = check_drift(lane, own, glob, self.drift_band)
        return reports

    def soft_clip_output(self, now: float, overlay: Overlay = None) -> dict:
        """按当前校准视图输出软截尾区间（保留所有可能的 min(响应, 分位点)）。"""
        overlay = overlay or Overlay()
        out = {}
        for (lane, p) in sorted(self.calibrations):
            rows = overlay.apply(self.index.window(lane, now, self._width_for(lane)))
            bounds = quantile_bounds(rows, p)
            out[f"{lane}@{p}"] = None if bounds is None else soft_clip(rows, bounds)
        return out

    # ---- 待核重判 ----

    @staticmethod
    def _narrowed(old: Evidence, new: Evidence) -> bool:
        """证据是否进一步缩窄：各分量界宽不增，且版本更新或至少一个分量严格更窄。"""
        if new.version < old.version:
            return False
        strict = new.version > old.version
        for o, n in ((old.own, new.own), (old.glob, new.glob), (old.work, new.work)):
            if o is None or n is None:
                continue
            if n.width > o.width:
                return False
            if n.width < o.width:
                strict = True
        return strict

    def rejudge(self, wid: str, now: float = None) -> dict:
        """用当前校准状态重判 wid 的所有待核档案。

        仅当新判定可决且证据进一步缩窄时才允许 待核→通过/超限；否则保持待核。
        先前的自动复检（超限）事件不会被撤掉。
        """
        now = self.now if now is None else now
        outcomes = {}
        for key, rec in list(self.pending.items()):
            if rec.wid != wid:
                continue
            own = self._bounds(rec.lane, rec.p_own, now, Overlay())
            glob = self._bounds("*", rec.p_glob, now, Overlay())
            decision = judge_workpiece(rec.work, own, glob)
            ev = Evidence(self.version, own, glob, rec.work, (), now,
                          self._width_for(rec.lane))
            if decision != PENDING and self._narrowed(rec.evidence, ev):
                routing = self._routing(decision, rec.lane, self.drift_report(now))
                del self.pending[key]
                outcomes[key] = decision
                self._emit("rejudge", now, {"record": key, "wid": wid,
                                            "decision": decision,
                                            "routing": routing, "evidence": ev})
            else:
                reason = "undecidable" if decision == PENDING else "evidence-not-narrowed"
                rec.evidence = ev
                outcomes[key] = PENDING
                self._emit("rejudge", now, {"record": key, "wid": wid,
                                            "decision": PENDING,
                                            "reason": reason, "evidence": ev})
        return outcomes

    def reprobe(self, wid: str, lo, hi, now: float = None) -> dict:
        """以不同精度重读同一待核工件：只有区间严格缩窄才接受并允许改判。"""
        now = self.now if now is None else now
        new_work = Bounds(parse_bound(lo), parse_bound(hi))
        outcomes = {}
        for key, rec in list(self.pending.items()):
            if rec.wid != wid:
                continue
            old = rec.work
            narrower = (old.lo <= new_work.lo and new_work.hi <= old.hi
                        and new_work.width < old.width)
            if not narrower:
                outcomes[key] = PENDING
                self._emit("reprobe", now, {"record": key, "wid": wid,
                                            "accepted": False,
                                            "reason": "interval-not-narrower"})
                continue
            rec.work = new_work
            own = self._bounds(rec.lane, rec.p_own, now, Overlay())
            glob = self._bounds("*", rec.p_glob, now, Overlay())
            decision = judge_workpiece(new_work, own, glob)
            ev = Evidence(self.version, own, glob, new_work, (), now,
                          self._width_for(rec.lane))
            if decision != PENDING and self._narrowed(rec.evidence, ev):
                routing = self._routing(decision, rec.lane, self.drift_report(now))
                del self.pending[key]
                outcomes[key] = decision
                self._emit("reprobe", now, {"record": key, "wid": wid,
                                            "accepted": True, "decision": decision,
                                            "routing": routing, "evidence": ev})
            else:
                rec.evidence = ev
                outcomes[key] = PENDING
                self._emit("reprobe", now, {"record": key, "wid": wid,
                                            "accepted": True, "decision": PENDING,
                                            "evidence": ev})
        return outcomes

    # ---- 调试与报告 ----

    def debug_full_read(self, now: float, probes) -> dict:
        """调试用的全量可读档：应用所有可用精化，核对相同补样下本线、混线和
        工件结论的对应关系。返回 {key: (decision, own, glob)}。"""
        overlay = Overlay()
        width = max(self._widths.values(), default=self.retention or 0.0)
        for r in self.index.window("*", now, width):
            v = self.refinements.get(r.rid)
            if v is not None and not r.exact:
                overlay.values[r.rid] = v
        return {s.key: self._judge_spec(s, now, overlay) for s in probes}

    def consumption(self) -> dict:
        """补读消费状态：批额度、已评估批数、累计读取与块到行的对应。"""
        return {"per_batch_limit": self.block_read_limit,
                "batches": self._batches,
                "total_reads": self._read_count,
                "blocks": {b: sorted(set(ids)) for b, ids in self._reads.items()}}

    def index_space(self) -> IndexStats:
        return self.index.stats()

    def report(self) -> dict:
        return {"version": self.version,
                "now": self.now,
                "requests": list(self.request_log),
                "events": list(self.events),
                "pending": dict(self.pending),
                "consumption": self.consumption(),
                "index": self.index_space(),
                "decisions": self._last_decisions,
                "drift": self._last_drift,
                "soft_clip": self._last_clip}

    def _emit(self, kind: str, now, detail: dict):
        self.events.append(Event(len(self.events), kind, self.version, now, detail))


# ---------------------------------------------------------------- 重放驱动

def specs_from_doc(doc: dict, now: float) -> list:
    """按采集描述构造一批探头：单探头取 '*' 请求的分位（仅混线档案），
    批探头的两个分位数分别取该 lane 的 check_profiles 两项（先本线后全局）。"""
    specs = []
    requests = doc.get("requests", [])
    profiles = doc.get("check_profiles", {})
    probe = doc.get("probe")
    if probe is not None:
        pglob = next((p for lane, n, w, p in requests
                      if lane == "*" and n == now), None)
        if pglob is not None:
            wid, lo, hi = probe
            specs.append(ProbeSpec(str(wid), "*",
                                   Bounds(parse_bound(lo), parse_bound(hi)),
                                   None, float(pglob)))
    for wid, lane, lo, hi in doc.get("probe_batch", []):
        p_own, p_glob = profiles[lane]
        specs.append(ProbeSpec(str(wid), str(lane),
                               Bounds(parse_bound(lo), parse_bound(hi)),
                               float(p_own), float(p_glob)))
    return specs


def run_capture(doc: dict) -> Engine:
    """重放采集时间线，返回引擎（可继续查询界、消费状态与索引活性空间）。"""
    requests = doc.get("requests", [])
    retention = max((w for _, _, w, _ in requests), default=None)
    eng = Engine(capacity=int(doc.get("active_cells", 1024)),
                 refinements=doc.get("refinements", {}),
                 block_read_limit=int(doc.get("block_read_limit", 0)),
                 check_profiles=doc.get("check_profiles", {}),
                 drift_band=tuple(doc.get("drift_band", (-INF, INF))),
                 retention=retention)
    eng.load([parse_row(r) for r in doc.get("rows", [])])
    for ev in doc.get("timeline", []):
        kind = ev[0]
        if kind == "calibrate":
            now = ev[1]
            eng.calibrate(now, [(l, w, p) for l, n, w, p in requests if n == now])
        elif kind == "clip":
            eng.evaluate_batch(specs_from_doc(doc, ev[1]), ev[1])
        elif kind == "correct-weight":
            eng.correct_weight(str(ev[1]), int(ev[2]))
        elif kind == "resolve":
            eng.resolve(str(ev[1]))
        elif kind == "expire":
            now = ev[1]
            eng.expire(now)
            queries = [(l, w, p) for l, n, w, p in requests if n == now]
            if queries:
                eng.calibrate(now, queries)
        elif kind == "rejudge":
            eng.rejudge(str(ev[1]))
        else:
            raise ValueError(f"未知时间线事件 {kind!r}")
    return eng


def verify_consistent(partial: dict, full: dict) -> list:
    """核对部分补读与全量可读档的对应：凡部分补读下已决的结论，全量下必须
    相同。返回不一致的 key（应为空）。"""
    bad = []

    def decision_of(x):
        return x.decision if isinstance(x, Decision) else x[0]

    for key, p in partial.items():
        if decision_of(p) == PENDING:
            continue
        if decision_of(p) != decision_of(full[key]):
            bad.append(key)
    return bad


def to_plain(x):
    """把报告里的数据类与特殊浮点转成可 JSON 序列化的结构。"""
    if is_dataclass(x) and not isinstance(x, type):
        return {k: to_plain(v) for k, v in asdict(x).items()}
    if isinstance(x, dict):
        return {str(k): to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_plain(v) for v in x]
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
    return x


def main():
    parser = argparse.ArgumentParser(description="重放采集时间线并输出截尾判定报告")
    parser.add_argument("capture", help="采集描述 JSON（如 samples/capture.json）")
    args = parser.parse_args()
    doc = json.loads(Path(args.capture).read_text(encoding="utf-8"))
    eng = run_capture(doc)
    print(json.dumps(to_plain(eng.report()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
