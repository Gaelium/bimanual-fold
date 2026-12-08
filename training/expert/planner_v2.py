"""Expert v2: expert v1's full-mesh planner with each grasp given to an arm that can do it (spec 8; decision 051).

What it keeps from v1 (training/expert/planner.py at ea36b97, unchanged and pinned by training/executor/run.py):
decision 042's full-mesh planning (Connor accepted it), its fold sequence ("band": left side x = -W/4, right side
x = +W/4, hem y = 0, the side-fold places folded back into the band [-W/4, W/4]), its support grasps, its mirror places,
its lift (`lift_ratio` x half the pick-place distance), its re-planning after every step (residual, redo, re-check), its
corrections and its 12-step limit. Everything is read from the cloth as it lies, in the start frame, as in v1.

What changes, and why (decision 051; the full-arm executor's audits `20261207-072854-D-executor-audit` and
`20261207-120950-D-executor-audit` found v1 out of reach at step 1 in every episode):

1. **Who grasps what.** Decision 028's assignment sends the far arm to the far hem corner, 0.51-0.66 m from its base;
   no pick pose exists there. A grasp goes to an arm that can do it: first decision 007's reach (the 45 deg pinch's
   0.12-0.50 m from the arm's base, both the pick and the place), then the executor's own feasibility
   (`Executor.arm_plan`: the grasp-pose search, the IK paths, the single-arm table and self checks, Connor's pinch
   rule). The planner never assumes a margin, a tilt or a reach of its own beyond decision 007's prefilter: it asks.
2. **Side folds by their own arm, one grasp per step.** Each side's cloth lies 0.46 m or more from the other arm's
   base in x alone, so a side fold is its own arm's, one grasp at a time: the grasp with the larger support score
   first (v1's `d +/- end_weight x along`: the sleeve or the top of the side, usually), then the other on the next
   step, as v1's re-planning reads the cloth again. A side fold may take `max_attempts` steps (4 here, 3 in v1).
   The other arm is tried for a grasp only when its own arm cannot do it. With `V2Config.paired_sides` (candidate 3's
   option, decision 051; off by default) the two side folds are one fold of two lines ("sides"): each side with its
   own arm in the same step (a side already within `redo_fraction` left out), checked from park as the hem's two
   arms are (item 6), else the grasp with the larger score alone; then the hem fold.
3. **Yaw from the executor's feasibility.** v1's yaw points the closing axis from the pick toward the cloth's centroid
   (decision 028), so the jaw volume covers cloth. v2 asks the executor's grasp-pose search at v1's yaw, then turned
   by YAW_OFFSETS_DEG (smallest turn first; the yaw probe of `20261207-120950-D-executor-audit` found every hem pick
   that failed at v1's yaw feasible turned), keeps the first MAX_YAWS with a pick pose, and asks the full plan only for
   those (at a place with a place-and-rise pose, `Executor.place_poses`), at most MAX_QUERIES times; the first the
   executor plans is taken. The tilt is the executor's own search (decision 045: top-down, then decision 031's pick
   pitches; spec 8's primitive has no tilt field).
4. **Lift within reach.** v1's lift (`lift_ratio` 0.8 x half the pick-place distance: 0.2 m over a hem fold) was set
   for floating grippers; when the executor cannot follow the carry at it (stage "carry" or "joint_carry"), the same
   pick, place and yaw are asked at LOWER_LIFT_RATIOS, in order.
5. **Places within reach.** A place the arm cannot reach (v1's band places for the sleeves lie about 0.49 m from the
   side's own base) is pulled back toward the pick along the pick-place line, PLACE_PULL_M at a time, while it stays
   at least `tol_m` across the fold line (the fold still folds; for a side fold the place stays in the band).
   With `V2Config.place_rise_first` (candidate 2, decision 051) the executor keeps only place poses whose rise has a
   top (`Executor.place_rise_first`): at the side folds' band places the first two poses it found had none.
6. **The hem fold with both arms at once** (Gate A's reading, decision 020): left arm the left corner, right arm the
   right corner, each chosen as above, then the two-arm plan checked with the executor (`Executor.plan` from park:
   arm-arm clearance, both arms' segments). If the two cannot run at once the step falls back to one arm (the corner
   with the larger support score), recorded as `hem_both: false` with the reason.
7. **Visible grasp vertices.** Among the vertices within VISIBLE_RADIUS_M (in the table plane) of a support point whose
   support score is within VISIBLE_SCORE_M of it, the highest one is grasped (the top layer at that spot), so the
   grasped point is the one a camera would see (Connor's answer 3, decision 047; the rate is reported, not gated).
8. **Re-planning on the executor's reports** (decision 045's hook, `step_infeasible`): a two-arm step that cannot be
   planned is retried with one arm; a one-arm step's (arm, vertex) is set aside for this fold and the fold is planned
   again; if nothing is left, the planner moves on to the next fold.

Privileged inputs as v1 (the cloth's vertices, the rest shape, the start pose). It never reads the grasp noise, the
material, the servo draws or the seed. Each planning query is logged (`queries`, `query_wall_s`) per step.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from training.expert.planner import EDGES, Line, Planner, PlannerConfig
from training.expert.primitive import ARMS, Action, ArmAction
from training.garment import flat_shirt as fs

SIDES_PAIR = ("left_side", "right_side")  # V2Config.paired_sides: one fold of both lines, one arm each (in ARMS order)
YAW_OFFSETS_DEG = (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)
REACH_M = (0.12, 0.50)  # decision 007: one arm's reach from its pan axis, top-down 0.12 ... 45 deg pinch 0.50 m
PLACE_PULL_M = 0.02
MAX_PULLS = 12
MAX_QUERIES = 16  # the executor's full plans per grasp and arm
MAX_YAWS = 6  # yaws with a pick pose kept per grasp and arm (smallest turn first)
LOWER_LIFT_RATIOS = (0.5, 0.3)  # asked, in order, after v1's lift_ratio when the executor cannot follow the carry
VISIBLE_RADIUS_M = 0.015
VISIBLE_SCORE_M = 0.005


@dataclass(frozen=True)
class V2Config:
    """Expert v2's own settings (v1's are `PlannerConfig`)."""

    yaw_offsets_deg: tuple = YAW_OFFSETS_DEG
    reach_m: tuple = REACH_M
    place_pull_m: float = PLACE_PULL_M
    max_pulls: int = MAX_PULLS
    max_queries: int = MAX_QUERIES
    max_yaws: int = MAX_YAWS
    lower_lift_ratios: tuple = LOWER_LIFT_RATIOS
    visible_radius_m: float = VISIBLE_RADIUS_M
    visible_score_m: float = VISIBLE_SCORE_M
    hem_both: bool = True
    place_rise_first: bool = False  # the executor keeps only place poses whose rise has a top (decision 051)
    paired_sides: bool = False  # the two side folds in one step, one arm each (decision 051, candidate 3's option)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["yaw_offsets_deg"] = list(self.yaw_offsets_deg)
        d["reach_m"] = list(self.reach_m)
        d["lower_lift_ratios"] = list(self.lower_lift_ratios)
        return d


def v2_planner_config(**kw) -> PlannerConfig:
    """v1's settings with v2's attempts per fold (4: a one-arm side fold takes two grasps)."""
    return PlannerConfig(**{"max_attempts": 4, **kw})


def base_xy() -> dict[str, np.ndarray]:
    from training.executor.scene import load_manifest

    return {r["id"]: np.asarray(r["basePosition"][:2], float) for r in load_manifest()["robots"]}


class PlannerV2(Planner):
    """v1's planner (`next_action`, re-checks, corrections) with v2's `plan_fold` (module docstring)."""

    version = "v2"

    def __init__(self, mesh, cfg, pcfg: PlannerConfig, ex, vcfg: V2Config = V2Config()):
        super().__init__(mesh, cfg, pcfg)
        self.ex = ex
        self.v = vcfg
        self.bases = base_xy()
        self.park7 = {s: np.r_[ex.park[s], 0.0] for s in ARMS}
        self.banned: dict[str, set] = {}  # fold label -> {(arm, vertex)} the executor refused (step_infeasible)
        self._last: dict | None = None  # the state and fold of the last action (for step_infeasible)
        self.queries = 0
        self.query_wall_s = 0.0
        self._obs = None  # the observation `choose`'s answers belong to (next_action's steps and cloth)
        self._answers: dict = {}  # choose's answers for this observation: one cloth state asks each grasp once
        if vcfg.paired_sides:  # the band's two side folds as one fold of two lines, one arm each; then the hem
            self.folds = [SIDES_PAIR, ("hem_up",)]

    def fold_name(self, names: tuple[str, ...]) -> str:
        return "sides" if tuple(names) == SIDES_PAIR else super().fold_name(names)

    # -- grasps ------------------------------------------------------------------------------------------------------
    def support(self, xs: np.ndarray, xw: np.ndarray, line: Line) -> list[dict]:
        """v1's support grasps (`support_grasps`' rule) with their scores, each moved to the highest vertex near it
        (module docstring, item 7); ordered by score, largest first."""
        p = self.p
        d = line.past(xs)
        cand = np.flatnonzero(d > p.tol_m)
        if cand.size == 0:
            return []
        along = xs[cand, 1 - line.axis]
        s_lo = d[cand] - p.end_weight * along
        s_hi = d[cand] + p.end_weight * along
        lo, hi = int(np.argmax(s_lo)), int(np.argmax(s_hi))
        ends = [("lo", cand[lo], float(s_lo[lo]), s_lo), ("hi", cand[hi], float(s_hi[hi]), s_hi)]
        if cand[lo] == cand[hi] or float(np.linalg.norm(xs[cand[lo], :2] - xs[cand[hi], :2])) < p.min_separation_m:
            k = int(np.argmax(d[cand]))
            ends = [("one", cand[k], float(d[cand][k]), d[cand])]
        out = []
        for end, v, score, sc in ends:
            near = cand[(np.linalg.norm(xs[cand, :2] - xs[v, :2], axis=1) <= self.v.visible_radius_m)
                        & (sc >= score - self.v.visible_score_m)]
            top = int(near[np.argmax(xw[near, 2])]) if near.size else int(v)
            out.append({"end": end, "vertex": top, "support_vertex": int(v), "score": score})
        return sorted(out, key=lambda g: -g["score"])

    def _reach_ok(self, arm: str, xy) -> bool:
        r = float(np.linalg.norm(np.asarray(xy, float) - self.bases[arm]))
        return self.v.reach_m[0] <= r <= self.v.reach_m[1]

    def _pulls(self, line: Line, pick_s: np.ndarray, place_s: np.ndarray) -> list[np.ndarray]:
        """The place, then pulled toward the pick PLACE_PULL_M at a time while it stays tol_m across the line."""
        out = [place_s]
        u = pick_s - place_s
        n = float(np.linalg.norm(u))
        if n < 1e-9:
            return out
        u = u / n
        for k in range(1, self.v.max_pulls + 1):
            q = place_s + u * self.v.place_pull_m * k
            if line.past(q[None, :])[0] > -self.p.tol_m:
                break
            out.append(q)
        return out

    def choose(self, arm: str, xw: np.ndarray, v: int, line: Line, place_s: np.ndarray, yaw0: float) -> dict | None:
        """The first (place, yaw) the executor can plan for this arm and grasp vertex, else None (module docstring):
        the yaws with a pick pose (the executor's grasp-pose search, smallest turn first, at most `max_yaws`), then
        along the place's pulls, each such yaw whose place has a place-and-rise pose (`Executor.place_poses`), then the
        executor's full plan (at most `max_queries`). `self._reasons` counts why each candidate failed, for this arm."""
        key = (arm, int(v), tuple(np.round(np.asarray(place_s, float), 6)), round(float(yaw0), 6), line.name)
        if key in self._answers:  # the same cloth asked again (a later fold or correction): the same answer
            ans, reasons = self._answers[key]
            self._reasons = dict(reasons)
            return dict(ans) if ans is not None else None
        ans = self._choose(arm, xw, v, line, place_s, yaw0)
        self._answers[key] = (dict(ans) if ans is not None else None, dict(self._reasons))
        return ans

    def _choose(self, arm: str, xw: np.ndarray, v: int, line: Line, place_s: np.ndarray, yaw0: float) -> dict | None:
        ex = self.ex
        reasons: dict[str, int] = {}
        self._reasons = reasons

        def why(k: str) -> None:
            reasons[k] = reasons.get(k, 0) + 1

        pick_w = xw[v, :2]
        if not self._reach_ok(arm, pick_w):
            why("reach:pick")
            return None
        pick = (float(pick_w[0]), float(pick_w[1]))
        pick_s = self.f.to_shirt(xw[[v]])[0, :2]
        n_q = 0
        t0 = time.perf_counter()
        try:
            yaws = []
            for dy in self.v.yaw_offsets_deg:
                yaw = math.atan2(math.sin(yaw0 + math.radians(dy)), math.cos(yaw0 + math.radians(dy)))
                picks, tried = ex._pick_candidates(arm, pick, yaw)
                if picks:
                    yaws.append((dy, yaw))
                    if len(yaws) >= self.v.max_yaws:
                        break
                else:  # the executor's own reading of the refusal (decision 048, 051)
                    rule = [t["pinch"].get("refusal", "pinch_rule") for t in tried
                            if t.get("pinch") and t.get("feasible_without_rule")]
                    why("pick" if not rule else ("pick:post_margin" if set(rule) == {"post_margin"} else "pick:pinch_rule"))
            if not yaws:
                return None
            for k, pl_s in enumerate(self._pulls(line, pick_s, place_s)):
                place_w = self.f.to_world(pl_s)[0]
                if not self._reach_ok(arm, place_w):
                    why("reach:place")
                    continue
                place = (float(place_w[0]), float(place_w[1]))
                half = 0.5 * float(np.linalg.norm(place_w - pick_w))
                ratios = (self.p.lift_ratio, *[r for r in self.v.lower_lift_ratios if r < self.p.lift_ratio])
                for dy, yaw in yaws:
                    if not ex.place_poses(arm, place, yaw):
                        why("place")
                        continue
                    for lr in ratios:  # v1's lift, then lower only while the carry is what fails
                        if n_q >= self.v.max_queries:
                            why("budget")
                            return None
                        n_q += 1
                        lift = lr * half
                        res = ex.arm_plan(arm, pick, place, yaw, lift)
                        if not isinstance(res, dict):
                            return {"arm": arm, "vertex": int(v), "pick_w": pick_w, "place_w": place_w,
                                    "place_s": pl_s, "yaw": yaw, "yaw_offset_deg": dy, "lift": lift, "lift_ratio": lr,
                                    "pull_m": k * self.v.place_pull_m, "tilt_deg": res.tilt_deg, "queries": n_q}
                        why(f"{res['reason']}:{res.get('stage')}")
                        if res.get("stage") not in ("carry", "joint_carry"):
                            break
            return None
        finally:
            self.queries += n_q
            self.query_wall_s += time.perf_counter() - t0

    # -- one fold step -----------------------------------------------------------------------------------------------
    def plan_fold(self, xw: np.ndarray, names: tuple[str, ...], label: str, band: bool) -> Action | None:
        xw = np.asarray(xw, dtype=float)
        xs = self.f.to_shirt(xw)
        centroid = xw[:, :2].mean(axis=0)
        banned = self.banned.get(label, set())
        q0, w0 = self.queries, self.query_wall_s
        note: dict = {"lines": list(names), "grasps": {}, "planner": "v2", "tried": []}
        line = self.f.lines[names[0]]

        def place_of(v: int, ln: Line = line) -> np.ndarray:
            ps = ln.mirror(xs[v, :2])
            if band and ln.axis == 0 and ln.name in ("left_side", "right_side"):
                ps = np.array([fs._fold_into_band(float(ps[0]), self.f.rect.xmin, self.f.rect.xmax), ps[1]])
            return ps

        def yaw_of(v: int) -> float:
            inward = centroid - xw[v, :2]
            return math.atan2(inward[1], inward[0]) if np.linalg.norm(inward) > 1e-6 else 0.0

        def try_arms(g: dict, arms: list[str], ln: Line = line) -> dict | None:
            for arm in arms:
                if (arm, g["vertex"]) in banned:
                    continue
                c = self.choose(arm, xw, g["vertex"], ln, place_of(g["vertex"], ln), yaw_of(g["vertex"]))
                note["tried"].append({"arm": arm, "vertex": g["vertex"], "end": g["end"], "line": ln.name,
                                      "ok": c is not None, "reasons": dict(getattr(self, "_reasons", {}))})
                if c is not None:
                    c.update(g)
                    c["line"] = ln
                    return c
            return None

        chosen: dict[str, dict] = {}
        if len(names) > 1:
            if tuple(names) != SIDES_PAIR or not self.v.paired_sides:
                return None  # sequence sleeves_first's sleeve pair (not v2's sequence)
            # the two side folds at once: each side with its own arm (the other side's cloth is out of its reach),
            # a side already within redo_fraction left out; then the pair checked from park as the hem's two arms
            active = [n for n in SIDES_PAIR if self.residual(xs, (n,)) > self.p.redo_fraction]
            if not active:
                return None  # both sides already within redo_fraction: nothing to ask
            for n, arm in zip(SIDES_PAIR, ARMS):
                ln = self.f.lines[n]
                if n not in active:
                    continue
                for g in self.support(xs, xw, ln):
                    c = try_arms(g, [arm], ln)
                    if c is not None:
                        chosen[arm] = c
                        break
            if len(chosen) == 2:
                act = self._action(chosen, line, label, note, xs)
                plan = self.ex.plan(act, self.park7)
                if plan.ok:
                    note["pair_both"] = True
                    return self._finish(note, q0, w0, act)
                note["pair_both"] = False
                note["pair_both_reason"] = {k: plan.infeasible.get(k) for k in ("reason", "segment", "kind", "arms")
                                            if k in plan.infeasible}
                best = max(chosen.values(), key=lambda c: c["score"])
                chosen = {best["arm"]: best}
            elif len(chosen) == 1:
                note["pair_both"] = False
                note["pair_both_reason"] = "one arm has no plan for its side"
            return self._finish(note, q0, w0, self._action(chosen, line, label, note, xs) if chosen else None, label)
        grasps = self.support(xs, xw, line)
        if not grasps:
            return None
        if line.axis == 1 and len(grasps) == 2:  # the hem fold (or a top/bottom correction): both arms at once
            by_x = sorted(grasps, key=lambda g: xs[g["vertex"], 0])
            for arm, g in zip(ARMS, by_x):  # v1's rule: left arm the lower-x grasp, right arm the other
                c = try_arms(g, [arm])
                if c is not None:
                    chosen[arm] = c
            if len(chosen) == 2:
                act = self._action(chosen, line, label, note, xs)
                plan = self.ex.plan(act, self.park7)
                if plan.ok:
                    note["hem_both"] = True
                    return act
                note["hem_both"] = False
                note["hem_both_reason"] = {k: plan.infeasible.get(k) for k in ("reason", "segment", "kind", "arms")
                                           if k in plan.infeasible}
                best = max(chosen.values(), key=lambda c: c["score"])
                chosen = {best["arm"]: best}
            elif len(chosen) == 1:
                note["hem_both"] = False
                note["hem_both_reason"] = "one arm has no plan for its corner"
            else:
                for g in grasps:  # neither corner by its own arm: either arm, one grasp
                    c = try_arms(g, list(ARMS))
                    if c is not None:
                        chosen = {c["arm"]: c}
                        break
        else:  # a side fold (or a left/right correction), or a single grasp: one grasp, its own arm first
            own = "left" if (line.axis == 0 and line.side < 0) or (line.axis == 1 and xs[grasps[0]["vertex"], 0] < 0) \
                else "right"
            order = [own] + [a for a in ARMS if a != own]
            for g in grasps:
                c = try_arms(g, order)
                if c is not None:
                    chosen = {c["arm"]: c}
                    break
        return self._finish(note, q0, w0, self._action(chosen, line, label, note, xs) if chosen else None, label)

    def _finish(self, note: dict, q0: int, w0: float, act: Action | None, label: str | None = None) -> Action | None:
        """The fold's queries into its note; no action is logged as a fold the executor could not plan."""
        note["queries"] = self.queries - q0
        note["query_wall_s"] = round(self.query_wall_s - w0, 2)
        if act is None:
            self.log.append({"fold": label, "v2": "no grasp the executor can plan", "tried": note["tried"],
                             "queries": note["queries"]})
        return act

    def _action(self, chosen: dict[str, dict], line: Line, label: str, note: dict, xs: np.ndarray) -> Action:
        arms: dict[str, ArmAction] = {}
        for arm, c in chosen.items():
            ln = c.get("line", line)
            arms[arm] = ArmAction(True, (float(c["pick_w"][0]), float(c["pick_w"][1])), float(c["yaw"]), "pinch",
                                  (float(c["place_w"][0]), float(c["place_w"][1])), float(c["lift"]))
            note["grasps"][arm] = {"vertex": int(c["vertex"]), "support_vertex": int(c["support_vertex"]),
                                   "end": c["end"], "line": ln.name, "score": c["score"],
                                   "pick_shirt": [float(v) for v in xs[c["vertex"], :2]],
                                   "place_shirt": [float(v) for v in c["place_s"]], "pull_m": c["pull_m"],
                                   "yaw_offset_deg": c["yaw_offset_deg"], "tilt_deg": c["tilt_deg"],
                                   "lift_ratio": c["lift_ratio"],
                                   "past_m": float(ln.past(xs[[c["vertex"]]])[0])}
        for a in ARMS:
            arms.setdefault(a, ArmAction())
        act = Action(arms, label=label, note=note)
        act.validate()
        return act

    # -- the policy --------------------------------------------------------------------------------------------------
    def next_action(self, xw: np.ndarray, steps_taken: int) -> Action:
        obs = (int(steps_taken), float(np.asarray(xw, float).sum()))
        if obs != self._obs:
            self._obs, self._answers = obs, {}
        act = super().next_action(xw, steps_taken)
        if "sides" in self.phase_end:  # the pair ends both side folds (decision 045's layering reads them by name)
            for n in SIDES_PAIR:
                self.phase_end.setdefault(n, self.phase_end["sides"])
        self._last = {"x": np.asarray(xw, float), "steps": int(steps_taken), "action": act}
        return act

    def step_infeasible(self, action: Action, report: dict):
        """Decision 045's hook (module docstring, item 8)."""
        self.log.append({"infeasible": {k: report.get(k) for k in ("reason", "stage", "segment", "kind", "arms", "arm")},
                         "label": action.label})
        if self._last is None:
            return None
        acting = action.acting
        if len(acting) == 2:  # two arms that cannot run at once: the corner with the larger score alone
            g = (action.note or {}).get("grasps") or {}
            keep = max(acting, key=lambda a: (g.get(a) or {}).get("score", 0.0))
            arms = {a: (action.arms[a] if a == keep else ArmAction()) for a in ARMS}
            note = dict(action.note or {})
            key = "pair_both" if action.label == "sides" else "hem_both"
            note[key] = False
            note[f"{key}_reason"] = {k: report.get(k) for k in ("reason", "segment", "kind") if k in report}
            return Action(arms, label=action.label, note=note)
        for a in acting:
            v = ((action.note or {}).get("grasps") or {}).get(a, {}).get("vertex")
            self.banned.setdefault(action.label, set()).add((a, v))
        # plan the same fold again without what the executor refused; the attempt it used is given back
        names = tuple((action.note or {}).get("lines") or ())
        if not names:
            return None
        band = self.p.sequence in ("band", "sleeves_first")
        nxt = self.plan_fold(self._last["x"], names, action.label,
                             band and not action.label.startswith("correct_"))
        if nxt is not None:
            return nxt
        # nothing left for this fold: it ends as it lies (as v1 ends a fold with no grasp), and the planner goes on
        self.log.append({"fold": action.label, "v2": "every grasp refused: the fold is left as it is"})
        if not action.label.startswith("correct_"):
            cur = self.fold_name(self.folds[self.fold_i]) if self.fold_i < len(self.folds) else None
            if action.label == cur:
                self.attempts = self.p.max_attempts
            self.total_attempts[action.label] = self.p.max_attempts  # no re-check redoes it either
        return self.next_action(self._last["x"], self._last["steps"])


def make_factory(pcfg: PlannerConfig | None = None, vcfg: V2Config = V2Config(), memo: int = 64):
    """planner_factory for `training.executor.episode.run_full_arm_episode`: expert v2 with the episode's executor."""
    pcfg = v2_planner_config() if pcfg is None else pcfg

    def factory(mesh, cfg, ex):
        ex.enable_memo(memo)
        ex.place_rise_first = bool(vcfg.place_rise_first)
        return PlannerV2(mesh, cfg, pcfg, ex, vcfg)

    return factory


__all__ = ["PlannerV2", "V2Config", "make_factory", "v2_planner_config", "EDGES"]
