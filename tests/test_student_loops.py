"""The rollout loop (training/student/rollout.py) and the imitation and DAgger loop (dagger.py) on fakes: who acts, who
labels, what the student sees, the step limit, infeasible steps, the mixing stream, round order, the stop when success
stops improving, decision 043's stop and exclusion on every round, and held-out seeds refused before anything runs.
The real path (render, pipeline, cloth) runs in the smoke run of `python -m training.student.smoke`, not here."""

from __future__ import annotations

import json

import numpy as np
import pytest

from real.depth.grid import DEFAULT_GRID
from real.loop.policy import LoopObservation
from training.expert.primitive import MAX_STEPS, Action, ArmAction, done
from training.seeds import HELDOUT_PATH
from training.student import dagger as DG
from training.student import dataset as D
from training.student import rollout as RO
from training.student import stretch_rule as SR
from training.student import train as T

NY, NX = DEFAULT_GRID.shape


def step_action(k: int, mode: str = "pinch") -> Action:
    x = -0.2 + 0.02 * k
    return Action({"left": ArmAction(True, (x, -0.1), 0.3, mode, (x + 0.1, -0.1), 0.04), "right": ArmAction()},
                  label=f"fold{k}")


class FakeFrame:
    def __init__(self, success: bool = True):
        self.success = success

    def metric(self, x, steps):
        return {"iou": 0.8 if self.success else 0.3, "success": self.success, "steps": steps}


class FakeExpert:
    """Three steps then done; counts its calls (it is stateful like v1's Planner)."""

    def __init__(self, n: int = 3, success: bool = True):
        self.n, self.calls = n, 0
        self.f = FakeFrame(success)

    def next_action(self, x, k):
        self.calls += 1
        return done("expert done") if k >= self.n else step_action(k)


class FakeEnv(RO.Env):
    """`infeasible_at`: the executor refuses that step and asks nobody; `replan_at`: it refuses that step and asks the
    acting policy (`step_infeasible`, decision 045's hook), then runs its answer in the step's place (FullArmEnv's rule)."""

    name = "fake"

    def __init__(self, infeasible_at: int | None = None, stretch: float = 1.1, replan_at: int | None = None):
        self.n_steps, self.ran, self.infeasible_at, self.s = 0, [], infeasible_at, stretch
        self.replan_at, self.refused = replan_at, None
        self.x = np.zeros((50, 3))

    def start(self):
        return True

    def stretch(self):
        return self.s

    def positions(self):
        return self.x + self.n_steps

    def joints(self):
        return {"left": np.zeros(7), "right": np.ones(7)}

    def step(self, action, hook):
        """(step record, the action that ran: None when nothing ran)."""
        replanned = 0
        if self.n_steps in (self.infeasible_at, self.replan_at):
            report = {"reason": "ik"}
            answer = None
            if self.n_steps == self.replan_at and hasattr(hook, "step_infeasible"):
                answer = hook.step_infeasible(action, report)
            if answer is None:
                self.refused = report
                return {"ok": True, "ran": False, "infeasible": report}, None
            if answer.done:
                return {"ok": True, "ran": False, "done_label": answer.label}, answer
            action, replanned = answer, 1
        self.ran.append(action)
        self.n_steps += 1
        return {"ok": True, "rest_stretch": self.s, **({"replanned": replanned} if replanned else {})}, action

    def finish(self, ok):
        return {"ok": ok, "final_rest_stretch": self.s, "finite": True, "exploded": False, "warnings": {},
                "infeasible": self.refused}


def fake_observe(x, k, joints):
    g = np.zeros((2, NY, NX), np.float32)
    g[0, 10 + k, 10] = 1.0
    return LoopObservation(k, g, DEFAULT_GRID.to_dict(), {"index": k, "source": "fake"}, joints, {})


class FakeStudent:
    def __init__(self, never_done: bool = False):
        self.seen = []
        self.never_done = never_done

    def act(self, obs):
        assert isinstance(obs, LoopObservation)
        self.seen.append(obs)
        if not self.never_done and obs.step >= 2:
            return done("student done")
        return step_action(obs.step + 5, "scoop")


def heldout_first() -> int:
    d = json.loads(HELDOUT_PATH.read_text())
    return int(next(iter(d["sets"].values()))["seeds"][0])


# ---------------------------------------------------------------------------------------------------------------------
# The rollout loop
# ---------------------------------------------------------------------------------------------------------------------

def test_a_demonstration_is_the_experts_actions_labelled_by_themselves():
    env, ex = FakeEnv(), FakeExpert(3)
    ep = RO.run_episode(env, ex, fake_observe)
    assert [s.actor for s in ep.samples] == ["expert"] * 4 and ep.record["actors"] == ["expert"] * 4
    assert all(s.label is s.taken for s in ep.samples) and ep.samples[-1].label.done
    assert len(env.ran) == 3 and ep.record["steps_taken"] == 3 and ep.record["metric"]["success"]
    assert SR.classify({**ep.record, "seed": 1000}).clean


def test_in_a_student_episode_the_student_acts_on_the_observation_and_the_expert_labels():
    env, ex, st = FakeEnv(), FakeExpert(5), FakeStudent()
    ep = RO.run_episode(env, ex, fake_observe, st, beta=0.0, mix=RO.mixing_rng(1000, 1))
    assert [s.actor for s in ep.samples] == ["student"] * 3
    assert [s.label.label for s in ep.samples] == ["fold0", "fold1", "fold2"]  # the expert's labels at each state
    assert [s.taken.label for s in ep.samples[:2]] == ["fold5", "fold6"] and ep.samples[2].taken.done
    assert [a.label for a in env.ran] == ["fold5", "fold6"]
    assert ex.calls == 3 and len(st.seen) == 3
    assert all(o.frame["source"] == "fake" for o in st.seen)  # the student sees the observation, nothing else


def test_the_step_limit_ends_an_episode_at_twelve_steps():
    env, ex, st = FakeEnv(), FakeExpert(99), FakeStudent(never_done=True)
    ep = RO.run_episode(env, ex, fake_observe, st, beta=0.0, mix=RO.mixing_rng(1000, 1))
    assert env.n_steps == MAX_STEPS and len(ep.samples) == MAX_STEPS + 1 == D.MAX_FRAMES and ep.record["step_limit"]


def test_an_infeasible_step_ends_the_episode_unsuccessful():
    env, ex = FakeEnv(infeasible_at=1), FakeExpert(3)
    ep = RO.run_episode(env, ex, fake_observe)
    assert len(env.ran) == 1 and ep.record["metric"]["success"] is False
    # a step that never ran is not a step record (as the expert's runners keep it), so decision 043 reads the episode
    assert len(ep.record["steps"]) == 1 and ep.record["not_run"][0]["infeasible"] == {"reason": "ik"}
    assert SR.classify({**ep.record, "seed": 1000}).clean


def test_mixing_draws_come_from_the_seeds_own_stream():
    a = [RO.mixing_rng(1000, 1).random() for _ in range(2)]
    assert a[0] == a[1] and RO.mixing_rng(1000, 2).random() != a[0] and RO.mixing_rng(1001, 1).random() != a[0]
    with pytest.raises(ValueError):
        RO.mixing_rng(heldout_first(), 1)
    ep = RO.run_episode(FakeEnv(), FakeExpert(9), fake_observe, FakeStudent(never_done=True), beta=0.5,
                        mix=RO.mixing_rng(1000, 3))
    ep2 = RO.run_episode(FakeEnv(), FakeExpert(9), fake_observe, FakeStudent(never_done=True), beta=0.5,
                         mix=RO.mixing_rng(1000, 3))
    assert ep.record["actors"] == ep2.record["actors"] and {"expert", "student"} <= set(ep.record["actors"])
    with pytest.raises(ValueError):
        RO.run_episode(FakeEnv(), FakeExpert(), fake_observe, FakeStudent(), beta=0.5)
    ev = RO.run_episode(FakeEnv(), FakeExpert(), fake_observe, FakeStudent(), beta=0.0, label_only=True)
    assert ev.samples == [] and ev.record["actors"] == ["student"] * 3  # an evaluation episode: no labels, no draws
    with pytest.raises(ValueError):
        RO.run_episode(FakeEnv(), FakeExpert(), fake_observe, None, beta=0.0, mix=RO.mixing_rng(1000, 1))


def test_the_floating_executor_runs_a_scoop_as_a_pinch():
    a, changed = RO.as_pinch(step_action(1, "scoop"))
    assert changed == ["left"] and a.arms["left"].mode == "pinch" and a.arms["left"].pick == step_action(1).arms["left"].pick
    b, none = RO.as_pinch(step_action(1))
    assert none == [] and b.arms["left"].mode == "pinch"


class Answers:
    """A policy's decision 045 hook: answers an infeasible step with `answer(k)` (None: no answer; "done": done)."""

    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def step_infeasible(self, action, report):
        self.asked.append((action.label, report))
        a = self.answer
        return None if a is None else (done("answered done") if a == "done" else step_action(40 + len(self.asked)))


class AnsweringExpert(FakeExpert, Answers):
    def __init__(self, n, answer):
        FakeExpert.__init__(self, n)
        Answers.__init__(self, answer)


class AnsweringStudent(FakeStudent, Answers):
    def __init__(self, answer):
        FakeStudent.__init__(self)
        Answers.__init__(self, answer)


def fake_keypoints(x):
    """Keypoint labels of a fake state: ten points that move with it, the first five seen."""
    xyz = np.zeros((10, 3)) + float(x[0, 0]) * 0.01 + np.arange(10)[:, None] * 0.02
    return xyz, np.arange(10) < 5


def test_the_recorded_action_is_the_one_that_ran_after_a_replan():
    """FullArmEnv's rule: an infeasible step goes to the acting policy, whose answer runs in its place. The sample keeps
    the answer that ran, not the refused action; the expert's label at the state is the student's teacher, unchanged."""
    env, ex, st = FakeEnv(replan_at=1), FakeExpert(5), AnsweringStudent("act")
    ep = RO.run_episode(env, ex, fake_observe, st, beta=0.0, mix=RO.mixing_rng(1000, 1))
    assert [a.label for a in env.ran] == ["fold5", "fold41"] and st.asked[0][0] == "fold6"
    assert [s.taken.label for s in ep.samples] == ["fold5", "fold41", "student done"]
    assert [s.outcome for s in ep.samples] == ["ran", "ran", "ran"]
    assert [s.label.label for s in ep.samples] == ["fold0", "fold1", "fold2"]  # the expert's labels
    ran = [s.taken for s in ep.samples if s.outcome == "ran" and not s.taken.done]
    assert [a.label for a in ran] == [a.label for a in env.ran]  # every recorded action that ran is the executor's


def test_when_the_expert_acts_its_answer_to_a_replan_is_its_demonstration():
    env, ex = FakeEnv(replan_at=1), AnsweringExpert(3, "act")
    ep = RO.run_episode(env, ex, fake_observe)
    assert [a.label for a in env.ran] == ["fold0", "fold41", "fold2"]
    assert [s.label.label for s in ep.samples] == ["fold0", "fold41", "fold2", "expert done"]
    assert all(s.label is s.taken for s in ep.samples)
    assert ep.record["expert_answers"] == [{"step": 1, "refused": "fold1", "ran": "fold41"}]


def test_a_refused_step_that_nothing_replaced_is_marked_as_not_run():
    env, ex, st = FakeEnv(replan_at=1), FakeExpert(5), AnsweringStudent(None)
    ep = RO.run_episode(env, ex, fake_observe, st, beta=0.0, mix=RO.mixing_rng(1000, 1))
    assert [s.outcome for s in ep.samples] == ["ran", "refused"] and ep.samples[1].taken.label == "fold6"
    assert len(env.ran) == 1 and ep.record["metric"]["success"] is False
    env, ex = FakeEnv(infeasible_at=1), FakeExpert(3)  # the expert acts and its step is refused: its label never ran
    ep = RO.run_episode(env, ex, fake_observe)
    assert [s.outcome for s in ep.samples] == ["ran", "refused"]


def test_an_infeasible_step_answered_with_done_records_the_done():
    env, ex = FakeEnv(replan_at=1), AnsweringExpert(3, "done")
    ep = RO.run_episode(env, ex, fake_observe)
    assert ep.samples[1].taken.done and ep.samples[1].label.done and ep.samples[1].outcome == "ran"
    assert ep.record["done"] == "answered done" and len(env.ran) == 1


def test_the_step_limit_marks_the_thirteenth_action_as_not_run():
    env, ex, st = FakeEnv(), FakeExpert(99), FakeStudent(never_done=True)
    ep = RO.run_episode(env, ex, fake_observe, st, beta=0.0, mix=RO.mixing_rng(1000, 1))
    assert [s.outcome for s in ep.samples] == ["ran"] * MAX_STEPS + ["step_limit"]


def test_the_outcome_and_the_keypoint_labels_reach_the_dataset(tmp_path):
    env, ex = FakeEnv(infeasible_at=2), FakeExpert(3)
    ep = RO.run_episode(env, ex, fake_observe, keypoints=fake_keypoints)
    ep.record["seed"] = 1000
    w = D.DatasetWriter(tmp_path / "ds", "t")
    w.add_episode(ep.record, ep.samples)
    w.close()
    z = D.Dataset(tmp_path / "ds").episode(0)
    assert z["outcome"].tolist() == [D.OUTCOME["ran"], D.OUTCOME["ran"], D.OUTCOME["refused"]]
    assert z["kp_xyz"].shape == (3, 10, 3) and z["kp_visible"].tolist() == [[True] * 5 + [False] * 5] * 3
    np.testing.assert_allclose(z["kp_xyz"][1], fake_keypoints(env.x + 1)[0], rtol=1e-6)
    arr = D.Dataset(tmp_path / "ds").training_arrays()
    assert D.pickplace_rows(arr).tolist() == [True, True, False]  # the expert's refused label is no demonstration
    assert arr["kp_xy"].shape == (3, 10, 2)


# ---------------------------------------------------------------------------------------------------------------------
# DAgger on a fake collector
# ---------------------------------------------------------------------------------------------------------------------

def make_collect(success_by_round: dict[int, float] | None = None, flagged: set[int] = frozenset(),
                 succeed: set[int] = frozenset()):
    """A collector that runs the fake episode loop (with keypoint labels): success from the round's script (or for the
    seeds in `succeed`), flagged seeds over the bar."""
    calls = []

    def collect(specs, onnx):
        calls.append((specs, onnx))
        out = []
        for j, sp in enumerate(specs):
            rate = (success_by_round or {}).get(sp.round_index, 1.0)
            ok = j < round(rate * len(specs)) or sp.seed in succeed
            st = FakeStudent() if sp.beta < 1.0 else None
            mix = RO.mixing_rng(sp.seed, sp.round_index) if sp.beta < 1.0 else None
            ep = RO.run_episode(FakeEnv(stretch=1.4 if sp.seed in flagged else 1.1), FakeExpert(3, ok), fake_observe,
                                st, sp.beta, mix, keypoints=fake_keypoints)
            ep.record["seed"] = sp.seed
            out.append(ep)
        return out

    return collect, calls


CFG = DG.DaggerConfig(width=4, train=T.TrainConfig(steps=2, batch_size=4, device="cpu"))


def test_round_zero_is_the_experts_and_each_later_round_the_students(tmp_path):
    collect, calls = make_collect({0: 1.0, 1: 0.25, 2: 0.5})
    res = DG.run([[1000, 1001], [1002, 1003, 1004, 1005], [1006, 1007, 1008, 1009]], collect, CFG, tmp_path,
                 SR.Ledger(SR.Counts(), {}, []), "test", log=lambda *a: None)
    assert [c[0][0].beta for c in calls] == [1.0, 0.0, 0.0]
    assert calls[0][1] is None and calls[1][1] is not None and calls[2][1] is not None and calls[1][1] != calls[2][1]
    assert [r.kept for r in res.rounds] == [2, 4, 4] and res.stopped == "rounds exhausted" and res.best_round == 2
    assert res.best_onnx() == (tmp_path / "round_02.onnx").read_bytes()
    assert [r.rule["kind"] for r in res.rounds] == ["expert", "dagger", "dagger"]
    agg = D.aggregate([D.Dataset(tmp_path / f"round_{i:02d}") for i in range(3)])
    assert set(agg["seed"].tolist()) == set(range(1000, 1010))
    assert json.loads((tmp_path / "dagger.json").read_text())["best_round"] == 2


def test_the_loop_stops_when_success_stops_improving(tmp_path):
    collect, calls = make_collect({0: 1.0, 1: 0.5, 2: 0.25, 3: 1.0})
    res = DG.run([[1000, 1001], [1002, 1003, 1004, 1005], [1006, 1007, 1008, 1009], [1010, 1011]], collect, CFG,
                 tmp_path, SR.Ledger(SR.Counts(), {}, []), "test", log=lambda *a: None)
    assert len(calls) == 3 and res.best_round == 1 and res.stopped.startswith("success did not improve")
    assert not (tmp_path / "round_03.onnx").exists()


def test_decision_043_excludes_and_stops_on_every_round(tmp_path):
    collect, calls = make_collect({}, flagged={1003})
    res = DG.run([[1000, 1001], [1002, 1003, 1004]], collect, CFG, tmp_path / "a", SR.Ledger(SR.Counts(), {}, []), "t",
                 log=lambda *a: None)
    assert res.rounds[1].kept == 2 and res.rounds[1].rule["chunk"]["flagged"] == 1 and not res.rounds[1].rule["stop"]
    assert 1003 not in D.Dataset(tmp_path / "a" / "round_01").training_arrays()["seed"].tolist()
    collect, calls = make_collect({}, flagged={1003, 1004})
    with pytest.raises(SR.StopAndAsk):
        DG.run([[1000, 1001], [1002, 1003, 1004], [1005]], collect, CFG, tmp_path / "b", SR.Ledger(SR.Counts(), {}, []),
               "t", log=lambda *a: None)
    blk = json.loads((tmp_path / "b" / "round_01" / "rule.json").read_text())
    assert blk["stop"] and blk["on"] == ["run", "cumulative"] and len(calls) == 2
    assert not (tmp_path / "b" / "round_02.onnx").exists()  # nothing is trained on a stopped round


def test_every_rounds_full_episode_records_are_kept(tmp_path):
    """Decision 043 item 4 keeps a flagged episode "in its run's raw output", and decision 050 keeps an expert's refused
    proposal in the episode record: each round writes every episode's whole record (kept and excluded alike), with the
    rule's verdict, to round_NN/records.jsonl (review round 2)."""
    collect, calls = make_collect({}, flagged={1003})
    DG.run([[1000, 1001], [1002, 1003, 1004]], collect, CFG, tmp_path, SR.Ledger(SR.Counts(), {}, []), "t",
           log=lambda *a: None)
    for i, seeds in ((0, [1000, 1001]), (1, [1002, 1003, 1004])):
        recs = [json.loads(x) for x in (tmp_path / f"round_{i:02d}" / "records.jsonl").read_text().splitlines()]
        assert [r["seed"] for r in recs] == seeds
        assert all("steps" in r and "metric" in r and "verdict" in r for r in recs)
    flagged = [r for r in recs if r["seed"] == 1003][0]
    assert flagged["verdict"]["flagged"] and flagged["verdict"]["excluded"]
    assert 1003 not in D.Dataset(tmp_path / "round_01").training_arrays()["seed"].tolist()


def test_the_best_round_is_chosen_on_the_rounds_kept_episodes_only(tmp_path):
    """Decision 043 item 4: a flagged or unstable episode is left out of every split used to choose a model. Round 1's
    flagged episode succeeds and its clean one fails (all: 1/2, kept: 0/1); round 2 succeeds on 1 of 4 clean ones. On
    every episode round 1 would be the best; on the kept ones round 2 is."""
    collect, calls = make_collect({0: 1.0, 1: 0.0, 2: 0.25}, flagged={1002}, succeed={1002})
    res = DG.run([[1000, 1001], [1002, 1003], [1004, 1005, 1006, 1007]], collect, CFG, tmp_path,
                 SR.Ledger(SR.Counts(), {}, []), "test", log=lambda *a: None)
    r1, r2 = res.rounds[1], res.rounds[2]
    assert r1.kept == 1 and r1.success == 0.5 and r1.success_kept == 0.0
    assert r2.success == r2.success_kept == 0.25 and res.best_round == 2 and res.stopped == "rounds exhausted"


def test_policy_1_learns_from_the_keypoint_labels_and_acts_in_the_next_round(tmp_path):
    """Spec 8 trains both policies: the same loop trains KeypointNet on the rounds' keypoint labels (behaviour cloning,
    then DAgger rounds with the keypoint student acting), and exports it to ONNX for the next round's collection."""
    import onnxruntime as ort

    from training.student import nets as N

    collect, calls = make_collect({0: 1.0, 1: 0.5})
    collect.policy_kind = "policy1"
    cfg = DG.DaggerConfig(width=4, policy="policy1", train=T.TrainConfig(steps=2, batch_size=4, device="cpu"))
    res = DG.run([[1000, 1001], [1002, 1003]], collect, cfg, tmp_path, SR.Ledger(SR.Counts(), {}, []), "test",
                 log=lambda *a: None)
    onnx = calls[1][1]
    assert onnx is not None and res.rounds[0].train["samples"] == 8
    names = [o.name for o in ort.InferenceSession(onnx, providers=["CPUExecutionProvider"]).get_outputs()]
    assert tuple(names) == N.KP_OUTPUTS
    with pytest.raises(ValueError):  # a collector that would run another policy's student
        DG.run([[1000], [1001]], make_collect()[0], cfg, tmp_path / "x", SR.Ledger(SR.Counts(), {}, []), "t")
    bare, _ = make_collect()
    bare.policy_kind = "policy1"

    def no_keypoints(specs, onnx):
        eps = bare(specs, onnx)
        for ep in eps:
            for smp in ep.samples:
                smp.keypoints = smp.keypoints_visible = None
        return eps

    no_keypoints.policy_kind = "policy1"
    with pytest.raises(ValueError, match="keypoint"):  # policy 1 needs every step's keypoint labels
        DG.run([[1000], [1001]], no_keypoints, cfg, tmp_path / "y", SR.Ledger(SR.Counts(), {}, []), "t",
               log=lambda *a: None)
    assert DG.pool_collect(1, "policy1").policy_kind == "policy1" and DG.pool_collect(1).policy_kind == "policy2"
    with pytest.raises(ValueError):
        DG.pool_collect(1, "expert")


def test_a_recorded_stop_blocks_a_new_run_until_answered(tmp_path):
    collect, calls = make_collect()
    stopped = SR.Ledger(SR.Counts(), {}, ["earlier-run"])
    with pytest.raises(SR.StopAndAsk):
        DG.run([[1000], [1001]], collect, CFG, tmp_path / "a", stopped, "t")
    assert calls == []
    DG.run([[1000], [1001]], collect, CFG, tmp_path / "b", stopped, "t", answered_by="journal 2026-12-07", log=lambda *a: None)
    assert len(calls) == 2


@pytest.mark.parametrize("bad", [heldout_first(), 20500, -3])
def test_no_held_out_seed_reaches_a_round(tmp_path, bad):
    collect, calls = make_collect()
    with pytest.raises(D.DatasetSeedError):
        DG.run([[1000, 1001], [1002, bad]], collect, CFG, tmp_path, SR.Ledger(SR.Counts(), {}, []), "t")
    assert calls == []
    with pytest.raises(ValueError):
        DG.run([[1000, 1001], [1001]], collect, CFG, tmp_path / "dup", SR.Ledger(SR.Counts(), {}, []), "t")


def test_beta_schedules():
    assert [CFG.beta_at(i) for i in range(3)] == [1.0, 0.0, 0.0]
    d = DG.DaggerConfig(beta="decay:0.5")
    assert [d.beta_at(i) for i in range(3)] == [1.0, 0.5, 0.25]
    with pytest.raises(ValueError):
        DG.DaggerConfig(beta="x").beta_at(1)
    with pytest.raises(ValueError):
        DG.pool_collect(11)


def test_a_rendering_pool_is_sized_by_the_measured_episode_peak():
    """Each collection worker simulates and renders (about 3.2 GB at its peak, measured): the pool holds no more
    processes than the memory plan allows, below the machine's 10."""
    from training.student import budget as B

    assert RO.EPISODE_PEAK_MB > 0 and RO.MAX_RENDER_PROCESSES == B.online_processes(RO.EPISODE_PEAK_MB) < 10
    DG.pool_collect(RO.MAX_RENDER_PROCESSES)
    with pytest.raises(ValueError):
        DG.pool_collect(RO.MAX_RENDER_PROCESSES + 1)


def test_the_full_arm_record_carries_the_pinch_rule_and_every_field_s3_reads():
    """FullArmEnv.finish keeps the executor's own fields that S3 reads, the pinch-rule record (decision 048) included."""
    from types import SimpleNamespace as NS

    from training.eval.gates import student as G

    class Load:
        def result(self):
            return {"joints": {"wrist": {"max_frac_stall": 0.2}}}

    env = object.__new__(RO.FullArmEnv)
    env.script = NS(final_settle=0.1)
    env.build_s, env.infeasible, env.reports = 1.0, None, []
    env.sc = NS(cloth=NS(warnings=lambda: {}), data=NS(time=3.0))
    env.ep = NS(stats={"finite": True, "exploded": False, "peak_stretch": 1.1, "physics_steps": 10},
                hold=lambda d, p: True, stretch=lambda: 1.05, loads={"left": Load(), "right": Load()},
                contacts={"arm_arm_steps": 0, "arm_table_nonfinger_steps": 0, "finger_table_steps": 2,
                          "finger_table_steps_by_finger": {"lower": 2, "upper": 0}, "arm_platform_steps": 0},
                selfmon=NS(result=lambda: {}), limit_hits={"left": 0, "right": 0},
                pinch=NS(result=lambda: {"ok": True, "violation_steps": 0}))
    rec = env.finish(True)
    assert rec["pinch_rule"] == {"ok": True, "violation_steps": 0}
    s3 = G.s3_episode({**rec, "env": "full_arm"})
    assert s3["applies"] and s3["pass"] is True and s3["checks"]["fingertip_table"] is True
