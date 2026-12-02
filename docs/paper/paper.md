# Bimanual T-shirt folding with a sim-only policy on low-cost arms

*Draft. Sections are filled as each phase finishes; numbers cite registry run IDs.*

## Abstract

TODO after Phase D (sim results) and the hardware phase (real results).

## 1. Introduction

TODO. Problem: folding a T-shirt with two low-cost 6+1-DoF arms (AM-ARM200) and one stereo camera (ZED Mini), with a policy trained only in simulation. Contributions (draft): (1) a cloth simulation backend fast enough to train on, inside a browser-and-native simulator; (2) a slide-and-pinch cloth gripper for a hobby servo; (3) a stereo-rendered observation pipeline shared by sim and real; (4) a distilled vision policy evaluated on frozen held-out seeds in sim and on real arms.

## 2. Related work

TODO from the literature search in `refs.bib`. Planned threads: cloth manipulation and folding [@foldnet2025; @foldnetpp2026]; sim-to-real for deformables with depth [@simnet2021]; tactile layer sensing for cloth [@tirumala2022singulate; @anyskin2024]; cloth simulation (MuJoCo flex [@mujoco35changelog], XPBD, OGC).

## 3. System

TODO after Phases A, C and E: arms and rig, two-arm Simulo, camera placement, gripper, camera service, real-robot stack. A redrawn pipeline diagram (spec section 4; the original was lost on export).

## 4. Method

TODO after Phases B and D: training cloth backend, garment generator, grasping by attachment, randomization, privileged expert, observation grid, action space, policies, DAgger.

## 5. Experiments

Defined in advance in [`experiments.md`](experiments.md).

## 6. Results

TODO. Gate table with run IDs; ablations; sim against real.

## 7. Limitations

TODO. Kept honest: what was not verified, where sim and real disagree.

- Reach (Phase A, run `20261201-233049-A-arm-placement`, decision 007): the AM-ARM200 reaches top-down only 0.12–0.34 m from its base, so two arms cannot reach every fold keypoint of the smallest candidate T-shirt over the specified Tier-1 start distribution (best worst-case keypoint coverage 9.3%). Over that distribution (±8 cm, ±20°) the hem fold with one arm per corner reaches at most 0.3% of the starts at the placements the search found (reach maps) and 0% at every verified placement, for any grasp the study allowed, and no pair of legal base poses does better than 1.9% (reach maps, run `20261202-033609-A-placement-hem2-bound`); in a ±2 cm / ±5° zone it passes with pinches tilted down to 45° (exact IK, 100%).
