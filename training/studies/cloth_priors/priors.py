"""Cloth material priors for the target T-shirt, built from cited values (spec 6, decision 026).

Every number below is either copied from a fetched source (``evidence``: the
value in the source's own units, its table row or quote, and the measurement
method), converted with the constants in ``CONVERSIONS``, or derived by the
range rule. Unknowns are marked UNVERIFIED. ``models/cloth/material_priors.json``
is generated from this file and checked by ``tests/test_cloth_material_priors.py``.

Range rule (decision 026). The hardware phase sets ranges to "the fit +-30%"
(spec 6). Until then the fit could land anywhere inside the published spread,
so the prior range is the published spread (min to max of the accepted
evidence, in SI units) widened by the same factors at each end:
``[0.7 * min, 1.3 * max]``. A range whose ends differ by more than a factor of
three is sampled log-uniformly, otherwise uniformly. Nominal values follow the
rule named in each parameter's ``nominal_rule``.

Usage:
    python -m training.studies.cloth_priors.priors          # rewrite the JSON
    python -m training.studies.cloth_priors.priors --check  # fail if it is stale
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from training.studies.cloth_priors import arcsim_hinge, mujoco_flex_operator

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = REPO_ROOT / "models" / "cloth" / "material_priors.json"
BENDING_CHECK = REPO_ROOT / "models" / "cloth" / "mujoco-bending-check.json"
REGISTRY = REPO_ROOT / "experiments" / "registry.jsonl"
# Decision 027's garment mesh: rest edge lengths at x1.0 come from this run's registry line.
GARMENT_MESH_RUN = "20261202-084952-B-garment-mesh"

FETCHED = "2026-12-02"
WIDEN_LOW, WIDEN_HIGH = 0.7, 1.3
LOG_UNIFORM_ABOVE = 3.0

G0 = 9.80665  # standard gravity, m/s^2 (also defines the gram-force)
OZ_G = 28.349523125  # avoirdupois ounce, g
YD2_M2 = 0.83612736  # square yard, m^2 (0.9144 m squared)

CONVERSIONS = {
    "oz_per_yd2_to_kg_per_m2": OZ_G / YD2_M2 / 1000.0,
    "g_per_m2_to_kg_per_m2": 1e-3,
    "mg_per_cm2_to_kg_per_m2": 1e-2,
    "gf_to_n": G0 * 1e-3,
    "gf_cm2_per_cm_to_n_m": G0 * 1e-3 * 1e-2,  # KES bending rigidity B (per unit width)
    "gf_per_cm_deg_to_n_per_m_rad": G0 * 1e-3 / 1e-2 * 180.0 / math.pi,  # KES shear stiffness G
    "mg_cm_to_n_m": 1e-6 * G0 * 1e-2,  # cantilever flexural rigidity G = W c^3 (W in mg/cm^2, c in cm)
    "mm_to_m": 1e-3,
    "deg_to_rad": math.pi / 180.0,
    "standard_gravity_m_s2": G0,
    # Wang 2011 eq. 4 / ARCSim hinge coefficient k to a continuum B (moment per width per curvature): B = k / 4,
    # exact for a right-triangle grid bent along a grid axis and for an equilateral mesh in any direction
    # (arcsim_hinge.py derives and checks it; derivations.arcsim_hinge_to_continuum_b in the JSON).
    "arcsim_hinge_k_to_b": arcsim_hinge.ANALYTIC_RIGHT_GRID,
}

SOURCES: dict[str, dict] = {
    "gildan_5000b_sheet_ca": {
        "title": "Gildan Youth Heavy Cotton T-Shirt 5000B spec sheet (distributor copy)",
        "url": "https://customcaps.ca/image/catalog/T-Shirts/G5000B/Gildan_5000B_Spec_Sheet.pdf",
        "kind": "datasheet",
        "bib": "gildan5000bsheet",
    },
    "gildan_5000b_sheet_blankstyle": {
        "title": "Gildan Youth Heavy Cotton 100% Cotton T-Shirt 5000B, SPEC SHEET + MEASUREMENTS (decision 005's sheet)",
        "url": "https://www.blankstyle.com/files/specs/279/SpecSheetMeasurements_5000B.pdf",
        "kind": "datasheet",
        "bib": "gildan5000bblankstyle",
    },
    "pencarrie_gd05b": {
        "title": "PenCarrie GD05B Gildan Heavy Cotton Youth T-Shirt spec sheet",
        "url": "https://www.pencarrie.com/catalogue/products/gd05b/specsheet",
        "kind": "datasheet",
        "bib": "pencarriegd05b",
    },
    "ramaiah_kes": {
        "title": "Comparative Analysis of Low-Stress Mechanical Properties of Woven and Knitted Apparel Fabrics (Ramaiah, Radhalakshmi, Nachane; fibre2fashion article 5963, n.d.)",
        "url": "https://static.fibre2fashion.com/articleresources/PdfFiles/60/5963.pdf",
        "kind": "paper",
        "bib": "ramaiahkes",
    },
    "sitotaw2020": {
        "title": "Air Permeability and Stiffness of Knitted Fabrics Made from 100% Cotton and Cotton/Elastane Yarns (Sitotaw, Ethiopian Journal of Textile and Apparel 1(2), 2020)",
        "url": "https://journals.bdu.edu.et/index.php/ejta/article/download/392/543",
        "kind": "paper",
        "bib": "sitotaw2020",
    },
    "kuijpers2020": {
        "title": "The Measurement of Fabric Properties for Virtual Simulation - A Critical Review (Kuijpers, Luible-Baer, Gong; IEEE SA Industry Connections report, 2020)",
        "url": "https://pure.manchester.ac.uk/ws/portalfiles/portal/160056173/3DBP_Measurement_of_fabric_properties.pdf",
        "kind": "report",
        "bib": "kuijpers2020",
    },
    "ncsu_kes": {
        "title": "Kawabata Evaluation System (NC State Textile Protection and Comfort Center)",
        "url": "https://textiles.ncsu.edu/tpacc/comfort-performance/kawabata-evaluation-system",
        "kind": "web",
        "bib": "ncsukes",
    },
    "wang2011": {
        "title": "Data-Driven Elastic Models for Cloth: Modeling and Measurement (Wang, O'Brien, Ramamoorthi; ACM TOG 30(4):71, 2011)",
        "url": "https://escholarship.org/content/qt7g35q2x7/qt7g35q2x7.pdf",
        "kind": "paper",
        "bib": "wang2011datadriven",
    },
    "arcsim_gray_interlock": {
        "title": "ARCSim material file gray-interlock.json (the Wang et al. 2011 database), copy in DrapeTester/ClothDrapeTester at 24a980c",
        "url": "https://github.com/DrapeTester/ClothDrapeTester/blob/24a980c0c78da5cc4af36c8b6e67326b96a1de8f/arcsim/Materials/gray-interlock.json",
        "kind": "code",
        "bib": "arcsimmaterials",
    },
    "arcsim_physics": {
        "title": "ARCSim physics.cpp (bending_energy, bending_force), copy in DrapeTester/ClothDrapeTester at 24a980c",
        "url": "https://github.com/DrapeTester/ClothDrapeTester/blob/24a980c0c78da5cc4af36c8b6e67326b96a1de8f/arcsim/AdaptiveCloth/physics.cpp",
        "kind": "code",
        "bib": "arcsimphysics",
    },
    "degroen2024": {
        "title": "Poisson's ratio and Young's modulus of weft-knitted fabrics (de Groen, MSc thesis, TU Delft, 2024; abstract)",
        "url": "https://repository.tudelft.nl/record/uuid:c5bf180e-bb21-4c06-838b-96925fa15326",
        "kind": "thesis",
        "bib": "degroen2024",
    },
    "li2015": {
        "title": "Folding Deformable Objects using Predictive Simulation and Trajectory Optimization (Li, Yue, Xu, Grinspun, Allen; IROS 2015)",
        "url": "https://arxiv.org/pdf/1512.06922",
        "kind": "paper",
        "bib": "li2015folding",
    },
    "dadgostar2026": {
        "title": "Same Action, Different Outcome: Variability in Dynamic Cloth Manipulation (Dadgostar, Alenya, Borras; arXiv 2610.10801, 2026)",
        "url": "https://arxiv.org/pdf/2610.10801",
        "kind": "paper",
        "bib": "dadgostar2026",
    },
    "garciacamacho2024": {
        "title": "Standardization of Cloth Objects and its Relevance in Robotic Manipulation (Garcia-Camacho et al., ICRA 2024)",
        "url": "https://arxiv.org/pdf/2403.04608",
        "kind": "paper",
        "bib": "garciacamacho2024",
    },
    "mercier1930": {
        "title": "Coefficient of Friction of Fabrics (Mercier, Bureau of Standards Journal of Research 5(2):243-246, 1930, RP196)",
        "url": "https://nvlpubs.nist.gov/nistpubs/jres/5/jresv5n2p243_A2b.pdf",
        "kind": "paper",
        "bib": "mercier1930",
    },
    "nasa_shape_drag": {
        "title": "Shape Effects on Drag (NASA Glenn Research Center, Beginner's Guide to Aeronautics)",
        "url": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/shape-effects-on-drag/",
        "kind": "web",
        "bib": "nasashapedrag",
    },
    "mujoco370_xmlref": {
        "title": "MuJoCo 3.7.0 XML reference (flex, flexcomp, elasticity, option density/viscosity)",
        "url": "https://mujoco.readthedocs.io/en/3.7.0/_sources/XMLreference.rst.txt",
        "kind": "doc",
        "bib": "mujoco370xmlref",
    },
    "mujoco370_modeling": {
        "title": "MuJoCo 3.7.0 Modeling chapter (contact parameter combination rules)",
        "url": "https://mujoco.readthedocs.io/en/3.7.0/_sources/modeling.rst.txt",
        "kind": "doc",
        "bib": "mujoco370modeling",
    },
    "mujoco370_fluid": {
        "title": "MuJoCo 3.7.0 Fluid forces chapter (inertia-box model)",
        "url": "https://mujoco.readthedocs.io/en/3.7.0/_sources/computation/fluid.rst.txt",
        "kind": "doc",
        "bib": "mujoco370fluid",
    },
    "mujoco370_user_mesh": {
        "title": "MuJoCo 3.7.0 src/user/user_mesh.cc (ComputeStiffness, ComputeBending, CreateFlapStencil, flex edge list, flex pin check)",
        "url": "https://github.com/google-deepmind/mujoco/blob/3.7.0/src/user/user_mesh.cc",
        "kind": "code",
        "bib": "mujoco370usermesh",
    },
    "mujoco370_engine_passive": {
        "title": "MuJoCo 3.7.0 src/engine/engine_passive.c (flex bending force: flex_bending applied to flex_edge and flex_edgeflap)",
        "url": "https://github.com/google-deepmind/mujoco/blob/3.7.0/src/engine/engine_passive.c",
        "kind": "code",
        "bib": "mujoco370enginepassive",
    },
    "mujoco370_flex_models": {
        "title": "MuJoCo 3.7.0 model/flex examples (poncho.xml, poncho_edgeequality.xml, flag.xml, basket.xml, trampoline.xml)",
        "url": "https://github.com/google-deepmind/mujoco/tree/3.7.0/model/flex",
        "kind": "code",
        "bib": "mujoco370flexmodels",
    },
    "macklin2016": {
        "title": "XPBD: Position-Based Simulation of Compliant Constrained Dynamics (Macklin, Mueller, Chentanez; MIG 2016)",
        "url": "https://matthias-research.github.io/pages/publications/XPBD.pdf",
        "kind": "paper",
        "bib": "macklin2016xpbd",
    },
    "blancomulero2024": {
        "title": "Benchmarking the Sim-to-Real Gap in Cloth Manipulation (Blanco-Mulero et al., IEEE RA-L 9(3), 2024) and its code (dblanm/benchmarking_cloth at 178a9b9)",
        "url": "https://github.com/dblanm/benchmarking_cloth/blob/178a9b9722191c51cf0dcbc3cf0dc03701b09eb3/bcm/conf/envs/mujoco3.yaml",
        "kind": "paper+code",
        "bib": "blancomulero2024",
    },
    "softgym2020": {
        "title": "SoftGym: Benchmarking Deep Reinforcement Learning for Deformable Object Manipulation (Lin, Wang, Olkin, Held; CoRL 2020) and softgym/envs/cloth_env.py",
        "url": "https://github.com/Xingyu-Lin/softgym/blob/master/softgym/envs/cloth_env.py",
        "kind": "paper+code",
        "bib": "lin2020softgym",
    },
    "flingbot2021": {
        "title": "FlingBot: The Unreasonable Effectiveness of Dynamic Manipulations for Cloth Unfolding (Ha, Song; CoRL 2021), environment/tasks.py at c5f35c7",
        "url": "https://github.com/real-stanford/flingbot/blob/c5f35c785c6bc5d49282fb10117aa66ca04bf144/environment/tasks.py",
        "kind": "code",
        "bib": "ha2021flingbot",
    },
    "clothfunnels2023": {
        "title": "Cloth Funnels: Canonicalized-Alignment for Multi-Purpose Garment Manipulation (Canberk et al., ICRA 2023), cloth_funnels/tasks/generate_tasks.py at 3b35530",
        "url": "https://github.com/real-stanford/cloth-funnels/blob/3b355304a62ca96d30d07b4c1a3c68408d2d5135/cloth_funnels/tasks/generate_tasks.py",
        "kind": "code",
        "bib": "canberk2023clothfunnels",
    },
    "foldnet2025": {
        "title": "FoldNet: Learning Generalizable Closed-Loop Policy for Garment Folding via Keypoint-Driven Asset and Demonstration Synthesis (Chen, Xiao, Wang; arXiv 2505.09109, 2025), Appendix E Table 4",
        "url": "https://arxiv.org/html/2505.09109v1",
        "kind": "paper",
        "bib": "foldnet2025",
    },
}
for _s in SOURCES.values():
    _s["fetched"] = FETCHED


def _spread_range(values: list[float]) -> tuple[float, float, str]:
    lo, hi = min(values) * WIDEN_LOW, max(values) * WIDEN_HIGH
    sampling = "log-uniform" if hi / lo > LOG_UNIFORM_ABOVE else "uniform"
    return lo, hi, sampling


def _geo_mid(values: list[float]) -> float:
    return math.sqrt(min(values) * max(values))


def _median(values: list[float]) -> float:
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


C = CONVERSIONS


def _areal_density() -> dict:
    ev = [
        {
            "source": "gildan_5000b_sheet_ca",
            "method": "manufacturer fabric weight",
            "quote": "5.3 oz./yd² (US) 8.8 oz./L yd (CA), 100% cotton, 20 singles",
            "value": 5.3,
            "units": "oz/yd^2",
            "si": 5.3 * C["oz_per_yd2_to_kg_per_m2"],
        },
        {
            "source": "pencarrie_gd05b",
            "method": "distributor fabric weight",
            "quote": "100% U.S. Cotton, 180 G/SqM (White 175 G/SqM)",
            "value": 180.0,
            "units": "g/m^2",
            "si": 180.0 * C["g_per_m2_to_kg_per_m2"],
        },
        {
            "source": "pencarrie_gd05b",
            "method": "distributor fabric weight, white",
            "quote": "100% U.S. Cotton, 180 G/SqM (White 175 G/SqM)",
            "value": 175.0,
            "units": "g/m^2",
            "si": 175.0 * C["g_per_m2_to_kg_per_m2"],
        },
    ]
    si = [e["si"] for e in ev]
    lo, hi, sampling = _spread_range(si)
    return {
        "symbol": "rho_A",
        "description": "areal density (mass per unit area) of the shirt fabric",
        "units": "kg/m^2",
        "value": 0.180,
        "nominal_rule": (
            "the blank's standard fabric weight, 180 g/m^2 (PenCarrie; white is 175), which 5.3 oz/yd^2 = 0.1797 kg/m^2 "
            "matches to 0.2%. The colour is not chosen yet: spec 11 and 12 ask only for a solid colour that contrasts "
            "with the surface, and white would be 0.175, inside the range"
        ),
        "range": [lo, hi],
        "sampling": sampling,
        "status": "prior",
        "evidence": ev,
        "notes": (
            "5.3 oz is per square yard: the sheet prints 'oz./yd²'. The Canadian figure 8.8 oz per linear yard "
            "is the same fabric sold by the running yard; 8.8 / 5.3 = 1.66 yd^2 per linear yard, i.e. a 60 in wide "
            "fabric (our inference, UNVERIFIED). Heather colours are cotton/polyester blends (same sheet); the target "
            "is a solid 100% cotton colour. The garment mass in sim is this times the garment generator's panel area."
        ),
    }


def _thickness() -> dict:
    ev = [
        {
            "source": "sitotaw2020",
            "method": "ASTM D1777 digital thickness gauge",
            "quote": "Table 1: 100%cotton Single jersey ... Thickness in mm 0.621 (28 Ne combed cotton)",
            "value": 0.621,
            "units": "mm",
            "si": 0.621 * C["mm_to_m"],
        },
        {
            "source": "sitotaw2020",
            "method": "ASTM D1777 digital thickness gauge",
            "quote": "Table 1: Cotton/Elastane Single jersey ... Thickness in mm 0.750 (28 Ne combed cotton/elastane, 95/5)",
            "value": 0.750,
            "units": "mm",
            "si": 0.750 * C["mm_to_m"],
        },
        {
            "source": "ramaiah_kes",
            "method": "KES-FB3, thickness T at 0.5 gf/cm^2 (ncsu_kes)",
            "quote": "Table 3, fabric A (knitted innerwear, single jersey, 100% cotton, unfinished): T 0.919",
            "value": 0.919,
            "units": "mm",
            "si": 0.919 * C["mm_to_m"],
        },
        {
            "source": "ramaiah_kes",
            "method": "KES-FB3, thickness T at 0.5 gf/cm^2",
            "quote": "Table 3, fabric B (knitted outerwear, single jersey, 95% cotton / 5% polyurethane): T 0.943",
            "value": 0.943,
            "units": "mm",
            "si": 0.943 * C["mm_to_m"],
        },
    ]
    si = [e["si"] for e in ev]
    lo, hi, sampling = _spread_range(si)
    return {
        "symbol": "t",
        "description": "fabric thickness",
        "units": "m",
        "value": _median(si),
        "nominal_rule": "median of the evidence",
        "range": [lo, hi],
        "sampling": sampling,
        "status": "prior",
        "evidence": ev,
        "notes": (
            "Geometry (collision radius, depth render of layers) and the XPBD/MuJoCo thickness knob. In MuJoCo the "
            "elasticity thickness only scales stiffness and is set apart from the collision radius (mujoco370_xmlref). "
            "Every single-jersey row of each source is used, the 95/5 blends included (Sitotaw's cotton/elastane, "
            "Ramaiah's fabric B, cotton/PU), as for bending and shear (decision 026). "
            "Excluded: Assefa & Govindan (IJFTR 49, 2024) Table 2 prints 8.1-8.6 'mm' for single jersey, a unit error."
        ),
    }


def _bending() -> tuple[dict, dict]:
    b_a = 0.0066 * C["gf_cm2_per_cm_to_n_m"]
    b_b = 0.0162 * C["gf_cm2_per_cm_to_n_m"]
    arcsim = [
        [23.191698e-6, 32.932217e-6, 34.406498e-6, 39.014420e-6, 23.382786e-6],
        [24.749964e-6, 18.651314e-6, 16.370552e-6, 25.095791e-6, 8.860165e-6],
        [14.267624e-6, 7.052906e-6, 14.515154e-6, 24.665127e-6, 19.383726e-6],
    ]
    flat = [x for row in arcsim for x in row]
    ev = [
        {
            "source": "ramaiah_kes",
            "method": "KES-FB2 pure bending, B per unit width (course/wale mean not stated)",
            "quote": "Table 3, fabric A (single jersey, 100% cotton, W 12.55): B 0.0066 (units from ncsu_kes: gf.cm^2/cm; W unit not printed, mg/cm^2 by KES convention, assumption)",
            "value": 0.0066,
            "units": "gf cm^2/cm",
            "si": b_a,
        },
        {
            "source": "ramaiah_kes",
            "method": "KES-FB2 pure bending",
            "quote": "Table 3, fabric B (single jersey, 95% cotton / 5% PU, W 15.86): B 0.0162 (gf.cm^2/cm per ncsu_kes; W in mg/cm^2 by KES convention, assumption)",
            "value": 0.0162,
            "units": "gf cm^2/cm",
            "si": b_b,
        },
        {
            "source": "arcsim_gray_interlock",
            "method": (
                "cantilever drape of 4 cm strips at 0, 45, 90 deg bias fitted with Bridson's hinge model (wang2011 "
                "sec. 3.2, 4.2); 'Gray Interlock', 60% cotton / 40% polyester, 0.187 kg/m^2, 'commonly used to make "
                "T-shirts' (wang2011 Table 1). 15 coefficients k(alpha, bias); min and max used"
            ),
            "quote": "\"bending\": 3 x 5 values from 7.052906e-6 (90 deg row) to 39.014420e-6 (0 deg row)",
            "value": [min(flat), max(flat)],
            "units": "N m (hinge coefficient k of wang2011 eq. 4, as ARCSim stores it)",
            "conversion": (
                "B = k / 4 (conversions.arcsim_hinge_k_to_b). ARCSim's bending_energy per edge (arcsim_physics, "
                "lines 123-143) is k l^2 / (2 (A1 + A2)) theta^2 / 4, whose gradient is wang2011 eq. 4 for small angles; on a "
                "right-triangle grid bent along a grid axis it stores k kappa^2 / 8 per unit area, against "
                "(B / 2) kappa^2 for a continuum. An equilateral mesh gives 0.250 k in every direction "
                "(derivations.arcsim_hinge_to_continuum_b). The extremes are the 0 and 90 deg rows, which a "
                "warp/weft-aligned grid bends along an axis"
            ),
            "si": [b * C["arcsim_hinge_k_to_b"] for b in (min(flat), max(flat))],
        },
    ]
    pub = [b_a, b_b] + ev[2]["si"]
    lo, hi, sampling = _spread_range(pub)
    nominal = _geo_mid(pub)
    rho = 0.180
    w = rho * G0
    bending = {
        "symbol": "B",
        "description": "bending rigidity per unit width (moment per width per curvature)",
        "units": "N m",
        "value": nominal,
        "nominal_rule": "geometric mean of the published min and max (log-uniform parameter)",
        "range": [lo, hi],
        "sampling": sampling,
        "status": "prior",
        "evidence": ev,
        "notes": (
            "The KES values are pure-bending rigidities of lighter jerseys (125.5 and 158.6 g/m^2); the target blank "
            "is 180 g/m^2 with a coarse 20/1 yarn, so its rigidity is probably higher (UNVERIFIED). Above 1.59e-6 N m "
            "the range rests on the ARCSim interlock coefficients alone. Their factor B = k / 4 holds for the meshes "
            "ARCSim and a strip-aligned grid use; on a right-triangle grid bent across its diagonals the same k gives "
            "0.75 k (derivations.arcsim_hinge_to_continuum_b). Wang et al. do not say how they meshed the bending "
            "strips (UNVERIFIED); if their 45 deg strips were bent across grid diagonals, that row (8.86e-6 to "
            "25.1e-6) would convert to up to 1.88e-5 N m, above this evidence (not used). "
            "Read, not used: sitotaw2020 Table 4 circular-bend stiffness (ASTM D4032), a peak force that does not "
            "convert to B: 100% cotton single jersey 0.80 N (5 specimens, 0.60-0.90), 95/5 cotton/elastane 1.58 N. "
            "Not used, UNVERIFIED: a 2026 Advances in "
            "Materials Science and Engineering paper (doi 10.1155/amse/2533168) reported in a search snippet a "
            "flexural rigidity of 39.4 mg.cm for a 160 g/m^2 cotton single jersey (ASTM D1388); the publisher "
            "refused the fetch (HTTP 403), so the value is unchecked. It would lie inside this range (3.9e-6 N m). "
            "Knits are stiffer along the wale than the course (search-level statements, not used). "
            "Caveat on the KES values: ramaiah_kes conclude that 'Using KES-FB for knits may be carried out only "
            "after some modifications'."
        ),
    }
    c = lambda b: (b / w) ** (1.0 / 3.0)  # noqa: E731
    length = {
        "symbol": "c",
        "description": "cantilever bending length c = (B / w)^(1/3) at the nominal areal density (ASTM D1388 option A: c = l / 2 at a 41.5 deg chord)",
        "units": "m",
        "value": c(nominal),
        "nominal_rule": "derived from B and rho_A at their nominal values (w = rho_A * g0)",
        "range": [c(lo), c(hi)],
        "sampling": "derived",
        "status": "prior (derived)",
        "derived_from": ["bending_rigidity", "areal_density"],
        "evidence": [
            {
                "source": "ramaiah_kes",
                "method": "derived: c = (B / (W g0))^(1/3) for the two KES jerseys at their own weights",
                "quote": "A: B 0.0066 gf.cm^2/cm, W 12.55; B: B 0.0162 gf.cm^2/cm, W 15.86 (W in mg/cm^2 by KES convention, assumption: Table 3 prints no unit)",
                "value": [
                    (b_a / (12.55 * C["mg_per_cm2_to_kg_per_m2"] * G0)) ** (1 / 3),
                    (b_b / (15.86 * C["mg_per_cm2_to_kg_per_m2"] * G0)) ** (1 / 3),
                ],
                "units": "m",
                "si": [
                    (b_a / (12.55 * C["mg_per_cm2_to_kg_per_m2"] * G0)) ** (1 / 3),
                    (b_b / (15.86 * C["mg_per_cm2_to_kg_per_m2"] * G0)) ** (1 / 3),
                ],
            }
        ],
        "notes": "The hardware-phase fit target (spec 11). Its range is the B range at the nominal density.",
    }
    return bending, length


def _shear() -> dict:
    ev = [
        {
            "source": "ramaiah_kes",
            "method": "KES-FB1 shear stiffness G (shear force per width per shear angle, 0.5-5 deg)",
            "quote": "Table 3, fabric A (single jersey, 100% cotton): G 0.47 gf/cm.deg",
            "value": 0.47,
            "units": "gf/(cm deg)",
            "si": 0.47 * C["gf_per_cm_deg_to_n_per_m_rad"],
        },
        {
            "source": "ramaiah_kes",
            "method": "KES-FB1 shear stiffness G",
            "quote": "Table 3, fabric B (single jersey, 95% cotton / 5% PU): G 0.48 gf/cm.deg",
            "value": 0.48,
            "units": "gf/(cm deg)",
            "si": 0.48 * C["gf_per_cm_deg_to_n_per_m_rad"],
        },
    ]
    si = [e["si"] for e in ev]
    lo, hi, sampling = _spread_range(si)
    return {
        "symbol": "G_t",
        "description": "in-plane shear stiffness per unit width (shear modulus x thickness)",
        "units": "N/m",
        "value": _median(si),
        "nominal_rule": "median of the evidence",
        "range": [lo, hi],
        "sampling": sampling,
        "status": "prior",
        "evidence": ev,
        "notes": (
            "Per radian of shear angle. Only a model with its own shear term can use it (XPBD shear constraints, an "
            "orthotropic shell). MuJoCo's isotropic elasticity ties shear to young and poisson: mu = E / (2 (1 + nu)). "
            "Caveat on every KES value here: ramaiah_kes conclude that 'Using KES-FB for knits may be carried out "
            "only after some modifications', and do not say whether they made any."
        ),
    }


def _stretch() -> tuple[dict, dict]:
    elong = [0.029, 0.029, 0.011, 0.031]
    ev = [
        {
            "source": "li2015",
            "method": "garment picked up and hung under gravity; 'stretch percentage' = elongation (Fig. 8 table)",
            "quote": "Long-Sleeve T-Shirt (large) 2.9; Long-Sleeve T-Shirt (small) 2.9; all seven garments 1.1-3.1 (%)",
            "value": [2.9, 2.9, 1.1, 3.1],
            "units": "%",
            "si": elong,
        }
    ]
    lo, hi, sampling = _spread_range(elong)
    hang = {
        "symbol": "eps_hang",
        "description": "elongation of the whole garment hung under its own weight (garment-level stretch observable)",
        "units": "1",
        "value": 0.029,
        "nominal_rule": "the two T-shirts' value",
        "range": [lo, hi],
        "sampling": sampling,
        "status": "prior",
        "evidence": ev,
        "notes": (
            "How the garments were held is not stated beyond 'picked up and hung by gravity' (UNVERIFIED protocol). "
            "Phase B calibrates its stretch model (edge stiffness, XPBD stretch compliance, or MuJoCo young with "
            "elastic2d=stretch/both) to this range. Inextensible edges (MuJoCo edge equality) give about 0 and fall "
            "outside it; whether that matters for folding is Phase B's call."
        ),
    }
    tensile = {
        "symbol": "E_t",
        "description": "in-plane tensile stiffness per unit width at folding loads (Young's modulus x thickness), course and wale",
        "units": "N/m",
        "value": None,
        "nominal_rule": "none: no fetched low-strain measurement for cotton single jersey",
        "range": [None, None],
        "upper_envelope": 2.5e6 * 0.943e-3,
        "sampling": "none",
        "status": "UNVERIFIED",
        "evidence": [
            {
                "source": "degroen2024",
                "method": "uniaxial/biaxial tensile tests with DIC on CNC weft knits (interlock, tuck, eightlock, hexagon; yarn not stated in the abstract)",
                "quote": "In wale direction, the Young's modulus for the interlock, tuck and interlock_1float are between 0 and 2.5 MPa ... In course direction, the Young's moduli are way lower (between 0 and 0.5 MPa for all fabrics).",
                "value": [0.0, 2.5],
                "units": "MPa",
                "si": [0.0, 2.5e6],
            },
            {
                "source": "ramaiah_kes",
                "method": "KES-FB1 strip-biaxial tensile test",
                "quote": "Table 3, fabric A (single jersey, 100% cotton): LT 0.632, WT 32.78 gf.cm/cm^2, RT 19.76 %",
                "value": {"LT": 0.632, "WT": 32.78, "RT": 19.76},
                "units": "LT 1, WT gf cm/cm^2, RT %",
                "si": None,
            },
        ],
        "notes": (
            "upper_envelope = 2.5 MPa (the wale-direction upper bound of plain-based weft knits, degroen2024: "
            "interlock, tuck and interlock_1float, the pattern set poisson_ratio uses; interlock_2float and eightlock "
            "8-12 MPa and hexagon about 30 MPa are excluded) x the "
            "thickest jersey in the thickness evidence (0.943 mm); not a cotton measurement. The KES tensile values "
            "do not convert to a modulus without the maximum load Fm, which the source does not state: the KES "
            "standard is Fm = 500 gf/cm and knits are often run at 50 gf/cm (kuijpers2020). LT < 1 says the curve is "
            "not linear. The stretch prior is the garment-level hang elongation (hang_elongation) instead."
        ),
    }
    return tensile, hang


def _poisson() -> dict:
    ev = [
        {
            "source": "degroen2024",
            "method": "tensile tests with DIC, CNC weft knits",
            "quote": "In wale direction the Poisson's ratios for the interlock, tuck, interlock_1float and interlock_2float pattern are between 0.5 and 0.65 ... In course direction ... between 0.45 and 0.5 (excluded: eightlock and hexagon, wale 0.8-0.9; eightlock, course around 0.6)",
            "value": [0.45, 0.5, 0.5, 0.65],
            "units": "1",
            "si": [0.45, 0.5, 0.5, 0.65],
        }
    ]
    pub = ev[0]["si"]
    lo, hi, _ = _spread_range(pub)
    return {
        "symbol": "nu",
        "description": "in-plane Poisson ratio (isotropic simulator parameter)",
        "units": "1",
        "value": 0.45,
        "nominal_rule": "the course-direction lower value 0.45, not the median 0.5: MuJoCo needs nu < 0.5, and its 3D Lame lambda = E nu / ((1 + nu)(1 - 2 nu)) grows without bound as nu -> 0.5 (mujoco370_user_mesh)",
        "range": [lo, min(hi, 0.49)],
        "range_clip": "upper end clipped from 1.3 x 0.65 = 0.845 to 0.49 by MuJoCo's [0, 0.5) (mujoco370_xmlref)",
        "sampling": "uniform",
        "status": "prior",
        "evidence": ev,
        "notes": (
            "Pattern set, the same for both degroen2024 parameters (this one and tensile_stiffness_2d's envelope): "
            "interlock, tuck and interlock_1float, whose wale modulus the abstract puts at 0-2.5 MPa. The abstract "
            "groups interlock_2float with them for the wale Poisson ratio (0.5-0.65) but with eightlock for the wale "
            "modulus (8-12 MPa); its 0.5-0.65 still bounds the three patterns' wale ratios, so leaving "
            "interlock_2float out changes no number. The excluded eightlock and hexagon values (0.6-0.9) would not "
            "change the range either, whose upper end is clipped to 0.49 anyway. "
            "Knits are orthotropic and can exceed 0.5, which an isotropic model cannot represent. In MuJoCo's "
            "bend-only mode nu cancels once young is computed from B (young = 2 (1 + nu) B / (k t^3)), so it matters "
            "only for stretch. Fitted MuJoCo values 0.40-0.48 (blancomulero2024) are effective, not physical."
        ),
    }


def _friction() -> tuple[dict, dict]:
    t = lambda deg: math.tan(math.radians(deg))  # noqa: E731
    ev_s = [
        {
            "source": "li2015",
            "method": "inclined table: lift one side until the garment slides, angle = asin(Hs / Lt), mu = tan(angle); table surface not stated",
            "quote": "Friction Angle (deg): Long-Sleeve T-Shirt (large) 24.3, (small) 24.7; all seven garments 18.7-24.7",
            "value": [24.3, 24.7, 18.7],
            "units": "deg",
            "si": [t(24.3), t(24.7), t(18.7)],
        },
        {
            "source": "dadgostar2026",
            "method": "inclined plane on standard printing paper (garciacamacho2024 protocol); wool, satin, chiffon (not cotton)",
            "quote": "Table I friction coefficient mu: brown wool 0.68, green satin 0.48, red chiffon 0.40",
            "value": [0.68, 0.48, 0.40],
            "units": "1",
            "si": [0.68, 0.48, 0.40],
        },
    ]
    pub_s = ev_s[0]["si"] + ev_s[1]["si"]
    lo, hi, sampling = _spread_range(pub_s)
    surface = {
        "symbol": "mu_cs",
        "description": "static friction coefficient, cloth on the work surface",
        "units": "1",
        "value": 0.5 * (t(24.3) + t(24.7)),
        "nominal_rule": "mean of the two T-shirt measurements (li2015)",
        "range": [lo, hi],
        "sampling": sampling,
        "status": "prior",
        "evidence": ev_s,
        "notes": (
            "No fetched measurement of cotton jersey on wood, laminate, melamine, MDF or paper: those pairs are "
            "UNVERIFIED. The surface is whatever floor or table Connor uses (spec 2), so the range spans every "
            "cloth-on-surface value found, cotton or not. Kinetic friction is lower than static for fabrics "
            "(search-level statement, not quantified here); MuJoCo uses one coefficient."
        ),
    }
    ev_c = [
        {
            "source": "mercier1930",
            "method": "fabric-covered block on a fabric-covered inclined plane, limiting angle after repeated slides; mu = tan(angle). Read from Figure 3 (+-1 deg)",
            "quote": "Figure 3: cotton broadcloth about 22 deg; knit rayon about 21 deg",
            "value": [22.0, 21.0],
            "units": "deg",
            "si": [t(22.0), t(21.0)],
        }
    ]
    pub_c = ev_c[0]["si"]
    lo_c, hi_c, sampling_c = _spread_range(pub_c)
    cloth = {
        "symbol": "mu_cc",
        "description": "static friction coefficient, cloth on cloth (self-contact, layered folds)",
        "units": "1",
        "value": t(22.0),
        "nominal_rule": "the cotton fabric (cotton broadcloth, woven)",
        "range": [lo_c, hi_c],
        "sampling": sampling_c,
        "status": "prior (weak: one 1930 figure, woven cotton and knit rayon)",
        "evidence": ev_c,
        "notes": (
            "No fetched cotton-jersey-on-cotton-jersey value (UNVERIFIED). KES MIU 0.205 for the cotton jersey "
            "(ramaiah_kes) is kinetic friction against the KES piano-wire contactor, not cloth, and is not used."
        ),
    }
    return surface, cloth


def _drag() -> dict:
    ev = [
        {
            "source": "nasa_shape_drag",
            "method": "low-speed wind tunnel drag coefficient, flat plate normal to the flow",
            "quote": "flat plate has Cd = 1.28",
            "value": 1.28,
            "units": "1",
            "si": 1.28,
        }
    ]
    lo, hi, sampling = _spread_range([1.28])
    rho_air = 1.2
    return {
        "symbol": "Cd",
        "description": "air drag coefficient of a cloth panel moving normal to itself",
        "units": "1",
        "value": 1.28,
        "nominal_rule": "the flat-plate value",
        "range": [lo, hi],
        "sampling": sampling,
        "status": "prior (flat-plate analogy; UNVERIFIED for cloth)",
        "evidence": ev,
        "air_density_kg_m3": rho_air,
        "air_density_source": "mujoco370_xmlref: 'In SI units the density of air is around 1.2'",
        "terminal_speed_flat_m_s": math.sqrt(2.0 * 0.180 * G0 / (rho_air * 1.28)),
        "notes": (
            "terminal_speed_flat_m_s = sqrt(2 rho_A g0 / (rho_air Cd)) at the nominal density: a shirt falling flat "
            "settles near that speed, so drag matters for Tier-2 drops (20-30 cm) and fold lay-down. MuJoCo's fluid "
            "model acts on each body's equivalent inertia box (mujoco370_fluid); flex vertices are point bodies with "
            "a 5 mm inertia box by default, so it does not see the cloth's area. Per-vertex drag from vertex normals "
            "and areas (an applied force) would be needed; UNVERIFIED design."
        ),
    }


def _damping() -> dict:
    return {
        "symbol": "damping",
        "description": "internal (material) damping of the cloth",
        "units": "simulator-specific",
        "value": None,
        "nominal_rule": "none: no physical prior found for cotton jersey",
        "range": [None, None],
        "sampling": "none",
        "status": "UNVERIFIED",
        "evidence": [
            {
                "source": "mujoco370_flex_models",
                "method": "MuJoCo's own cloth examples (simulation practice, not a measurement)",
                "quote": "poncho.xml: <edge equality=\"vert\" damping=\"0.1\"/>, <elasticity young=\"3e5\" poisson=\"0\" thickness=\"8e-3\" elastic2d=\"bend\"/>, option viscosity=\".3\", timestep 0.005; basket.xml: elasticity damping=\"1e-5\"",
                "value": None,
                "units": "MuJoCo units",
                "si": None,
            },
            {
                "source": "blancomulero2024",
                "method": "MuJoCo 3.1.1 flex + shell plugin fitted to real rags by Bayesian optimisation / CMA-ES",
                "quote": "edge_damping 0.19-1.0, viscosity 0.3, masses 2.3-11.7 kg for rags their search-space note puts at 0.05-0.10 kg",
                "value": None,
                "units": "MuJoCo units",
                "si": None,
            },
        ],
        "notes": (
            "Phase B sets the damping it needs for Gate B stability and records the range in its decision before the "
            "first gate run. Spec 11 fits damping in the hardware phase, but none of its listed measurements "
            "(bending length, two-point hang, friction angle) is dynamic; decision 026 asks for a filmed release."
        ),
    }


def _garment_mesh_edges() -> dict:
    """Decision 027's rest edge lengths (min, mean, max at x1.0, m) from its run's registry line."""
    for line in REGISTRY.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["run_id"] == GARMENT_MESH_RUN:
                return rec["metrics"]["edge_length_nominal_x1.0_m"]
    raise KeyError(f"{GARMENT_MESH_RUN} is not in {REGISTRY.relative_to(REPO_ROOT)}")


def _mujoco_mapping(params: dict) -> dict:
    check = json.loads(BENDING_CHECK.read_text())
    edges = _garment_mesh_edges()
    c_lo, c_hi = params["bending_length"]["range"]
    cells = [c_lo / edges["mean"], c_hi / edges["mean"]]
    garment_027 = {
        "run_id": GARMENT_MESH_RUN,
        "edge_length_nominal_x1_0_m": [edges["min"], edges["mean"], edges["max"]],
        "cells_per_bending_length_mean_edge": cells,
        "note": "bending_length range / mean rest edge: decision 027's mesh puts less than one cell in a bending length",
    }
    cm = lambda x: f"{100.0 * x:.2f}"  # noqa: E731
    k_by = {int(n): ks for n, ks in check["k_by_n_free"].items()}
    k_half = {int(n): ks[0] for n, ks in check["k_half_tip_by_n_free"].items()}
    interior = mujoco_flex_operator.survey()["meshes"]
    grid, equi = interior["flexcomp_grid"], interior["equilateral"]
    t_ex = params["thickness"]["value"]
    nu = params["poisson_ratio"]["value"]
    b = params["bending_rigidity"]["value"]
    young = lambda k: 2.0 * (1.0 + nu) * b / (k * t_ex**3)  # noqa: E731
    k_equi = equi["k_min"]
    examples: dict = {
        "garment_interior_near_equilateral": {
            "k": k_equi,
            "young_pa": young(k_equi),
            "note": "smooth bends inside an equilateral (or near-equilateral, stencil-order-fixed) mesh, any direction",
        },
        "flexcomp_grid_interior": {
            "k_along_an_axis": grid["k_by_curvature_direction_deg"]["0"],
            "young_pa_along_an_axis": young(grid["k_by_curvature_direction_deg"]["0"]),
            "k_across_its_diagonals": grid["k_max"],
            "realized_b_over_target_across_its_diagonals": grid["k_max"] / grid["k_by_curvature_direction_deg"]["0"],
        },
    }
    for n in (2, 10):
        k = sum(k_by[n]) / len(k_by[n])
        examples[f"cantilever_equivalent_bending_length_{n / 2:g}_cells"] = {
            "k": k,
            "young_pa": young(k),
            "k_half_tip": k_half[n],
            "young_pa_half_tip": young(k_half[n]),
        }
    # MuJoCo's poncho.xml (mujoco370_flex_models): young 3e5, poisson 0, thickness 8e-3. Only mu t^3 matters in this
    # mode, so its young is not comparable with the jersey's: compare bending rigidities at the same k.
    poncho = {"young": 3.0e5, "poisson": 0.0, "thickness": 8.0e-3}
    examples["mujoco_poncho_xml_for_comparison"] = {
        "young_pa": poncho["young"],
        "poisson": poncho["poisson"],
        "thickness_m": poncho["thickness"],
        "bending_rigidity_over_nominal_at_equal_k": (
            poncho["young"] / (2.0 * (1.0 + poncho["poisson"])) * poncho["thickness"] ** 3
            / (young(k_equi) / (2.0 * (1.0 + nu)) * t_ex**3)
        ),
        "note": "mu t^3 of the poncho over mu t^3 of the nominal jersey (young at k = 1/8): a far stiffer, 8 mm sheet",
    }
    return {
        "simulator": "MuJoCo 3.7.0 flex, 2D flexcomp (spec 6 bake-off candidate 1)",
        "mode": "elastic2d=\"bend\" with inextensible edges (<edge equality=\"true\"/>), as MuJoCo's poncho_edgeequality.xml",
        "mass": "flexcomp mass = rho_A x garment area (flexcomp spreads it equally over all points, so a non-uniform mesh needs a direct <flex> with per-vertex bodies)",
        "bending": {
            "formula": "B = k mu t^3 with mu = young / (2 (1 + poisson)); so young = 2 (1 + poisson) B / (k t^3)",
            "per_hinge_coefficient": "3 mu t^3 / (24 A) on the cotangent operator, A = area of the two triangles (mujoco370_user_mesh ComputeBending)",
            "k_interior": {
                "source": "derivations.mujoco_flex_interior_bending (from the compiled flex_bending; does not depend on spacing, thickness or poisson)",
                "equilateral_any_direction": k_equi,
                "flexcomp_grid_along_an_axis": grid["k_by_curvature_direction_deg"]["0"],
                "flexcomp_grid_across_its_diagonals": grid["k_max"],
                "flexcomp_grid_min": grid["k_min"],
                "flexcomp_grid_bend_twist_coupling_D13_D23": [grid["D_mu_t3"][0][2], grid["D_mu_t3"][1][2]],
                "flexcomp_grid_free_strip": grid["k_free_strip_x"],
            },
            "k_source_run": check["run_id"],
            "k_cantilever_equivalent_by_bending_length_cells": {f"{n / 2:g}": ks for n, ks in sorted(k_by.items())},
            "k_cantilever_equivalent_half_tip_by_bending_length_cells": {f"{n / 2:g}": k for n, k in sorted(k_half.items())},
            "k_plate_theory_nu0": 1.0 / 6.0,
            "examples_at_nominal_B_t_nu": examples,
            "garment_mesh_decision_027": garment_027,
            "note": (
                "Two kinds of factor. k_interior is the operator's response to a smooth bend inside a sheet: 1/8 on an "
                "equilateral mesh in every direction (3/4 of plate theory at nu = 0), and on flexcomp's grid 1/8 along "
                "an axis, 3/8 with the fold line across its +45 deg diagonals and 3/32 at the softest direction, with "
                "bend-twist coupling D13 = D23 = 1/16 (4x anisotropic). The k_cantilever_equivalent rows are what a "
                "simulated ASTM D1388 test of a 4-cell-wide flexcomp strip reads at that resolution (equal vertex "
                "masses, or the tip column at half mass); the discretized test (a few cells per bending length, the "
                "tip lumping) makes them rise with resolution, toward the free-strip value 1/10 rather than 1/8, "
                "because a narrow strip relaxes by twisting toward the grid's soft direction. "
                "Neither cantilever row measures smooth bending inside a garment: at 1-1.5 cells per bending length "
                "the half-tip k (0.046-0.058) would make an equilateral garment 2.1-2.7x stiffer than B. Decision "
                f"027's garment mesh (edges {cm(edges['min'])}/{cm(edges['mean'])}/{cm(edges['max'])} cm min/mean/max "
                f"at x1.0, run {GARMENT_MESH_RUN}; garment_mesh_decision_027) "
                f"puts {cells[0]:.2f}-{cells[1]:.2f} mean edges in the prior's {cm(c_lo)}-{cm(c_hi)} cm bending length, "
                "at or below the table's 1-cell row; "
                "below about 0.5 cells the 41.5 deg overhang is shorter than one edge and the test cannot be set up. "
                "Calibrating young to a simulated cantilever at that spacing would read k of about 0.030 or less "
                "(flexcomp's equal masses; the table falls toward fewer cells, and no row below one cell was run) and "
                "make the garment's interior bending (k = 1/8) about 4.2x or more stiffer than B, so Phase "
                "B chooses between matching the bending length at that resolution, keeping the interior factor, or a "
                "finer mesh (decision 026). Phase B "
                "calibrates young on its own garment mesh with the fit-target tests (simulated cantilever bending "
                "length and two-point hang), on a near-equilateral mesh or after checking bending in several "
                "directions. MuJoCo 3.7.0 applies each edge's matrix in flex_edge's sorted vertex order but builds it "
                "in the first triangle's order (mujoco370_user_mesh CreateFlapStencil, mujoco370_engine_passive): on "
                "irregular meshes the flat rest shape is then not force-free (decision 027's flat front panel: 1003 of "
                "2054 interior edges reversed, rest force up to 2.49e-3 N at young 1e5 Pa, t 1 mm, nu 0, against the "
                "panel's mean vertex weight of 5.4e-4 N at 0.180 kg/m^2; an interior vertex carries about 5.9e-4 N "
                "with area-lumped masses). Swapping rows and columns 0 and 1 of the misordered edges' matrices after "
                "compiling (mujoco_flex_operator.fix_stencil_order, idempotent, one 2-D flex) removes it; the panel's interior k "
                "is then 0.123-0.127. These numbers come from Python mujoco 3.7.0; Simulo's WASM is npm "
                "@mujoco/mujoco 3.6.1 (decision 020 section 10: equivalence UNVERIFIED), so a browser training cloth "
                "re-checks bending there. The thickness is a free knob in this mode: only young * t^3 matters."
            ),
        },
        "stretch": "inextensible in this mode; with elastic2d=\"stretch\"/\"both\" the membrane stiffness scales with young * thickness (mujoco370_xmlref) and must reproduce hang_elongation; that mapping is UNVERIFIED",
        "friction": "cloth: <contact friction=\"mu_cc ...\"> (self-contact uses it). Work surface geom: friction mu_cs with a higher contact priority than the cloth, because MuJoCo otherwise takes the element-wise maximum of the two (mujoco370_modeling)",
        "damping": "edge damping, elasticity damping (Rayleigh, s) or joint damping: UNVERIFIED, set by Phase B",
        "air_drag": "not area-correct with MuJoCo's inertia-box fluid model on flex vertices (mujoco370_fluid); see air_drag_coefficient",
        "pins": "MuJoCo 3.7.0 refuses pinned vertices on a bending flex ('pins are not supported for bending', mujoco370_user_mesh); grasp attachment must use equality constraints (connect/weld), as this study's clamp does",
    }


def _xpbd_mapping() -> dict:
    return {
        "simulator": "XPBD in WGSL (spec 6 bake-off candidate 2)",
        "compliance": "alpha = inverse stiffness per constraint; the solver uses alpha_tilde = alpha / dt^2 (macklin2016 eq. 5-7)",
        "mass": "particle mass = rho_A x one third of the area of its adjacent triangles",
        "stretch": "distance constraints per edge, alpha_s = 1 / k_s [m/N]; alpha_s = 0 is inextensible. k_s for a target E_t needs a mesh-dependent factor (UNVERIFIED); calibrate k_s so the hung garment elongates within hang_elongation",
        "shear": "if shear has its own constraints, calibrate their compliance to shear_stiffness_2d",
        "bending": "dihedral or isometric-bending constraints per hinge, alpha_b = 1 / k_b [1/(N m)]; calibrate k_b on the garment mesh with the fit-target tests (a simulated ASTM cantilever, training/studies/cloth_priors/mujoco_bending.py is the template, and the two-point hang) so the bending length matches bending_length; a hinge energy on a right-triangle grid is 3x stiffer across its diagonals (derivations.arcsim_hinge_to_continuum_b), so use a near-equilateral mesh or check bending in several directions",
        "friction": "mu_cs against the surface, mu_cc in self-contact",
    }


def _practice() -> list[dict]:
    return [
        {"source": "softgym2020", "simulator": "NVIDIA FleX (PyFleX)", "material": "ClothStiff [stretch, bend, shear] = [0.8, 1, 0.9] (FleX units), mass 0.5 default", "randomization": "cloth size and initial configuration only (paper Table 1 and appendix)"},
        {"source": "flingbot2021", "simulator": "PyFleX", "material": "stiffness U(0.85, 0.95) for stretch, bend, shear; cloth_mass U(0.2, 2.0)", "randomization": "uniform per task"},
        {"source": "clothfunnels2023", "simulator": "PyFleX", "material": "shirts: (stretch, bend, shear) = (0.75, 0.02, 0.02); trousers (0.9, 0.5, 1); cloth_mass 50 (default argument)", "randomization": "none on material"},
        {"source": "foldnet2025", "simulator": "PyFlex (PBD), Blender rendering", "material": "stiff_stretch U[1.5, 2.5], stiff_bend U[0.015, 0.025], cloth_table_fric U[0.75, 1.25], cloth_cloth_fric U[0.75, 1.25]", "randomization": "uniform, +-25% about the centre"},
        {"source": "blancomulero2024", "simulator": "MuJoCo 3.1.1 flex + mujoco.elasticity.shell, edge equality", "material": "fitted per rag: young 1.08e4-8.52e4 Pa, poisson 0.40-0.48, thickness 0.5-1.24 mm, edge damping 0.19-1.0, mass 2.3-11.7 kg (real rags 0.05-0.10 kg per their search-space note); timestep 0.01, viscosity 0.3", "randomization": "none: real-to-sim fit"},
        {"source": "mujoco370_flex_models", "simulator": "MuJoCo 3.7.0 flex", "material": "poncho: young 3e5, poisson 0, thickness 8e-3, elastic2d bend, edge equality vert, edge damping 0.1, viscosity 0.3, mass 1", "randomization": "n/a (example)"},
    ]


def _fit_targets() -> dict:
    return {
        "bending_length": {
            "spec": "spec 11, Gate B real fit: sim within 20% of the measured bending length",
            "method": "cantilever, ASTM D1388 option A convention: overhang l at a 41.5 deg chord, c = l / 2; course and wale, face up and down",
            "expected": "bending_length range",
            "caveats": (
                "jersey edges curl (kuijpers2020). First option: a non-destructive overhang of the flat garment (its "
                "equivalence to the strip test is UNVERIFIED). Cutting strips destroys a shirt, and both the calibration "
                "shirt (R1) and spec 11's unseen second shirt (R2) must stay whole, so a cut-strip test needs an extra "
                "shirt of the same blank and colour: a purchase only Connor can approve"
            ),
        },
        "two_point_hang_sag": {
            "spec": "spec 11, Gate B real fit: sim within 1.5 cm RMS of the measured hang",
            "method": "hold the flat-laid shirt at two marked points a measured distance apart (e.g. both shoulder points), photograph the hanging profile against a grid",
            "expected": "no published value; Phase B computes it from the garment model at the nominal priors",
        },
        "friction_angle": {
            "spec": "spec 11: friction angle",
            "method": "shirt flat on the actual work surface, raise one end until it slides: mu = tan(asin(H / L)) (li2015, garciacamacho2024); also on printing paper (garciacamacho2024) and shirt on shirt (mercier1930) for mu_cc",
            "expected": "friction_cloth_surface and friction_cloth_cloth ranges (angles atan(mu))",
        },
        "mass": {"method": "weigh the shirt; rho_A = mass / flat garment area from the measured outline", "expected": "areal_density range times the generator's area"},
        "hang_elongation": {"method": "hang the shirt from both shoulders and measure body length against the flat length", "expected": "hang_elongation range"},
        "damping_gap": {"method": "recommended addition: phone video of a released two-point hang or a 20-30 cm drop, to fit damping and drag (spec 11 lists no dynamic measurement)", "expected": "none published"},
    }


def build() -> dict:
    bending, length = _bending()
    tensile, hang = _stretch()
    surface, cloth = _friction()
    params = {
        "areal_density": _areal_density(),
        "thickness": _thickness(),
        "bending_rigidity": bending,
        "bending_length": length,
        "shear_stiffness_2d": _shear(),
        "tensile_stiffness_2d": tensile,
        "hang_elongation": hang,
        "poisson_ratio": _poisson(),
        "friction_cloth_surface": surface,
        "friction_cloth_cloth": cloth,
        "air_drag_coefficient": _drag(),
        "damping": _damping(),
    }
    return {
        "schema_version": 1,
        "status": "PRIORS from fetched sources (2026-12-02). The hardware phase replaces them with fits to Connor's measurements and sets ranges to the fit +-30% (spec 6, 11).",
        "decision": "docs/decisions/026-cloth-material-priors.md",
        "study": "docs/studies/cloth-material-priors.md",
        "generated_by": "python -m training.studies.cloth_priors.priors",
        "target_shirt": "gildan_5000B_youth_XS (decisions 005, 020): Gildan 5000B youth XS (2-4), 100% cotton single jersey",
        "units": "SI: kg, m, s, N; angles in rad unless a key says deg",
        "range_rule": {
            "text": "published spread (min to max of the accepted evidence in SI) widened to [0.7 x min, 1.3 x max]; log-uniform when max/min > 3, else uniform",
            "widen_low": WIDEN_LOW,
            "widen_high": WIDEN_HIGH,
            "log_uniform_above": LOG_UNIFORM_ABOVE,
            "freeze": "ranges freeze with the first registry run that trains or gates on them, as decision 027's garment randomization does (RULES: never weaken a randomization range); until then a correction gets a decision record",
        },
        "conversions": CONVERSIONS,
        "derivations": {
            "arcsim_hinge_to_continuum_b": arcsim_hinge.survey(),
            "mujoco_flex_interior_bending": mujoco_flex_operator.survey(),
        },
        "sources": SOURCES,
        "parameters": params,
        "simulators": {"mujoco_flex": _mujoco_mapping(params), "xpbd": _xpbd_mapping()},
        "published_simulation_practice": _practice(),
        "fit_targets": _fit_targets(),
    }


def render() -> str:
    return json.dumps(build(), indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the committed JSON differs from a fresh build")
    args = ap.parse_args(argv)
    text = render()
    if args.check:
        if not OUT_PATH.exists() or OUT_PATH.read_text() != text:
            print(f"{OUT_PATH.relative_to(REPO_ROOT)} is stale: run python -m training.studies.cloth_priors.priors", file=sys.stderr)
            return 1
        print("material_priors.json is up to date")
        return 0
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(text)
    print(f"wrote {OUT_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
