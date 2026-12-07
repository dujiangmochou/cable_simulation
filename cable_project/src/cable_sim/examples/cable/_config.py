# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared cost controls for cable examples."""

import math

import warp as wp

from cable_sim.solvers import SolverVBD


def add_gradient_mode(parser, *, differentiable=False):
    choices = [mode.value for mode in SolverVBD.CosseratGradientMode] if differentiable else ["off"]
    parser.add_argument(
        "--gradient-mode",
        choices=choices,
        default="auto" if differentiable else "off",
        help=(
            "off: forward only; frozen-contact: approximate gradients, contact physics retained; "
            "full: all supported derivatives; auto: record only when a Tape is used."
            if differentiable
            else "This demo has a discrete controller and supports forward simulation only."
        ),
    )


def add_contact_mode(parser, *, native_only=False):
    parser.add_argument(
        "--contact-mode",
        choices=("newton",) if native_only else ("barrier", "newton"),
        default="newton" if native_only else "barrier",
        help="newton: native forward contact/friction; barrier: capsule/SDF contact with optional derivatives.",
    )


def add_material_modes(parser, *, plasticity="off"):
    groups = parser.add_mutually_exclusive_group()
    groups.add_argument(
        "--stiffness",
        nargs="+",
        choices=("all", "none", "stretch", "shear", "bend", "twist"),
        default=["all"],
        help="Keep only these material groups, including their damping (default: all).",
    )
    groups.add_argument(
        "--disable-stiffness",
        nargs="+",
        choices=("stretch", "shear", "bend", "twist"),
        help="Remove any of the four material groups, including their damping.",
    )
    parser.add_argument(
        "--plasticity",
        choices=("off", "bend", "bend-twist", "on"),
        help=f"Plastic axes (default: {plasticity}); on is a legacy alias for bend.",
    )
    parser.set_defaults(plasticity_default=plasticity)
    parser.add_argument(
        "--bend-yield-angles",
        type=float,
        nargs=2,
        default=(0.06, 0.1),
        metavar=("BEND1", "BEND2"),
        help="Two bending yield angles [rad]; illustrative values, not calibrated material data.",
    )
    parser.add_argument(
        "--twist-yield-angle",
        type=float,
        default=0.1,
        help="Torsional yield angle [rad]; used only with bend-twist (illustrative default: 0.1).",
    )
    parser.add_argument(
        "--dahl-eps-max",
        type=float,
        default=0.0,
        help="Dahl angular memory amplitude [rad]; zero disables internal friction (default).",
    )
    parser.add_argument(
        "--dahl-tau",
        type=float,
        default=0.05,
        help="Dahl transition angle [rad]; used when --dahl-eps-max is positive.",
    )


def resolve_material_modes(args):
    """Normalize CLI selections without constructing a model or allocating device arrays."""
    modes = args.stiffness
    flags = SolverVBD.CosseratStiffness
    if len(modes) > 1 and ("all" in modes or "none" in modes):
        raise ValueError("--stiffness all/none must be used alone.")
    selected = flags.NONE
    for name in modes:
        selected |= flags[name.upper()]
    if args.disable_stiffness:
        selected = flags.ALL
        for name in args.disable_stiffness:
            selected &= ~flags[name.upper()]
    args.cosserat_stiffness = int(selected)

    plasticity = args.plasticity
    if plasticity == "on":
        plasticity = "bend"
    if getattr(args, "elastic", False):
        if plasticity not in (None, "off"):
            raise ValueError("--elastic conflicts with --plasticity bend/bend-twist.")
        plasticity = "off"
    args.plasticity = plasticity or args.plasticity_default
    if getattr(args, "rod_model", "cosserat") == "der" and args.plasticity != "off":
        raise ValueError("--plasticity bend/bend-twist requires --rod-model cosserat.")
    yields = (*args.bend_yield_angles, args.twist_yield_angle)
    if any(not math.isfinite(value) or value <= 0 for value in yields):
        raise ValueError("Plastic yield angles must be finite and positive.")
    for name in ("dahl_eps_max", "dahl_tau"):
        value = getattr(args, name, 0.0)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Dahl parameters must be finite and nonnegative.")


def material_attributes(args, *, enabled=True):
    """Author the selected demo plastic law; solver masks control stiffness independently."""
    bend = args.bend_yield_angles if args.plasticity != "off" else (0.0, 0.0)
    twist = args.twist_yield_angle if args.plasticity == "bend-twist" else 0.0
    return {
        "vbd:cosserat_enabled": enabled,
        "vbd:cosserat_yield_angles": wp.vec3(*bend, twist),
        "vbd:cosserat_hardening": wp.vec3(0.02, 0.04, 0.0),
        "vbd:dahl_eps_max": getattr(args, "dahl_eps_max", 0.0),
        "vbd:dahl_tau": getattr(args, "dahl_tau", 0.0),
    }
