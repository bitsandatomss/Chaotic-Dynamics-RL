"""Command line entry point: ``pas atlas``, ``pas figures``, ..."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .atlas import AtlasConfig, run_atlas
from .climate import ClimateConfig, run_climate
from .data import DataConfig
from .delay import run_delay
from .design import run_design
from .hybrid import HybridConfig, run_hybrid
from .lorenz import LorenzConfig, run_lorenz
from .models import TrainConfig
from .plotting import make_atlas_figures, make_hybrid_figures


def _atlas_config(args: argparse.Namespace) -> AtlasConfig:
    data = DataConfig(
        length=args.length,
        train_ics=args.train_ics,
        val_ics=args.val_ics,
        test_ics=args.test_ics,
        train_steps=args.train_steps,
        test_steps=args.test_steps,
        p_train=args.p_train,
        p_test=args.p_test,
        kind_train=args.kind_train,
        kind_test=args.kind_test,
        seed=args.seed,
        boundary=args.boundary,
    )
    train = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        activation=args.activation,
        seed=args.seed,
        device=args.device or "auto",
        verbose=args.verbose,
    )
    return AtlasConfig(
        data=data,
        train=train,
        cell_tol=args.cell_tol,
        compute_dynamics=not args.no_dynamics,
    )


def cmd_atlas(args: argparse.Namespace) -> None:
    cfg = _atlas_config(args)
    df = run_atlas(
        args.rules,
        cfg,
        args.out,
        resume=not args.no_resume,
        save_every=args.save_every,
        verbose=not args.quiet,
    )
    if not args.no_plots:
        examples = None
        if not args.no_examples:
            examples = [int(r) for r in args.examples.split(",") if r.strip()]
        make_atlas_figures(df, args.out, example_rules=examples, example_config=cfg)


def cmd_figures(args: argparse.Namespace) -> None:
    csv_path = Path(args.out) / "atlas.csv"
    if not csv_path.exists():
        raise SystemExit(f"missing {csv_path}; run `pas atlas` first")
    df = pd.read_csv(csv_path)
    cfg = _atlas_config(args)
    manifest = csv_path.with_name("atlas_config.json")
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        cfg = AtlasConfig(
            data=DataConfig(**saved["data"]),
            train=TrainConfig(**saved["train"]),
            cell_tol=saved["cell_tol"],
            compute_dynamics=saved["compute_dynamics"],
        )
    examples = None
    if not args.no_examples:
        examples = [int(r) for r in args.examples.split(",") if r.strip()]
    make_atlas_figures(
        df,
        args.out,
        example_rules=examples,
        example_config=cfg,
    )


def cmd_hybrid(args: argparse.Namespace) -> None:
    base = _atlas_config(args)
    cfg = HybridConfig(
        data=base.data,
        train=base.train,
        members=args.members,
        budgets=tuple(float(x) for x in args.budgets.split(",") if x.strip()),
        policies=tuple(p.strip() for p in args.policies.split(",") if p.strip()),
        split=args.split,
        cell_tol=args.cell_tol,
    )
    rules = [int(r) for r in args.rules.split(",") if r.strip()]
    df = run_hybrid(rules, cfg, args.out, verbose=not args.quiet)
    if not args.no_plots:
        make_hybrid_figures(df, args.out)


def cmd_lorenz(args: argparse.Namespace) -> None:
    cfg = LorenzConfig(
        n_vars=args.n_vars,
        F=args.F,
        dt=args.dt,
        train_ics=args.train_ics,
        val_ics=args.val_ics,
        test_ics=args.test_ics,
        train_steps=args.train_steps,
        test_steps=args.test_steps,
        train_scale=args.train_scale,
        test_scale=args.test_scale,
        seed=args.seed,
    )
    train = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        activation="tanh",
        seed=args.seed,
        device=args.device or "auto",
        verbose=not args.quiet,
    )
    run_lorenz(
        cfg,
        train,
        members=args.members,
        budgets=tuple(float(x) for x in args.budgets.split(",") if x.strip()),
        policies=tuple(p.strip() for p in args.policies.split(",") if p.strip()),
        out_dir=args.out,
        verbose=not args.quiet,
    )


def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--train-ics", type=int, default=1)
    p.add_argument("--val-ics", type=int, default=1)
    p.add_argument("--test-ics", type=int, default=16)
    p.add_argument("--train-steps", type=int, default=8)
    p.add_argument("--test-steps", type=int, default=64)
    p.add_argument("--p-train", type=float, default=0.1)
    p.add_argument("--p-test", type=float, default=0.5)
    p.add_argument("--kind-train", default="mixture", choices=["mixture", "bernoulli", "single"])
    p.add_argument("--kind-test", default="bernoulli", choices=["mixture", "bernoulli", "single"])
    p.add_argument("--boundary", default="periodic", choices=["periodic", "fixed"])
    p.add_argument("--seed", type=int, default=0)


def _add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--activation", default="relu", choices=["relu", "gelu", "tanh"])
    p.add_argument("--device", default=None)
    p.add_argument("--verbose", action="store_true")


def cmd_climate(args):
    cfg = ClimateConfig(
        **{name: getattr(args, name) for name in ClimateConfig.__dataclass_fields__}
    )
    print(run_climate(cfg, args.out).to_string(index=False))


def cmd_design(args):
    print(run_design(args.out, args.seeds).to_string(index=False))


def cmd_delay(args):
    print(run_delay(args.atlas, args.out, args.delays, args.seeds).to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pas", description="Predictability-Aware Surrogate Science")
    sub = p.add_subparsers(dest="command", required=True)
    design = sub.add_parser("design", help="choose rule queries to reduce density forecast error")
    design.add_argument("--out", default="runs/design")
    design.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    design.set_defaults(func=cmd_design)
    d = sub.add_parser("delay", help="measure error after delayed local rule identification")
    d.add_argument("--atlas", default="runs/atlas-v3")
    d.add_argument("--out", default="runs/delay")
    d.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16, 32])
    d.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    d.set_defaults(func=cmd_delay)
    c = sub.add_parser("climate", help="compare learned laws on unseen Lorenz-96 forcing")
    c.add_argument("--out", default="runs/climate")
    for name, default in vars(ClimateConfig()).items():
        if isinstance(default, tuple):
            c.add_argument("--" + name, nargs="+", type=type(default[0]), default=default)
        else:
            c.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    c.set_defaults(func=cmd_climate)

    a = sub.add_parser(
        "atlas", help="train one surrogate per elementary rule and map predictability"
    )
    a.add_argument("--rules", default="all", help="'all' or comma-separated rule numbers")
    a.add_argument("--out", default="runs/atlas")
    a.add_argument("--cell-tol", type=float, default=0.05)
    a.add_argument("--save-every", type=int, default=8)
    a.add_argument("--no-resume", action="store_true")
    a.add_argument("--no-dynamics", action="store_true", help="skip exact feature measurements")
    a.add_argument("--no-plots", action="store_true")
    a.add_argument("--no-examples", action="store_true", help="skip example space-time diagrams")
    a.add_argument("--examples", default="0,30,90,110")
    a.add_argument("--quiet", action="store_true")
    _add_data_args(a)
    _add_train_args(a)
    a.set_defaults(func=cmd_atlas)

    h = sub.add_parser("hybrid", help="compare exact-oracle scheduling policies at fixed budgets")
    h.add_argument(
        "--rules",
        default="0,4,30,90,110,150,170,184,106,255",
        help="comma-separated rule numbers",
    )
    h.add_argument("--out", default="runs/hybrid")
    h.add_argument("--members", type=int, default=5)
    h.add_argument("--budgets", default="0,0.05,0.1,0.2,0.4,1.0")
    h.add_argument(
        "--policies",
        default="surrogate,random,uncertainty,cell_uncertainty,hybrid,exact",
    )
    h.add_argument("--split", default="test", choices=["test", "test_iid", "val"])
    h.add_argument("--cell-tol", type=float, default=0.05)
    h.add_argument("--no-dynamics", action="store_true")
    h.add_argument("--no-plots", action="store_true")
    h.add_argument("--quiet", action="store_true")
    _add_data_args(h)
    _add_train_args(h)
    h.set_defaults(func=cmd_hybrid)

    lp = sub.add_parser("lorenz", help="Lorenz-96 surrogate and oracle-budget demo")
    lp.add_argument("--out", default="runs/lorenz")
    lp.add_argument("--n-vars", type=int, default=40)
    lp.add_argument("--F", type=float, default=8.0)
    lp.add_argument("--dt", type=float, default=0.05)
    lp.add_argument("--train-ics", type=int, default=4)
    lp.add_argument("--val-ics", type=int, default=2)
    lp.add_argument("--test-ics", type=int, default=8)
    lp.add_argument("--train-steps", type=int, default=200)
    lp.add_argument("--test-steps", type=int, default=400)
    lp.add_argument("--train-scale", type=float, default=1.0)
    lp.add_argument("--test-scale", type=float, default=2.0)
    lp.add_argument("--members", type=int, default=5)
    lp.add_argument("--budgets", default="0,0.1,0.3,0.5,1.0")
    lp.add_argument(
        "--policies",
        default="surrogate,random,uncertainty,exact",
    )
    lp.add_argument("--quiet", action="store_true")
    lp.add_argument("--seed", type=int, default=0)
    _add_train_args(lp)
    lp.set_defaults(func=cmd_lorenz, hidden=64, epochs=200, batch_size=1024)

    f = sub.add_parser("figures", help="re-render figures from an existing atlas.csv")
    f.add_argument("--out", default="runs/atlas")
    f.add_argument("--cell-tol", type=float, default=0.05)
    f.add_argument("--no-dynamics", action="store_true")
    f.add_argument("--no-examples", action="store_true")
    f.add_argument("--examples", default="0,30,90,110")
    _add_data_args(f)
    _add_train_args(f)
    f.set_defaults(func=cmd_figures)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
