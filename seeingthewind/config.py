"""Builds the settings of a run from configs/base.yaml, the config of a case, and the command line.

train.py saves the result as config.yaml in its output folder. The steps after the training read that file instead.
"""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

BASE = Path(__file__).with_name("base.yaml")  # In an installed package
if not BASE.is_file():  # In a source checkout or an editable install
    BASE = Path(__file__).parents[1] / "configs" / "base.yaml"


def argument_parser(description):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="config of the case, e.g. configs/leaf.yaml")
    parser.add_argument("overrides", nargs="*", help="config values to change, e.g. training.lr=1e-3")
    return parser


def load_config(args):
    """Merges base.yaml, the config of the case, and the command line. Later values replace earlier ones."""
    base = OmegaConf.load(BASE)
    case = OmegaConf.load(args.config)
    if "frame_dt" in case:
        raise ValueError("Put frame_dt under simulation in the case YAML")
    # YAML treats dots as part of the key. Give them the same meaning as on the command line.
    for key in list(case):
        if "." in key:
            if OmegaConf.select(case, key, default=...) is not ...:
                raise ValueError(f"{key} is set twice in {args.config}")
            OmegaConf.update(case, key, case.pop(key))
    OmegaConf.set_struct(base.simulation, True)
    cfg = OmegaConf.merge(base, case)
    OmegaConf.set_struct(cfg, True)
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
