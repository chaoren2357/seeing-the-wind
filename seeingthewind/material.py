"""Estimates the material of the object with a vision-language model (Sec. 3.1 of the paper).

Usage: python -m seeingthewind.material configs/my_video.yaml [--model MODEL] [key=value ...]

Set OPENAI_API_KEY in the environment to use the OpenAI API.

Reads video.mp4, gaussians.ply, and parts.npy from the scene folder. For each part of the object,
the model sees the first video frame and an image of the part alone.
Writes material.json to the same folder: one entry for each part, in ascending order of the values in parts.npy.
"""

import base64
import json
from pathlib import Path
from typing import Literal

import imageio.v2 as imageio
import numpy as np
from openai import OpenAI
from pydantic import BaseModel, Field

from .camera import Camera
from .config import argument_parser, load_config
from .scene import Gaussians

PROMPT = """The first image is a frame of a video. The second image shows one object of this frame, without the rest.
What is this object, and what is it made of? Then use common knowledge to estimate the properties of the material:
- the density in kg/m^3 (water has 1000)
- the Young's modulus in Pa (soft rubber has about 1e6, wood 1e10, steel 2e11)
- the Poisson's ratio
- the type for everyday use: elastic if it returns to its shape, elastoplastic if it keeps a dent, viscoplastic if it
  flows slowly like dough
- the yield stress in Pa and the viscosity in Pa s (0 if they do not matter for this type)
If the object has several materials, use the one that matters most for how the object bends and moves."""


class Material(BaseModel):
    object: str
    material: str
    density: float = Field(gt=1, lt=30000)
    youngs_modulus: float = Field(gt=1e3, lt=1e12)
    poisson_ratio: float = Field(ge=0, le=0.49)
    type: Literal["elastic", "elastoplastic", "viscoplastic"]
    yield_stress: float = Field(ge=0)
    viscosity: float = Field(ge=0)


def ask(client, model, images):
    content = [{"type": "text", "text": PROMPT}]
    for image in images:
        png = base64.b64encode(imageio.imwrite("<bytes>", image, format="png")).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}})
    messages = [{"role": "user", "content": content}]
    completion = client.chat.completions.parse(model=model, messages=messages, response_format=Material)
    return completion.choices[0].message.parsed


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--model", default="gpt-6-luna", help="any model that sees images and gives structured output")
    args = parser.parse_intermixed_args()
    cfg = load_config(args)
    folder = Path(cfg.scene.path)

    frame = np.asarray(imageio.get_reader(folder / "video.mp4").get_data(0))
    means = Gaussians.load(folder / "gaussians.ply", "cpu").means
    u, v = Camera(cfg.camera, "cpu").project(means).round().long().numpy().T
    parts = np.load(folder / "parts.npy")

    client, answers = OpenAI(), []
    for part in np.unique(parts):
        only_part = np.full_like(frame, 255)
        pixels = v[parts == part], u[parts == part]
        only_part[pixels] = frame[pixels]
        answers.append({"model": args.model, **ask(client, args.model, [frame, only_part]).model_dump()})
        print(json.dumps(answers[-1]))
    (folder / "material.json").write_text(json.dumps(answers, indent=2) + "\n")


if __name__ == "__main__":
    main()
