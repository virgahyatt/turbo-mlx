"""Records a TRELLIS.2 fixture for `turbo-engine verify-trellis2` from trellis2-mlx (gtrg55/trellis2-mlx, the MLX
port of microsoft/TRELLIS.2 this family follows): its pipeline run once on a picture, with every noise it draws and
the intermediate results kept.

    cd trellis2-mlx && HF_HOME=... python trellis2_reference.py picture.png fixture.safetensors [seed] [steps]

Saved (float32 unless said): `image` (the prepared picture, uint8 [S, S, 3]); `cond512`, `cond1024` (DINOv3's
tokens); `noise_structure` [1, 4096, 8] (tokens in x, y, z order), `noise_shape_lr`, `noise_shape`, `noise_texture`;
`z_s` (the structure latent as tokens); `coords` (int32 [N, 3], the 32³ structure), `shape_lr`, `coords_hr`, `shape`,
`texture` (the latents, denormalized); `mesh_vertices`, `mesh_faces` (counts, int32), `attributes` (the texture
voxels' 6 channels) and `attribute_coords`.
"""

import sys

import numpy as np
import torch
from PIL import Image
from safetensors.numpy import save_file

sys.path.insert(0, ".")
from mlx_backend.pipeline import create_mlx_pipeline  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 12

pipeline = create_mlx_pipeline(weights_path="weights/TRELLIS.2-4B")
image = pipeline.preprocess_image(Image.open(src))
rec: dict[str, np.ndarray] = {"image": np.ascontiguousarray(np.array(image).astype(np.uint8))}

noises: list[torch.Tensor] = []
_randn = torch.randn


def randn(*args, **kwargs):
    t = _randn(*args, **kwargs)
    noises.append(t.clone())
    return t


torch.randn = randn

_get_cond = pipeline.get_cond


def get_cond(image, resolution, include_neg_cond=True):
    c = _get_cond(image, resolution, include_neg_cond)
    rec[f"cond{resolution}"] = c["cond"].float().numpy()
    return c


pipeline.get_cond = get_cond

decoder = pipeline.models["sparse_structure_decoder"]
_decode = decoder.forward


def decode(z):
    rec["z_s"] = z.float().reshape(z.shape[0], z.shape[1], -1).permute(0, 2, 1).contiguous().numpy()
    return _decode(z)


decoder.forward = decode

_sss = pipeline.sample_sparse_structure


def sample_sparse_structure(*args, **kwargs):
    coords = _sss(*args, **kwargs)
    rec["coords"] = coords[:, 1:].int().numpy()
    return coords


pipeline.sample_sparse_structure = sample_sparse_structure

shape_decoder = pipeline.models["shape_slat_decoder"]
_upsample = shape_decoder.upsample


def upsample(x, upsample_times):
    rec["shape_lr"] = x.feats.float().numpy()
    return _upsample(x, upsample_times)


shape_decoder.upsample = upsample

_cascade = pipeline.sample_shape_slat_cascade


def cascade(*args, **kwargs):
    slat, res = _cascade(*args, **kwargs)
    rec["coords_hr"] = slat.coords[:, 1:].int().numpy()
    rec["shape"] = slat.feats.float().numpy()
    return slat, res


pipeline.sample_shape_slat_cascade = cascade

_tex = pipeline.sample_tex_slat


def sample_tex(*args, **kwargs):
    slat = _tex(*args, **kwargs)
    rec["texture"] = slat.feats.float().numpy()
    return slat


pipeline.sample_tex_slat = sample_tex


# One call of each flow model, inputs and output, for checking a single forward pass.
def record_first_call(name, model, sparse):
    forward = model.forward

    def call(x, t, cond, **kwargs):
        out = forward(x, t, cond, **kwargs)
        if f"call_{name}_out" not in rec:
            if sparse:
                feats = x.feats
                if kwargs.get("concat_cond") is not None:
                    feats = torch.cat([feats, kwargs["concat_cond"].feats], dim=-1)
                rec[f"call_{name}_x"] = feats.float().unsqueeze(0).numpy()
                rec[f"call_{name}_coords"] = x.coords[:, 1:].int().numpy()
                rec[f"call_{name}_out"] = out.feats.float().unsqueeze(0).numpy()
            else:
                rec[f"call_{name}_x"] = x.float().reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1).contiguous().numpy()
                rec[f"call_{name}_out"] = out.float().reshape(out.shape[0], out.shape[1], -1).permute(0, 2, 1).contiguous().numpy()
            rec[f"call_{name}_t"] = t.float().numpy() / 1000
            rec[f"call_{name}_cond"] = cond.float().numpy()
        return out

    model.forward = call


record_first_call("structure", pipeline.models["sparse_structure_flow_model"], False)
record_first_call("shape512", pipeline.models["shape_slat_flow_model_512"], True)
record_first_call("texture", pipeline.models["tex_slat_flow_model_1024"], True)

mesh = pipeline.run(
    image, seed=seed, preprocess_image=False,
    sparse_structure_sampler_params={"steps": steps, "guidance_strength": 7.5},
    shape_slat_sampler_params={"steps": steps, "guidance_strength": 7.5},
    tex_slat_sampler_params={"steps": steps, "guidance_strength": 1.0},
    pipeline_type="1024_cascade",
)[0]
torch.randn = _randn

names = ["noise_structure", "noise_shape_lr", "noise_shape", "noise_texture"]
for name, t in zip(names, noises):
    t = t.float()
    if name == "noise_structure":
        t = t.reshape(t.shape[0], t.shape[1], -1).permute(0, 2, 1)
    else:
        t = t.unsqueeze(0)
    rec[name] = np.ascontiguousarray(t.numpy())
rec["mesh_vertices"] = np.array([mesh.vertices.shape[0]], dtype=np.int32)
rec["mesh_faces"] = np.array([mesh.faces.shape[0]], dtype=np.int32)
rec["attributes"] = mesh.attrs.float().numpy()
rec["attribute_coords"] = mesh.coords.int().numpy()
rec = {k: np.ascontiguousarray(v) for k, v in rec.items()}
save_file(rec, dst)
print({k: (v.shape, str(v.dtype)) for k, v in rec.items()})
