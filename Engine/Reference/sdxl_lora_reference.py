"""SDXL LoRAs' reference: random LoRA files applied by diffusers' own loader (`load_lora_weights`, with peft).

Adds <fixture>/lora/ to a fixture written by sdxl_reference.py: LoRA files in the three spellings SDXL's
come in, each over the same layers of the UNet (attention, feed-forward, the transformers' projections,
LoCon on the resnets' 3 x 3 and 1 x 1 convolutions, a time projection) and of both CLIP encoders:

  kohya      sd-scripts' own: `lora_unet_` + the LDM layout underscored (`input_blocks_4_1_…`),
             `lora_te1_` / `lora_te2_`, lora_down / lora_up with an alpha (most of Civitai's files)
  kohya_dif  the same with diffusers' names after `lora_unet_` (`down_blocks_1_attentions_0_…`)
  peft       diffusers' and PEFT's: `unet.` / `text_encoder.` / `text_encoder_2.`, lora_A / lora_B

The LDM names are written out by hand here, independently of the engine's mapping, and read by
diffusers' own converter: a layer either side places differently shows as a miss. For each file, at
its strength, it records the prompt's and the negative's conditioning through the adapted encoders and
one UNet pass on the fixture's input with that conditioning, in float32 on the CPU.

    python -I Engine/Reference/sdxl_lora_reference.py build/fixtures/sdxl
"""

import argparse
import json
import os

import torch
from diffusers import StableDiffusionXLPipeline
from safetensors.torch import load_file, save_file

RANK, ALPHA, SCALE = 8, 4.0, 0.8

# (LDM name, diffusers name) for the UNet's layers; the LDM side is what Kohya's files say.
UNET = [
    ("input_blocks.4.1.transformer_blocks.0.attn1.to_q", "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q"),
    ("input_blocks.4.1.transformer_blocks.0.attn1.to_k", "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k"),
    ("input_blocks.4.1.transformer_blocks.0.attn1.to_v", "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v"),
    ("input_blocks.4.1.transformer_blocks.0.attn1.to_out.0", "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0"),
    ("input_blocks.4.1.transformer_blocks.1.attn2.to_k", "down_blocks.1.attentions.0.transformer_blocks.1.attn2.to_k"),
    ("input_blocks.5.1.transformer_blocks.1.ff.net.0.proj", "down_blocks.1.attentions.1.transformer_blocks.1.ff.net.0.proj"),
    ("input_blocks.5.1.transformer_blocks.1.ff.net.2", "down_blocks.1.attentions.1.transformer_blocks.1.ff.net.2"),
    ("input_blocks.7.1.proj_in", "down_blocks.2.attentions.0.proj_in"),
    ("input_blocks.8.1.transformer_blocks.9.attn2.to_v", "down_blocks.2.attentions.1.transformer_blocks.9.attn2.to_v"),
    ("middle_block.1.transformer_blocks.3.attn1.to_q", "mid_block.attentions.0.transformer_blocks.3.attn1.to_q"),
    ("middle_block.1.proj_out", "mid_block.attentions.0.proj_out"),
    ("output_blocks.0.1.transformer_blocks.5.ff.net.2", "up_blocks.0.attentions.0.transformer_blocks.5.ff.net.2"),
    ("output_blocks.2.1.transformer_blocks.9.attn2.to_out.0", "up_blocks.0.attentions.2.transformer_blocks.9.attn2.to_out.0"),
    ("output_blocks.4.1.transformer_blocks.0.attn1.to_k", "up_blocks.1.attentions.1.transformer_blocks.0.attn1.to_k"),
    ("output_blocks.5.1.proj_out", "up_blocks.1.attentions.2.proj_out"),
    # LoCon: the resnets' convolutions (3 x 3 and the 1 x 1 shortcut) and a time projection.
    ("input_blocks.2.0.in_layers.2", "down_blocks.0.resnets.1.conv1"),
    ("input_blocks.4.0.skip_connection", "down_blocks.1.resnets.0.conv_shortcut"),
    ("input_blocks.7.0.out_layers.3", "down_blocks.2.resnets.0.conv2"),
    ("middle_block.2.emb_layers.1", "mid_block.resnets.1.time_emb_proj"),
    ("output_blocks.3.0.in_layers.2", "up_blocks.1.resnets.0.conv1"),
    ("output_blocks.8.0.out_layers.3", "up_blocks.2.resnets.2.conv2"),
]
# The encoders' layers (same names everywhere): before the second-to-last state, and bigG's last
# layer, which only its pooled state reads. Not k_proj / v_proj: diffusers 0.38 with transformers 5
# leaves those out of the encoders (the engine finds them as it finds q_proj).
TE1 = ["text_model.encoder.layers.3.self_attn.q_proj", "text_model.encoder.layers.9.mlp.fc1",
       "text_model.encoder.layers.10.self_attn.out_proj"]
TE2 = ["text_model.encoder.layers.12.self_attn.q_proj", "text_model.encoder.layers.30.mlp.fc2",
       "text_model.encoder.layers.31.self_attn.out_proj"]


def module(root, name):
    m = root
    if name.startswith("text_model.") and not hasattr(root, "text_model"):
        name = name[len("text_model."):]  # transformers 5's CLIP has no text_model level
    for part in name.split("."):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


def matrices(layer, g):
    """Random down / up for a linear or convolutional layer, as the files store them: down [r, in(, kh, kw)],
    up [out, r(, 1, 1)]; large enough to move the output well past rounding."""
    w = layer.weight
    if w.ndim == 4:
        out, inp, kh, kw = w.shape
        down = torch.randn(RANK, inp, kh, kw, generator=g) / (inp * kh * kw) ** 0.5
        up = torch.randn(out, RANK, 1, 1, generator=g) * 0.05
    else:
        out, inp = w.shape
        down = torch.randn(RANK, inp, generator=g) / inp ** 0.5
        up = torch.randn(out, RANK, generator=g) * 0.05
    return down, up


def under(name):
    return name.replace(".", "_")


def load(pipe, path, name):
    """`load_lora_weights`, step by step: diffusers' own conversion of the file (Kohya's LDM names
    included, `lora_state_dict` with the UNet's config), then its loaders for each component.
    diffusers 0.38 looks the encoders' layers up as `text_model.encoder.…`, a level transformers 5's
    CLIPTextModel no longer has (CLIPTextModelWithProjection still does) and finds none there: that
    level is dropped from the keys of an encoder without it, nothing else changes."""
    state, alphas = pipe.lora_state_dict(path, unet_config=pipe.unet.config)[:2]

    def flatten(d):
        if not d:
            return d
        flat = {}
        for k, v in d.items():
            prefix = k.split(".", 1)[0]
            if prefix in ("text_encoder", "text_encoder_2") and not hasattr(getattr(pipe, prefix), "text_model"):
                k = k.replace(".text_model.", ".", 1)
            flat[k] = v
        return flat

    state, alphas = flatten(state), flatten(alphas)
    pipe.load_lora_into_unet(state, alphas, pipe.unet, adapter_name=name, _pipeline=pipe)
    for prefix, encoder in (("text_encoder", pipe.text_encoder), ("text_encoder_2", pipe.text_encoder_2)):
        pipe.load_lora_into_text_encoder(state, alphas, encoder, prefix=prefix, adapter_name=name, _pipeline=pipe)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", help="a fixture written by sdxl_reference.py")
    args = parser.parse_args()
    meta = json.load(open(os.path.join(args.fixture, "fixture.json")))
    base = load_file(os.path.join(args.fixture, "references.safetensors"))
    out_dir = os.path.join(args.fixture, "lora")
    os.makedirs(out_dir, exist_ok=True)

    pipe = StableDiffusionXLPipeline.from_pretrained(meta["snapshot"], torch_dtype=torch.float32)
    pipe.to("cpu")
    g = torch.Generator().manual_seed(7)
    layers = {}  # one set of matrices, written in each spelling
    for ldm, dif in UNET:
        layers[("unet", ldm, dif)] = matrices(module(pipe.unet, dif), g)
    for te, names, enc in (("te1", TE1, pipe.text_encoder), ("te2", TE2, pipe.text_encoder_2)):
        for n in names:
            layers[(te, n, n)] = matrices(module(enc, n), g)

    files = {"kohya": {}, "kohya_dif": {}, "peft": {}}
    for (part, ldm, dif), (down, up) in layers.items():
        if part == "unet":
            stems = {"kohya": "lora_unet_" + under(ldm), "kohya_dif": "lora_unet_" + under(dif), "peft": "unet." + dif}
        else:
            kohya = f"lora_{part}_" + under(dif)
            stems = {"kohya": kohya, "kohya_dif": kohya,
                     "peft": ("text_encoder." if part == "te1" else "text_encoder_2.") + dif}
        for fmt, stem in stems.items():
            if fmt == "peft":
                # PEFT has no alpha: its scale is alpha / rank, folded into up here.
                files[fmt][f"{stem}.lora_A.weight"] = down.contiguous()
                files[fmt][f"{stem}.lora_B.weight"] = (up * (ALPHA / RANK)).contiguous()
            else:
                files[fmt][f"{stem}.lora_down.weight"] = down.contiguous()
                files[fmt][f"{stem}.lora_up.weight"] = up.contiguous()
                files[fmt][f"{stem}.alpha"] = torch.tensor(ALPHA)

    refs, entries = {}, []
    t = base["unet_t"]
    size = meta["size"]
    time_ids = torch.tensor([[size, size, 0, 0, size, size]] * 2, dtype=torch.float32)
    model_in = base["unet_input"].permute(0, 3, 1, 2).contiguous()
    for fmt, tensors in files.items():
        path = os.path.join(out_dir, f"{fmt}.safetensors")
        save_file(tensors, path)
        load(pipe, path, fmt)
        pipe.set_adapters([fmt], adapter_weights=[SCALE])
        # Every layer of the file adapted, on each side.
        adapted = sum(1 for _, m in pipe.unet.named_modules() if hasattr(m, "lora_A") and fmt in m.lora_A)
        adapted += sum(1 for enc in (pipe.text_encoder, pipe.text_encoder_2)
                       for _, m in enc.named_modules() if hasattr(m, "lora_A") and fmt in m.lora_A)
        assert adapted == len(layers), f"{fmt}: diffusers adapted {adapted} of {len(layers)} layers"
        with torch.no_grad():
            pe, ne, pp, npool = pipe.encode_prompt(meta["prompt"], negative_prompt=meta["negative"],
                                                   do_classifier_free_guidance=True)
            out = pipe.unet(model_in, t, encoder_hidden_states=torch.cat([ne, pe]),
                            added_cond_kwargs={"text_embeds": torch.cat([npool, pp]), "time_ids": time_ids}).sample
        refs[f"{fmt}_prompt_embeds"], refs[f"{fmt}_pooled"] = pe, pp
        refs[f"{fmt}_negative_embeds"], refs[f"{fmt}_negative_pooled"] = ne, npool
        refs[f"{fmt}_unet_out"] = out.permute(0, 2, 3, 1).contiguous()
        moved = ((refs[f"{fmt}_unet_out"] - base["unet_out"]).pow(2).mean() / base["unet_out"].pow(2).mean()).sqrt()
        print(f"{fmt}: {adapted} layers; the UNet pass moved {moved:.1%} (RMS) from the plain one")
        pipe.delete_adapters(fmt)
        entries.append({"file": f"{fmt}.safetensors", "format": fmt, "scale": SCALE, "layers": len(layers)})

    save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out_dir, "references.safetensors"))
    with open(os.path.join(out_dir, "lora.json"), "w") as f:
        json.dump(entries, f, indent=1)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
