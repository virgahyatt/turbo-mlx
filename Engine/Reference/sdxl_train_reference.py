"""SDXL LoRA training's reference: the VAE encoder and one training step's loss and gradients, in PyTorch.

Adds <fixture>/train/ to a fixture written by sdxl_reference.py, in float32 on the CPU:

  latents    the fixture's reference image through diffusers' AutoencoderKL encoder: the posterior's mean times
             the scaling factor (what the engine trains on)
  lora       a rank-4 LoRA (alpha 2) by PEFT on the UNet's transformer layers, the 722 Kohya trains, with random
             down and up matrices (up non-zero, so both get gradients), saved under diffusers' names
  loss       ε-prediction's MSE at timestep 500 from that latent and fixed noise, with the prompt's conditioning,
             weighted by min-SNR (γ 5), as the engine's trainer computes it
  grads      the loss's gradient for the down and up matrices of a sample of layers

    python -I Engine/Reference/sdxl_train_reference.py build/fixtures/sdxl
"""

import argparse
import json
import os

import torch
from diffusers import StableDiffusionXLPipeline
from peft import LoraConfig
from safetensors.torch import load_file, save_file

RANK, ALPHA, T, GAMMA = 4, 2.0, 500, 5.0
TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out", "ff.net.0.proj", "ff.net.2"]
SAMPLE = [  # layers whose gradients are recorded
    "down_blocks.1.attentions.0.proj_in",
    "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q",
    "down_blocks.1.attentions.1.transformer_blocks.1.attn2.to_k",
    "down_blocks.2.attentions.0.transformer_blocks.4.ff.net.0.proj",
    "down_blocks.2.attentions.1.transformer_blocks.9.attn1.to_out.0",
    "mid_block.attentions.0.transformer_blocks.5.attn2.to_v",
    "mid_block.attentions.0.proj_out",
    "up_blocks.0.attentions.0.transformer_blocks.2.ff.net.2",
    "up_blocks.0.attentions.2.transformer_blocks.9.attn1.to_v",
    "up_blocks.1.attentions.1.transformer_blocks.0.attn2.to_out.0",
    "up_blocks.1.attentions.2.proj_out",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture")
    args = parser.parse_args()
    meta = json.load(open(os.path.join(args.fixture, "fixture.json")))
    base = load_file(os.path.join(args.fixture, "references.safetensors"))
    out = os.path.join(args.fixture, "train")
    os.makedirs(out, exist_ok=True)

    pipe = StableDiffusionXLPipeline.from_pretrained(meta["snapshot"], torch_dtype=torch.float32)
    vae, unet = pipe.vae, pipe.unet
    refs = {}
    with torch.no_grad():
        image = base["image"].permute(0, 3, 1, 2).clamp(-1, 1)
        latents = vae.encode(image).latent_dist.mean * vae.config.scaling_factor
    refs["image"] = base["image"].clamp(-1, 1).contiguous()
    refs["latents"] = latents.permute(0, 2, 3, 1).contiguous()

    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=TARGETS, init_lora_weights="gaussian"))
    g = torch.Generator().manual_seed(3)
    lora = {}
    layers = 0
    for name, m in unet.named_modules():
        if hasattr(m, "lora_A") and "default" in m.lora_A:
            a, b = m.lora_A["default"].weight, m.lora_B["default"].weight
            with torch.no_grad():
                a.copy_(torch.randn(a.shape, generator=g) / a.shape[1] ** 0.5)
                b.copy_(torch.randn(b.shape, generator=g) * 0.01)
            lora[f"{name}.lora_A.weight"] = a.detach().clone()
            lora[f"{name}.lora_B.weight"] = b.detach().clone()
            layers += 1
    assert layers == 722, f"PEFT adapted {layers} layers"
    save_file(lora, os.path.join(out, "lora.safetensors"))

    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float32) ** 2
    alpha_bar = torch.cumprod(1 - betas, 0)[T]
    noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(4))
    noisy = alpha_bar.sqrt() * latents + (1 - alpha_bar).sqrt() * noise
    snr = alpha_bar / (1 - alpha_bar)
    weight = torch.clamp(snr, max=GAMMA) / snr
    size = meta["size"]
    time_ids = torch.tensor([[size, size, 0, 0, size, size]], dtype=torch.float32)
    pred = unet(noisy, torch.tensor([T]), encoder_hidden_states=base["prompt_embeds"],
                added_cond_kwargs={"text_embeds": base["pooled"], "time_ids": time_ids}).sample
    loss = ((pred - noise) ** 2).mean() * weight
    loss.backward()
    refs["noise"] = noise.permute(0, 2, 3, 1).contiguous()
    refs["loss"] = loss.detach().reshape(1)
    modules = dict(unet.named_modules())
    for name in SAMPLE:
        m = modules[name]
        refs[f"grad_A.{name}"] = m.lora_A["default"].weight.grad.clone()
        refs[f"grad_B.{name}"] = m.lora_B["default"].weight.grad.clone()
    save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out, "references.safetensors"))
    with open(os.path.join(out, "train.json"), "w") as f:
        json.dump({"rank": RANK, "alpha": ALPHA, "t": T, "gamma": GAMMA, "sample": SAMPLE, "layers": layers}, f, indent=1)
    print(f"loss {loss.item():.6f}; wrote {out}")


if __name__ == "__main__":
    main()
