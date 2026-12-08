"""SDXL's reference: diffusers' StableDiffusionXLPipeline on a checkpoint in diffusers' layout, stage by stage.

Writes <out>/fixture.json and <out>/references.safetensors for `turbo-engine verify <out>`:
the token ids of a corpus of prompts through both CLIP tokenizers, a prompt's embeddings and pooled
state, the Euler schedules, one UNet pass with guidance's batch, a short plain-Euler loop from fixed
noise (deterministic, unlike the ancestral sampler) and the VAE's decode of its latents.
Everything runs in float32 on the CPU, so it is the truth the fp16 UNet is measured against.

    python -I Engine/Reference/sdxl_reference.py <snapshot> <out> [--size 512] [--steps 8]
"""

import argparse
import json
import os

import numpy as np
import torch
from diffusers import EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, StableDiffusionXLPipeline
from safetensors.torch import save_file

CORPUS = [
    "masterpiece, best quality, amazing quality, 1girl, solo, long hair, looking at viewer",
    "A Photo of an ASTRONAUT riding a horse on Mars!!",
    "(masterpiece:1.2), (best quality), [low quality], {detailed}, score_9, score_8_up",
    "don't stop   believing\tit's  2026 -- isn't it?",
    "café naïve résumé Ünïcödé façade",
    "東京の夜景, 漂亮的女孩, 한국어",
    "emoji 🙂🔥 and symbols ©®™ <|endoftext|> end",
    "1girl, 3boys, 100 balloons, 4k, 8K, hdr, 1.5x zoom",
    "",
    "very " * 90 + "long prompt",
]
PROMPT = "masterpiece, best quality, amazing quality, 1girl, solo, silver hair, red eyes, smile, cherry blossoms, outdoors"
NEGATIVE = "bad quality, worst quality, worst detail, sketch, censor"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot")
    parser.add_argument("out")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=6.0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)

    pipe = StableDiffusionXLPipeline.from_pretrained(args.snapshot, torch_dtype=torch.float32)
    pipe.to("cpu")
    refs = {}
    meta = {"family": "sdxl", "snapshot": args.snapshot, "size": args.size, "steps": args.steps,
            "guidance": args.guidance, "prompt": PROMPT, "negative": NEGATIVE, "corpus": CORPUS}

    # 1. Tokenizers, as the pipeline calls them (max_length padding, truncation).
    for name, tok in (("tok1", pipe.tokenizer), ("tok2", pipe.tokenizer_2)):
        ids = [tok(t, padding="max_length", max_length=77, truncation=True).input_ids for t in CORPUS]
        refs[f"{name}_ids"] = torch.tensor(ids, dtype=torch.int32)
        meta[f"{name}_class"] = type(tok).__name__

    # 2. The prompt's and the negative's embeddings.
    with torch.no_grad():
        pe, ne, pp, npool = pipe.encode_prompt(PROMPT, negative_prompt=NEGATIVE, do_classifier_free_guidance=True)
    refs["prompt_ids1"] = torch.tensor([pipe.tokenizer(PROMPT, padding="max_length", max_length=77, truncation=True).input_ids], dtype=torch.int32)
    refs["prompt_ids2"] = torch.tensor([pipe.tokenizer_2(PROMPT, padding="max_length", max_length=77, truncation=True).input_ids], dtype=torch.int32)
    refs["prompt_embeds"], refs["pooled"] = pe, pp
    refs["negative_embeds"], refs["negative_pooled"] = ne, npool

    # 3. Schedules: the checkpoint's Euler ancestral and plain Euler, for 8, 28 and 30 steps.
    for steps in (8, 28, 30):
        s = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        s.set_timesteps(steps)
        refs[f"sigmas_{steps}"] = s.sigmas.float()
        refs[f"timesteps_{steps}"] = s.timesteps.float()
        refs[f"init_sigma_{steps}"] = torch.tensor([float(s.init_noise_sigma)])

    # 4. One UNet pass with guidance's batch, at the first step.
    h = w = args.size // 8
    time_ids = torch.tensor([[args.size, args.size, 0, 0, args.size, args.size]] * 2, dtype=torch.float32)
    noise = torch.randn(1, 4, h, w, generator=torch.Generator().manual_seed(1234))
    euler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    euler.set_timesteps(args.steps)
    latents = noise * euler.init_noise_sigma
    context = torch.cat([ne, pe])
    pooled = torch.cat([npool, pp])
    with torch.no_grad():
        t = euler.timesteps[0]
        model_in = euler.scale_model_input(torch.cat([latents] * 2), t)
        out = pipe.unet(model_in, t, encoder_hidden_states=context,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}).sample
    refs["noise"] = noise.permute(0, 2, 3, 1).contiguous()
    refs["unet_input"] = model_in.permute(0, 2, 3, 1).contiguous()
    refs["unet_t"] = torch.tensor([float(t)])
    refs["unet_out"] = out.permute(0, 2, 3, 1).contiguous()

    # 5. A plain-Euler loop with guidance from the same noise, then the decode.
    euler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    euler.set_timesteps(args.steps)
    latents = noise * euler.init_noise_sigma
    with torch.no_grad():
        for t in euler.timesteps:
            model_in = euler.scale_model_input(torch.cat([latents] * 2), t)
            eps = pipe.unet(model_in, t, encoder_hidden_states=context,
                            added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}).sample
            u, c = eps.chunk(2)
            latents = euler.step(u + args.guidance * (c - u), t, latents).prev_sample
            refs[f"loop_{len([k for k in refs if k.startswith('loop_')])}"] = latents.permute(0, 2, 3, 1).contiguous()
        refs["final_latents"] = latents.permute(0, 2, 3, 1).contiguous()
        image = pipe.vae.decode(latents / pipe.vae.config.scaling_factor).sample
    refs["image"] = image.permute(0, 2, 3, 1).contiguous()
    meta["euler_sigmas"] = [float(x) for x in euler.sigmas]

    save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(args.out, "references.safetensors"))
    with open(os.path.join(args.out, "fixture.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    from PIL import Image
    pixels = ((image[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
    Image.fromarray(pixels).save(os.path.join(args.out, "reference.png"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
