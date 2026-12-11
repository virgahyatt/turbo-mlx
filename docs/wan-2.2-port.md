# Wan 2.2 I2V-A14B port

Status: builds and runs on the Mac Studio (832 × 480, 33 frames, 20 steps: 27.7 min, 58.6 GB peak). LoRAs:
written, not yet built. The Mac Studio is the only machine that can build the engine (it needs
Xcode for MLX's Metal shaders) and hold the model.

## What it is

`wan2.2-i2v-a14b` in the catalog, family `wan-2.2`, through `generate_video` with a `first_frame` (and optionally a
`last_frame`): 16 fps, 4k + 1 frames (5 to 121, so up to 7.5 s), sides multiples of 16 within 1280 × 704, no sound.
Defaults follow `wan/configs/wan_i2v_A14B.py`: 40 UniPC steps, shift 5, guidance 3.5, the official Chinese negative
prompt, the high-noise expert for timesteps ≥ 900.

Weights (≈ 69 GB): the two experts from Comfy-Org's fp16 repack of the official weights
(`Comfy-Org/Wan_2.2_ComfyUI_Repackaged`, 28.6 GB each); umT5-XXL, its tokenizer, the VAE and the configs from
`Wan-AI/Wan2.2-I2V-A14B-Diffusers` as the companion. Both official releases store the experts in float32
(114 GB). The experts are read as bf16 and their blocks quantized to 8 bits on loading (≈ 15 GB each); umT5 stays
bf16 (11 GB) and goes after the prompts with Save memory.

## Checked so far (without the engine)

- `UnigramTokenizer` against `tokenizers` 0.23.3 on umT5's `tokenizer.json`: 27 of 27 prompts id for id (Chinese,
  Japanese, emoji, added tokens, unknown characters, spacing, truncation at 512).
- Weight names: the transformer's renames map the diffusers, official and Comfy-Org namings onto the module's 1,095
  parameters exactly; the VAE's 194 and umT5's 242 likewise.
- `WanScheduler` (UniPC) against mlx-video's `FlowUniPCScheduler` on a synthetic field: identical timesteps and
  latents at 4, 8, 20 and 40 steps.
- Patchify, unpatchify, the I2V mask, the VAE's temporal interleave and the 3-axis rotary table against the
  reference's layouts: identical.

## Next

1. Build on the Mac Studio (`scripts/build-engine.sh`) and fix what the compiler finds.
2. Parity, as the other families have it: a `verify-wan` fixture from mlx-video (or diffusers) for umT5's states,
   one transformer block and the full forward at a small size, the VAE's encode and decode of a short clip.
3. A first clip at 832 × 480, 33 frames, then 81; measure time and peak memory, set `memory_gb`.
4. LoRAs (written): the `wan` table renames official, diffusers and Kohya keys onto the port's layers (all 1,200
   keys of lightx2v's files resolve, 400 layers); a file named `*high_noise*` goes on the high-noise expert, `*low_noise*`
   on the low-noise one, others on both; adapters are cast to the quantized layers' compute dtype. For lightx2v's
   4-step pair: `generate_video(..., loras=[both], steps=4, guidance=1, sampler="euler")`.
5. Then Wan 2.2 Animate (character + motion video).
