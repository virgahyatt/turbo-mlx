"""The built-in models, ported from the removed app's ModelCatalog.swift.

Each entry pins the Hugging Face commit it was checked with, and lists the files its family reads, so a
download fetches exactly what the engine needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Families by what they make.
IMAGE, VIDEO, AUDIO, MODEL3D, TAGGER = "image", "video", "audio", "3d", "tagger"


@dataclass(frozen=True)
class Companion:
    """Another checkpoint a family needs (LTX-2.3: Gemma 3 12B as its text encoder; TRELLIS.2: TRELLIS v1's structure
    decoder, DINOv3 and BiRefNet). `role` names it to the engine: "text_encoder" goes as `text_encoder_path`, any
    other role in `companion_paths`."""

    repo: str
    revision: str
    patterns: tuple[str, ...]
    role: str = "text_encoder"


@dataclass(frozen=True)
class Model:
    id: str  # short id used by the MCP tools
    name: str
    detail: str
    family: str
    repo: str
    revision: str
    size_gb: float
    memory_gb: int
    license: str
    variant: str | None = None
    quantize: int | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    # What guidance steers away from when the caller gives no negative prompt (the checkpoint's
    # recommended one); None: the family's own (nothing, or zeros).
    default_negative: str | None = None

    # ---- family traits (ModelFamily in the app) ----
    @property
    def is_ltx(self) -> bool:
        return self.family in ("ltx-2", "ltx-2.5")

    @property
    def is_wan(self) -> bool:
        return self.family == "wan-2.2"

    @property
    def is_video(self) -> bool:
        return self.is_ltx or self.is_wan

    @property
    def media(self) -> str:
        if self.is_video:
            return VIDEO
        if self.family in ("idol", "trellis2"):
            return MODEL3D
        if self.family in ("minimax-music3", "moss-soundeffect"):
            return AUDIO
        if self.family == "wd-tagger":
            return TAGGER
        return IMAGE

    @property
    def is_upscaler(self) -> bool:
        return self.family == "seedvr2"

    @property
    def is_klein_base(self) -> bool:
        return self.family in ("flux2-klein", "flux3-klein") and "base" in (self.variant or self.repo).lower()

    @property
    def takes_reference_image(self) -> bool:
        return self.is_video or self.family in (
            "flux2-klein", "flux3-klein", "qwen-image-edit", "sensenova", "seedvr2", "idol", "trellis2",
        )

    @property
    def requires_reference_image(self) -> bool:
        return self.family in ("qwen-image-edit", "seedvr2", "idol", "trellis2")

    @property
    def takes_loras(self) -> bool:
        return self.family in ("z-image-turbo", "flux2-klein", "flux3-klein", "qwen-image", "qwen-image-edit", "ltx-2", "ltx-2.5",
                               "sdxl", "wan-2.2")

    @property
    def trains_loras(self) -> bool:
        """LoRA training in the engine (train_lora)."""
        return self.family == "sdxl"

    @property
    def produces_alpha(self) -> bool:
        return self.family == "ming"

    @property
    def size_multiple(self) -> int:
        if self.is_ltx:
            return 64
        return 32 if self.family in ("sensenova", "sdxl") else 16

    @property
    def supports_guidance(self) -> bool:
        if self.family in ("ming", "moss-image", "qwen-image", "qwen-image-edit", "idol", "trellis2", "moss-soundeffect", "sdxl",
                           "wan-2.2"):
            return True
        if self.family in ("flux2-klein", "flux3-klein"):
            return self.is_klein_base
        return False

    @property
    def supports_negative_prompt(self) -> bool:
        return self.supports_guidance and self.family not in ("ming", "flux3-klein", "idol", "trellis2")

    @property
    def supports_half_precision(self) -> bool:
        return self.family in ("z-image-turbo", "qwen-image", "qwen-image-edit")

    def default_steps(self, quality: bool = False) -> int:
        if quality and self.is_ltx:
            return 30
        return {
            "ming": 12, "z-image-turbo": 9, "flux2-klein": 50 if self.is_klein_base else 4,
            "flux3-klein": 50 if self.is_klein_base else 16, "moss-image": 50, "qwen-image": 20,
            "qwen-image-edit": 20, "sensenova": 8, "ltx-2": 8, "ltx-2.5": 8, "wan-2.2": 40, "seedvr2": 1, "idol": 50,
            "trellis2": 12, "minimax-music3": 30, "moss-soundeffect": 100, "sdxl": 28, "wd-tagger": 1,
        }[self.family]

    def step_range(self, quality: bool = False) -> tuple[int, int]:
        if quality and self.is_ltx:
            return (10, 50)
        return {
            "ming": (4, 40), "z-image-turbo": (4, 20), "flux2-klein": (10, 60) if self.is_klein_base else (2, 12),
            "flux3-klein": (10, 60) if self.is_klein_base else (4, 32), "moss-image": (10, 60),
            "qwen-image": (10, 50), "qwen-image-edit": (10, 50), "sensenova": (4, 16), "ltx-2": (4, 8),
            "ltx-2.5": (4, 8), "wan-2.2": (4, 50), "seedvr2": (1, 1), "idol": (10, 100), "trellis2": (4, 50), "minimax-music3": (8, 30),
            "moss-soundeffect": (10, 200), "sdxl": (10, 60), "wd-tagger": (1, 1),
        }[self.family]

    def default_guidance(self, quality: bool = False) -> float:
        if quality and self.is_ltx:
            return 3.0
        if self.family == "flux3-klein":
            return 3.5 if self.is_klein_base else 1.0
        if self.family in ("moss-image", "idol"):
            return 3.0
        if self.family == "trellis2":
            return 7.5
        if self.family == "sdxl":
            return 6.0
        if self.family == "wan-2.2":
            return 3.5
        if self.family in ("qwen-image", "qwen-image-edit", "moss-soundeffect") or self.is_klein_base:
            return 4.0
        return 1.0

    # ---- what to download ----
    @property
    def components(self) -> list[str]:
        f = self.family
        if f == "ming":
            return ["mllm", "connector", "mlp", "transformer", "vae"]
        if f in ("z-image-turbo", "flux2-klein", "flux3-klein", "moss-image", "qwen-image", "qwen-image-edit"):
            return ["transformer", "text_encoder", "vae"]
        if f == "moss-soundeffect":
            return ["text_encoder"]
        if f == "sdxl":
            return ["unet", "text_encoder", "text_encoder_2", "vae"]
        return []

    @property
    def download_patterns(self) -> list[str]:
        weights = [p for c in self.components for p in (f"{c}/*.safetensors", f"{c}/*.json")]
        f = self.family
        if f == "ming":
            return weights
        if f == "z-image-turbo":
            return weights + ["tokenizer/*"]
        if f in ("flux2-klein", "qwen-image", "qwen-image-edit"):
            return weights + ["tokenizer/**", "added_tokens.json", "chat_template.jinja"]
        if f == "flux3-klein":
            return weights + ["LICENSE.md", "NOTICE.md", "README.md"]
        if f == "moss-image":
            return weights + ["tokenizer/*", "scheduler/*.json", "model_index.json", "LICENSE", "README.md"]
        if f == "ltx-2":
            return ["LICENSE", "README.md", "config.json", "embedded_config.json", "quantize_config.json",
                    "split_model.json", "transformer-distilled-1.1.safetensors", "connector.safetensors",
                    "vae_decoder.safetensors", "vae_encoder.safetensors", "audio_vae.safetensors",
                    "vocoder.safetensors", "spatial_upscaler_x2_v1_1.safetensors",
                    "spatial_upscaler_x2_v1_1_config.json"]
        if f == "ltx-2.5":
            return ["LICENSE", "README.md", "embedded_config.json", "quantize_config.json", "split_model.json",
                    "transformer-distilled.safetensors", "connector.safetensors", "text_encoder.safetensors",
                    "text_encoder_config.json", "tokenizer.json", "tokenizer_config.json",
                    "vae_decoder_conv.safetensors", "vae_encoder_conv.safetensors", "audio_vae.safetensors",
                    "vocoder.safetensors", "spatial_upscaler_x2_v1_0.safetensors",
                    "spatial_upscaler_x2_v1_0_config.json"]
        if f == "wan-2.2":
            # The two experts in fp16 (Comfy-Org's repack of the official weights; the rest comes with the companion).
            return ["split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors",
                    "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors"]
        if f == "seedvr2":
            return ["README.md", "seedvr2_ema_3b_fp16.safetensors", "ema_vae_fp16.safetensors"]
        if f == "sensenova":
            return ["README.md", "config.json", "model.safetensors.index.json", "model-*.safetensors", "tokenizer.json"]
        if f == "idol":
            return ["config.json", "denoiser.safetensors", "decoder.safetensors", "decoder_gs.safetensors",
                    "birefnet.safetensors", "dinov3/config.json", "dinov3/model.safetensors", "vae/config.json",
                    "vae/model.safetensors", "LICENSE", "NOTICE", "README.md", "dinov3/LICENSE.md"]
        if f == "trellis2":
            # The image-to-3D pipeline's networks (the encoders, for training, are left out).
            return ["pipeline.json", "README.md"] + [
                f"ckpts/{name}.{ext}" for ext in ("json", "safetensors") for name in (
                    "ss_flow_img_dit_1_3B_64_bf16", "slat_flow_img2shape_dit_1_3B_512_bf16",
                    "slat_flow_img2shape_dit_1_3B_1024_bf16", "slat_flow_imgshape2tex_dit_1_3B_512_bf16",
                    "slat_flow_imgshape2tex_dit_1_3B_1024_bf16", "shape_dec_next_dc_f16c32_fp16", "tex_dec_next_dc_f16c32_fp16")]
        if f == "minimax-music3":
            return ["LICENSE", "README.md", "config.json", "model.safetensors.index.json", "model-*.safetensors",
                    "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
        if f == "sdxl":
            return weights + ["tokenizer/*", "tokenizer_2/*", "scheduler/*.json", "model_index.json", "README.md"]
        if f == "wd-tagger":
            return ["model.onnx", "selected_tags.csv", "README.md"]
        if f == "moss-soundeffect":
            return weights + ["README.md", "model_index.json", "mlx/*.safetensors", "transformer/config.json",
                              "vae/config.json", "scheduler/*.json", "tokenizer/*"]
        raise ValueError(f"no download patterns for {f}")

    @property
    def quality_files(self) -> list[str]:
        """LTX's dev transformer, only needed for quality=True."""
        return ["transformer-dev.safetensors"] if self.is_ltx else []

    @property
    def companions(self) -> tuple[Companion, ...]:
        if self.family == "trellis2":
            return (
                # TRELLIS v1's sparse structure decoder, which TRELLIS.2's pipeline.json names.
                Companion(repo="microsoft/TRELLIS-image-large", revision="25e0d31ffbebe4b5a97464dd851910efc3002d96",
                          patterns=("ckpts/ss_dec_conv3d_16l8_fp16.json", "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
                                    "README.md"), role="structure"),
                # The picture's encoder (gated: accept Meta's DINOv3 licence on Hugging Face).
                Companion(repo="facebook/dinov3-vitl16-pretrain-lvd1689m", revision="ea8dc2863c51be0a264bab82070e3e8836b02d51",
                          patterns=("config.json", "model.safetensors", "LICENSE.md", "README.md"), role="dinov3"),
                # The cutout (MIT), in place of the reference's RMBG-2.0 (non-commercial, gated): the same network.
                Companion(repo="ZhengPeng7/BiRefNet", revision="e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
                          patterns=("config.json", "model.safetensors", "README.md"), role="birefnet"),
            )
        c = self.companion
        return (c,) if c else ()

    @property
    def companion(self) -> Companion | None:
        """The text encoder a family reads beside its own checkpoint (LTX-2.3, Wan 2.2)."""
        if self.family == "wan-2.2":
            # umT5-XXL, its tokenizer, the VAE and the configs from the official diffusers release (its experts are
            # float32, 114 GB, so they come from the fp16 repack instead).
            return Companion(
                repo="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                revision="596658fd9ca6b7b71d5057529bbf319ecbc61d74",
                patterns=("text_encoder/*", "tokenizer/*", "vae/*", "model_index.json", "transformer/config.json", "README.md"),
            )
        if self.family == "ltx-2":
            return Companion(
                repo="mlx-community/gemma-3-12b-it-4bit",
                revision="86cc6a8dedbc456dd0e4af01a9d09f396f77e558",
                patterns=("*.json", "*.safetensors", "tokenizer.model"),
            )
        return None


def _m(**kw) -> Model:
    return Model(**kw)


CATALOG: list[Model] = [
    _m(id="ming-image", name="Ming-Image 0.1 Design", family="ming",
       detail="Graphic design and typography with a transparent background: posters, cards, UI, logos.",
       repo="joeynyc/Ming-Image-0.1-Design-mflux-q8-te5", revision="3adb8aaef779f9b3fa4621acebeba97bb4010d42",
       size_gb=19.2, memory_gb=24, license="MIT"),
    _m(id="z-image-turbo-q4", name="Z-Image Turbo (4-bit)", family="z-image-turbo",
       detail="Photorealistic images with legible text, in 9 steps. The lighter 4-bit version.",
       repo="mflux-community/z-image-turbo-mflux-q4", revision="f427e257d8e6ffa03edd4d9ac554a05809da456c",
       size_gb=5.9, memory_gb=16, license="Apache 2.0"),
    _m(id="z-image-turbo-q8", name="Z-Image Turbo (8-bit)", family="z-image-turbo",
       detail="Photorealistic images with legible text, in 9 steps. The 8-bit version, closer to the original.",
       repo="mflux-community/z-image-turbo-mflux-q8", revision="4ccff28917346aa9daae49cd3c477cf5260a242c",
       size_gb=11.0, memory_gb=24, license="Apache 2.0"),
    _m(id="flux2-klein-4b", name="FLUX.2 Klein 4B", family="flux2-klein", variant="flux2-klein-4b",
       detail="Black Forest Labs' distilled model: an image in 4 steps, the fastest here. Edits reference images.",
       repo="mflux-community/flux2-klein-4b-mflux-q4", revision="794cd159538149ad9830848508c31f0ea7088e58",
       size_gb=4.6, memory_gb=24, license="Apache 2.0"),
    _m(id="flux3-klein", name="FLUX 3 Image Klein", family="flux3-klein", variant="flux3-image-klein", quantize=8,
       detail="Black Forest Labs' newest model: photos and legible text in 16 steps; edits a reference image. "
              "Gated repo: accept the licence on Hugging Face and set HF_TOKEN.",
       repo="black-forest-labs/flux-3-image-klein", revision="337337621b8526e120f2275d250242f4a6bedd75",
       size_gb=20.3, memory_gb=16, license="FLUX Kommunity"),
    _m(id="moss-image", name="MOSS-Image", family="moss-image", quantize=8,
       detail="OpenMOSS's 5B model with Qwen3.5: long text in English and Chinese, layouts from JSON prompts. Slow.",
       repo="mlx-community/MOSS-Image-SFT-bf16", revision="ea698e99312015505884559ebad94b4a5a0d0753",
       size_gb=27.2, memory_gb=16, license="Apache 2.0"),
    _m(id="moss-image-base", name="MOSS-Image Base", family="moss-image", quantize=8,
       detail="The base (pre-SFT) checkpoint of MOSS-Image: same text and JSON-layout prompts, without the fine-tuning. Slow.",
       repo="OpenMOSS-Team/MOSS-Image-Base", revision="85975793d8b3d432f1b6e27f352abaa4c2a4c0d3",
       size_gb=27.2, memory_gb=16, license="Apache 2.0"),
    _m(id="sensenova-u1.5", name="SenseNova-U1.5", family="sensenova",
       detail="SenseTime's unified model: photos, posters and infographics with legible text, in 8 steps; edits a reference image.",
       repo="mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit", revision="ff6d0c2dfe21b19891ae4551e11fcc99f6aa82ae",
       size_gb=11.8, memory_gb=16, license="Apache 2.0"),
    _m(id="ltx-2.3-q4", name="LTX-2.3 (4-bit)", family="ltx-2",
       detail="Lightricks' video model with sound: a clip from a prompt, or from images as first/last frames.",
       repo="dgrauet/ltx-2.3-mlx-q4", revision="56a5866d638ecfe37c54d348e88938235185c2d4",
       size_gb=28.5, memory_gb=32, license="LTX-2 Community"),
    _m(id="ltx-2.3-q8", name="LTX-2.3 (8-bit)", family="ltx-2",
       detail="Lightricks' video model with sound. The 8-bit version, closer to the original.",
       repo="dgrauet/ltx-2.3-mlx-q8", revision="6671a7572a530862d1d60ce393b5d93491e3f76b",
       size_gb=37.8, memory_gb=64, license="LTX-2 Community"),
    _m(id="ltx-2.5-q4", name="LTX-2.5 (4-bit)", family="ltx-2.5",
       detail="Lightricks' newer video model with sound; follows multi-shot prompts and can pick the clip length. "
              "Gated repo: accept the licence on Hugging Face and set HF_TOKEN.",
       repo="dgrauet/ltx-2.5-mlx-q4", revision="e9a20add8c5937fcab635fb8e7a52926487a5776",
       size_gb=28.8, memory_gb=32, license="LTX-2 Community"),
    _m(id="wan2.2-i2v-a14b", name="Wan 2.2 I2V A14B (8-bit)", family="wan-2.2", quantize=8,
       detail="Wan-AI's image-to-video model: animates a first frame (optionally to a last one) at 16 fps, no sound; "
              "strong motion and anime. Slow: 40 steps with two 14B experts.",
       repo="Comfy-Org/Wan_2.2_ComfyUI_Repackaged", revision="5df3a4a3ed0628002308022198249dbbbd045d09",
       size_gb=69.1, memory_gb=64, license="Apache 2.0",
       default_negative="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
                        "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
                        "三条腿，背景人很多，倒着走"),
    _m(id="qwen-image-2512", name="Qwen-Image 2512", family="qwen-image",
       detail="Alibaba's 20B model: rich scenes and long text inside the image. Thorough but slow: 20 steps.",
       repo="mflux-community/qwen-image-2512-mflux-q4", revision="f30c76ff30977000ffdc27fafdd4516bb1c3b44e",
       size_gb=27.6, memory_gb=32, license="Apache 2.0"),
    _m(id="qwen-image-edit-2511", name="Qwen-Image Edit 2511", family="qwen-image-edit",
       detail="Alibaba's 20B editor: changes the reference picture as the prompt says and keeps the rest.",
       repo="mflux-community/qwen-image-edit-2511-mflux-q4", revision="3c74aab7dd79e6a8148c329cbca78c00c049ec3b",
       size_gb=29.0, memory_gb=32, license="Apache 2.0"),
    _m(id="seedvr2-3b", name="SeedVR2 Upscaler 3B", family="seedvr2",
       detail="ByteDance's upscaler: enlarges a picture 2-4x with sharper, faithful detail, in one step. No prompt.",
       repo="numz/SeedVR2_comfyUI", revision="09ced71023636e9bc8cdf9cdecfb2625d1e691e8",
       size_gb=7.3, memory_gb=16, license="Apache 2.0"),
    _m(id="idol", name="Idol", family="idol",
       detail="Sperid Labs' Idol: one picture of one object becomes a 3D object (Gaussian splats) as a GLB. No prompt.",
       repo="ddalcu/Idol-MLX-Serve-8bit", revision="12fbe4b06ef7cc377100b8f60238a6824546cacc",
       size_gb=3.0, memory_gb=16, license="Apache 2.0 / DINOv3 License"),
    _m(id="trellis2", name="TRELLIS.2 4B", family="trellis2",
       detail="Microsoft's TRELLIS.2: one picture of one object becomes a textured 3D mesh (GLB with PBR textures, "
              "about 200k faces). No prompt. About 3 minutes. Needs DINOv3 (gated: accept Meta's licence on "
              "Hugging Face and set HF_TOKEN).",
       repo="microsoft/TRELLIS.2-4B", revision="af44b45f2e35a493886929c6d786e563ec68364d",
       size_gb=17.5, memory_gb=64, license="MIT / DINOv3 License"),
    _m(id="minimax-music3-4bit", name="MiniMax-Music3 (4-bit)", family="minimax-music3",
       detail="MiniMax's music model: a description and lyrics become a complete song with vocals, up to 6 minutes.",
       repo="mlx-community/MiniMax-Music3-4bit", revision="c7ea32923b245fe5afc22d740a1936ad2ac590f3",
       size_gb=9.2, memory_gb=16, license="MiniMax-Music3 Community License"),
    _m(id="minimax-music3-8bit", name="MiniMax-Music3 (8-bit)", family="minimax-music3",
       detail="MiniMax's music model, 8-bit version, closer to the original.",
       repo="mlx-community/MiniMax-Music3-8bit", revision="10aa4ca578d04c6f5256c1bc22fc8405a09602b5",
       size_gb=14.2, memory_gb=24, license="MiniMax-Music3 Community License"),
    # Last among the image models, so a request that names no model never lands on it.
    _m(id="wai-illustrious-sdxl", name="WAI-NSFW-Illustrious SDXL v15", family="sdxl",
       detail="WAI0731's Illustrious XL fine-tune (SDXL): anime and illustration, including explicit adult content. "
              "Prompt in Danbooru-style tags starting with \"masterpiece, best quality, amazing quality\"; "
              "832x1216 or 1024x1024, 28 steps, CFG 6. Not for photos or text in the image.",
       repo="John6666/wai-nsfw-illustrious-sdxl-v150-sdxl", revision="dd4893626fc4d5559300c43a67b8ebe3375c469d",
       size_gb=6.9, memory_gb=24, license="FAIPL-1.0-SD", tags=("nsfw",),
       default_negative="bad quality, worst quality, worst detail, sketch, censor"),
    # Not a generator: captions training pictures for train_lora / tag_images (Danbooru tags, what Illustrious reads).
    _m(id="wd-tagger", name="WD EVA02-Large Tagger v3", family="wd-tagger",
       detail="SmilingWolf's anime image tagger: Danbooru tags for a picture, to caption LoRA training pictures "
              "(tag_images, train_lora). Runs on the CPU.",
       repo="SmilingWolf/wd-eva02-large-tagger-v3", revision="b25b82a03f7282e41aa2f257a52c7583b710bd1c",
       size_gb=1.3, memory_gb=4, license="Apache 2.0"),
    _m(id="moss-soundeffect", name="MOSS-SoundEffect", family="moss-soundeffect",
       detail="OpenMOSS's sound-effect model: a description becomes up to 30 s of sound. No music or speech.",
       repo="mlx-community/MOSS-SoundEffect-v2.0-bf16", revision="71a08a420dcac61b73fc1f721d56ac41078973bf",
       size_gb=8.4, memory_gb=16, license="Apache 2.0"),
]

BY_ID: dict[str, Model] = {m.id: m for m in CATALOG}


def find(model_id: str) -> Model:
    if model_id in BY_ID:
        return BY_ID[model_id]
    for m in CATALOG:  # also accept the Hugging Face repo id
        if m.repo == model_id:
            return m
    raise KeyError(f"unknown model {model_id!r}; call list_models for the ids")
