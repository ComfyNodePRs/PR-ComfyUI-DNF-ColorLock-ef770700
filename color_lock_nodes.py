from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image, ImageFilter


def _pil_from_tensor(frame: torch.Tensor) -> Image.Image:
    array = (
        frame.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0
    ).round().astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _tensor_from_pil(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy())


def _resize_reference(reference: Image.Image, size: tuple[int, int]) -> Image.Image:
    if reference.size == size:
        return reference
    return reference.resize(size, Image.Resampling.LANCZOS)


def _rgb_to_ycbcr(array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    red = array[..., 0]
    green = array[..., 1]
    blue = array[..., 2]
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    cb = (blue - luminance) / 1.772
    cr = (red - luminance) / 1.402
    return luminance, cb, cr


def _ycbcr_to_rgb(luminance: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    red = luminance + 1.402 * cr
    blue = luminance + 1.772 * cb
    green = (luminance - 0.299 * red - 0.114 * blue) / 0.587
    return np.clip(np.stack([red, green, blue], axis=-1), 0.0, 1.0)


def _blur_chroma(channel: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0.0:
        return channel
    encoded = np.clip((channel + 0.5) * 255.0, 0.0, 255.0).round().astype(np.uint8)
    blurred = Image.fromarray(encoded, mode="L").filter(
        ImageFilter.GaussianBlur(radius=float(radius))
    )
    return np.asarray(blurred, dtype=np.float32) / 255.0 - 0.5


class DNFSpatialChromaLock:
    """Use reference chroma while keeping generated luminance and geometry."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "generated": ("IMAGE",),
                "reference": ("IMAGE",),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "reference_chroma_boost": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.01},
                ),
                "chroma_blur": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.25},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("color_locked",)
    FUNCTION = "apply"
    CATEGORY = "DNF/Color Lock"

    def apply(
        self,
        generated,
        reference,
        strength,
        reference_chroma_boost,
        chroma_blur,
    ):
        outputs = []
        reference_count = int(reference.shape[0])
        for index, generated_frame in enumerate(generated):
            reference_frame = reference[min(index, reference_count - 1)]
            generated_image = _pil_from_tensor(generated_frame)
            reference_image = _resize_reference(
                _pil_from_tensor(reference_frame), generated_image.size
            )

            generated_rgb = np.asarray(generated_image, dtype=np.float32) / 255.0
            reference_rgb = np.asarray(reference_image, dtype=np.float32) / 255.0
            generated_y, generated_cb, generated_cr = _rgb_to_ycbcr(generated_rgb)
            _, reference_cb, reference_cr = _rgb_to_ycbcr(reference_rgb)

            reference_cb = _blur_chroma(reference_cb, chroma_blur)
            reference_cr = _blur_chroma(reference_cr, chroma_blur)
            reference_cb = np.clip(reference_cb * reference_chroma_boost, -0.5, 0.5)
            reference_cr = np.clip(reference_cr * reference_chroma_boost, -0.5, 0.5)

            mixed_cb = generated_cb * (1.0 - strength) + reference_cb * strength
            mixed_cr = generated_cr * (1.0 - strength) + reference_cr * strength
            result = _ycbcr_to_rgb(generated_y, mixed_cb, mixed_cr)
            result_image = Image.fromarray(
                (result * 255.0).round().astype(np.uint8), mode="RGB"
            )
            outputs.append(_tensor_from_pil(result_image))
        return (torch.stack(outputs, dim=0),)


def _fit_image(
    image: Image.Image,
    target_width: int,
    target_height: int,
    fit_mode: str,
    background: tuple[int, int, int],
    resampling: Image.Resampling,
) -> Image.Image:
    if fit_mode == "stretch":
        return image.resize((target_width, target_height), resampling)
    scale = min(target_width / image.width, target_height / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    resized = image.resize((width, height), resampling)
    canvas = Image.new("RGB", (target_width, target_height), background)
    canvas.paste(
        resized,
        ((target_width - width) // 2, (target_height - height) // 2),
    )
    return canvas


def _median_cut_palette(pixels: np.ndarray, colors: int) -> list[tuple[int, int, int]]:
    if colors <= 0 or pixels.size == 0:
        return []
    pixels = np.asarray(pixels, dtype=np.uint8).reshape(-1, 3)
    unique = np.unique(pixels, axis=0)
    if len(unique) <= colors:
        return [tuple(int(value) for value in row) for row in unique]
    strip = Image.fromarray(pixels.reshape(1, -1, 3), mode="RGB")
    quantized = strip.quantize(
        colors=colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    palette = quantized.getpalette()
    counts = sorted(quantized.getcolors() or [], reverse=True)
    result = []
    for _, palette_index in counts:
        offset = palette_index * 3
        color = tuple(int(value) for value in palette[offset : offset + 3])
        if color not in result:
            result.append(color)
    return result[:colors]


def _balanced_reference_palette(
    reference: Image.Image,
    total_colors: int,
    chroma_colors: int,
    chroma_threshold: float,
) -> list[tuple[int, int, int]]:
    pixels = np.asarray(reference.convert("RGB"), dtype=np.uint8).reshape(-1, 3)
    chroma = pixels.max(axis=1).astype(np.int16) - pixels.min(axis=1).astype(np.int16)
    chromatic_mask = chroma >= round(chroma_threshold * 255.0)

    chroma_slots = max(1, min(int(chroma_colors), total_colors - 1))
    neutral_slots = total_colors - chroma_slots
    chromatic = _median_cut_palette(pixels[chromatic_mask], chroma_slots)
    neutral = _median_cut_palette(pixels[~chromatic_mask], neutral_slots)

    combined = []
    for color in chromatic + neutral:
        if color not in combined:
            combined.append(color)

    if len(combined) < total_colors:
        for color in _median_cut_palette(pixels, total_colors):
            if color not in combined:
                combined.append(color)
            if len(combined) >= total_colors:
                break

    if not combined:
        combined = [(0, 0, 0)]
    while len(combined) < total_colors:
        combined.append(combined[-1])
    return combined[:total_colors]


def _palette_image(colors: list[tuple[int, int, int]]) -> Image.Image:
    flat = [component for color in colors for component in color]
    flat.extend([0] * (768 - len(flat)))
    palette = Image.new("P", (1, 1))
    palette.putpalette(flat[:768])
    return palette


def _palette_swatch(
    colors: list[tuple[int, int, int]], columns: int = 16, cell: int = 32
) -> Image.Image:
    rows = max(1, math.ceil(len(colors) / columns))
    swatch = Image.new("RGB", (columns * cell, rows * cell), (24, 24, 24))
    for index, color in enumerate(colors):
        left = (index % columns) * cell
        top = (index // columns) * cell
        block = Image.new("RGB", (cell, cell), color)
        swatch.paste(block, (left, top))
    return swatch


class DNFReferencePaletteFinalize:
    """Quantize against a source-derived palette with reserved chromatic slots."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "reference": ("IMAGE",),
                "target_width": (
                    "INT",
                    {"default": 256, "min": 16, "max": 2048, "step": 1},
                ),
                "target_height": (
                    "INT",
                    {"default": 256, "min": 16, "max": 2048, "step": 1},
                ),
                "fit_mode": (["contain", "stretch"],),
                "background": (["green", "gray", "white", "black"],),
                "downscale": (["nearest", "lanczos"],),
                "palette_colors": (["16", "32", "64", "128", "256"],),
                "chroma_colors": (
                    "INT",
                    {"default": 48, "min": 1, "max": 255, "step": 1},
                ),
                "chroma_threshold": (
                    "FLOAT",
                    {"default": 0.06, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "dither": (["none", "floyd"],),
                "preview_scale": (
                    "INT",
                    {"default": 4, "min": 1, "max": 16, "step": 1},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("final_image", "nearest_preview", "reference_palette")
    FUNCTION = "finalize"
    CATEGORY = "DNF/Color Lock"

    def finalize(
        self,
        image,
        reference,
        target_width,
        target_height,
        fit_mode,
        background,
        downscale,
        palette_colors,
        chroma_colors,
        chroma_threshold,
        dither,
        preview_scale,
    ):
        backgrounds = {
            "green": (0, 255, 0),
            "gray": (128, 128, 128),
            "white": (255, 255, 255),
            "black": (0, 0, 0),
        }
        resampling = (
            Image.Resampling.NEAREST
            if downscale == "nearest"
            else Image.Resampling.LANCZOS
        )
        dither_mode = (
            Image.Dither.NONE
            if dither == "none"
            else Image.Dither.FLOYDSTEINBERG
        )
        total_colors = int(palette_colors)
        reserved_chroma = min(int(chroma_colors), total_colors - 1)

        finals = []
        previews = []
        swatches = []
        reference_count = int(reference.shape[0])
        for index, frame in enumerate(image):
            reference_frame = reference[min(index, reference_count - 1)]
            fitted = _fit_image(
                _pil_from_tensor(frame),
                target_width,
                target_height,
                fit_mode,
                backgrounds[background],
                resampling,
            )
            fitted_reference = _fit_image(
                _pil_from_tensor(reference_frame),
                target_width,
                target_height,
                fit_mode,
                backgrounds[background],
                resampling,
            )
            colors = _balanced_reference_palette(
                fitted_reference,
                total_colors,
                reserved_chroma,
                chroma_threshold,
            )
            palette = _palette_image(colors)
            final = fitted.quantize(palette=palette, dither=dither_mode).convert("RGB")
            preview = final.resize(
                (target_width * preview_scale, target_height * preview_scale),
                Image.Resampling.NEAREST,
            )
            swatch = _palette_swatch(colors)
            finals.append(_tensor_from_pil(final))
            previews.append(_tensor_from_pil(preview))
            swatches.append(_tensor_from_pil(swatch))
        return (
            torch.stack(finals, dim=0),
            torch.stack(previews, dim=0),
            torch.stack(swatches, dim=0),
        )


NODE_CLASS_MAPPINGS = {
    "DNFSpatialChromaLock": DNFSpatialChromaLock,
    "DNFReferencePaletteFinalize": DNFReferencePaletteFinalize,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DNFSpatialChromaLock": "DNF 原图空间色度锁定（不叠图）",
    "DNFReferencePaletteFinalize": "DNF 原图调色板优先限色",
}
