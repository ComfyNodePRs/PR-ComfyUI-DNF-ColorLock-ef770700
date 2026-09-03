from __future__ import annotations

from collections import deque

import numpy as np
import torch
from PIL import Image, ImageFilter


def _to_rgb_u8(frame: torch.Tensor) -> np.ndarray:
    return (frame.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)[..., :3]


def _to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array.astype(np.float32) / 255.0)


def _resize_rgb(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(array, mode="RGB")
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def _neighbor_count(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8), 1)
    total = np.zeros(mask.shape, dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            if dx != 1 or dy != 1:
                total += padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return total


def _dilate(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1)
    result = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            result |= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return result


def _erode(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, constant_values=False)
    result = np.ones_like(mask)
    for dy in range(3):
        for dx in range(3):
            result &= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return result


def _largest_component(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best: list[tuple[int, int]] = []
    for y, x in zip(*np.nonzero(mask)):
        if visited[y, x]:
            continue
        queue = deque([(int(y), int(x))])
        visited[y, x] = True
        component: list[tuple[int, int]] = []
        while queue:
            cy, cx = queue.popleft()
            component.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
        if len(component) > len(best):
            best = component
    result = np.zeros_like(mask)
    for y, x in best:
        result[y, x] = True
    return result


def _fill_small_holes(mask: np.ndarray, maximum_area: int) -> np.ndarray:
    if maximum_area <= 0:
        return mask
    inverse = ~mask
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    result = mask.copy()
    for y, x in zip(*np.nonzero(inverse)):
        if visited[y, x]:
            continue
        queue = deque([(int(y), int(x))])
        visited[y, x] = True
        component: list[tuple[int, int]] = []
        touches_border = False
        while queue:
            cy, cx = queue.popleft()
            component.append((cy, cx))
            touches_border |= cy in (0, height - 1) or cx in (0, width - 1)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < height and 0 <= nx < width and inverse[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
        if not touches_border and len(component) <= maximum_area:
            for cy, cx in component:
                result[cy, cx] = True
    return result


def _foreground_mask(reference: np.ndarray, candidate: np.ndarray, tolerance: float) -> np.ndarray:
    _, width, _ = reference.shape
    band = max(2, width // 32)

    def row_distance(array: np.ndarray) -> np.ndarray:
        borders = np.concatenate([array[:, :band], array[:, -band:]], axis=1)
        background = np.median(borders.astype(np.float32), axis=1)[:, None, :]
        delta = array.astype(np.float32) - background
        luminance = np.abs(0.299 * delta[..., 0] + 0.587 * delta[..., 1] + 0.114 * delta[..., 2])
        chroma = np.max(delta, axis=-1) - np.min(delta, axis=-1)
        rgb_distance = np.sqrt(np.mean(delta * delta, axis=-1))
        return np.maximum(rgb_distance, 0.65 * np.abs(chroma) + 0.35 * luminance)

    threshold = float(tolerance) * 255.0
    mask = (row_distance(reference) > threshold) | (row_distance(candidate) > threshold)
    mask = _erode(_dilate(mask))
    mask = _largest_component(mask)
    return _fill_small_holes(mask, maximum_area=6)


def _rgb_to_ycbcr(array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = array.astype(np.float32) / 255.0
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * red + 0.587 * green + 0.114 * blue
    return y, (blue - y) / 1.772, (red - y) / 1.402


def _ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    red = y + 1.402 * cr
    blue = y + 1.772 * cb
    green = (y - 0.299 * red - 0.114 * blue) / 0.587
    return np.clip(np.stack([red, green, blue], axis=-1), 0.0, 1.0)


def _boost_saturation(array: np.ndarray, gain: float, mask: np.ndarray) -> np.ndarray:
    hsv = np.asarray(Image.fromarray(array, mode="RGB").convert("HSV"), dtype=np.uint8).copy()
    saturation = hsv[..., 1].astype(np.float32)
    saturation[mask] = np.clip(saturation[mask] * float(gain), 0.0, 255.0)
    hsv[..., 1] = saturation.round().astype(np.uint8)
    return np.asarray(Image.fromarray(hsv, mode="HSV").convert("RGB"), dtype=np.uint8).copy()


def _head_region(mask: np.ndarray) -> np.ndarray:
    rows, _ = np.nonzero(mask)
    result = np.zeros_like(mask, dtype=bool)
    if not len(rows):
        return result
    top, bottom = int(rows.min()), int(rows.max())
    head_bottom = min(mask.shape[0] - 1, top + max(6, int(round((bottom - top + 1) * 0.24))))
    result[top : head_bottom + 1] = mask[top : head_bottom + 1]
    return result


def _reference_detail(reference_y: np.ndarray, radius: float = 0.85) -> np.ndarray:
    source = Image.fromarray(np.clip(reference_y * 255.0, 0, 255).round().astype(np.uint8), mode="L")
    blurred = np.asarray(source.filter(ImageFilter.GaussianBlur(radius=float(radius))), dtype=np.float32) / 255.0
    return reference_y - blurred


def _snap_luminance(array: np.ndarray, mask: np.ndarray, steps: int) -> np.ndarray:
    if not np.any(mask):
        return array
    y, cb, cr = _rgb_to_ycbcr(array)
    values = y[mask]
    low, high = np.percentile(values, (1.0, 99.0))
    if high - low < 1e-4:
        return array
    levels = max(6, int(steps))
    normalized = np.clip((y - low) / (high - low), 0.0, 1.0)
    snapped = np.round(normalized * (levels - 1)) / float(levels - 1)
    y[mask] = low + snapped[mask] * (high - low)
    return (_ycbcr_to_rgb(y, cb, cr) * 255.0).round().astype(np.uint8)


def _intrinsic_color_outline(array: np.ndarray, boundary: np.ndarray, strength: float) -> np.ndarray:
    if not np.any(boundary) or float(strength) <= 0.0:
        return array.copy()
    amount = float(np.clip(strength, 0.0, 1.0))
    hsv = np.asarray(Image.fromarray(array, mode="RGB").convert("HSV"), dtype=np.uint8).copy()
    saturation = hsv[..., 1].astype(np.float32)
    value = hsv[..., 2].astype(np.float32)
    value_scale = 1.0 - 0.50 * amount
    shaded_value = value * value_scale
    shaded_value = np.maximum(shaded_value, np.minimum(value, 18.0))
    value[boundary] = shaded_value[boundary]
    saturation[boundary] = np.clip(saturation[boundary] * (1.0 + 0.12 * amount), 0.0, 255.0)
    hsv[..., 1] = saturation.round().astype(np.uint8)
    hsv[..., 2] = value.round().astype(np.uint8)
    return np.asarray(Image.fromarray(hsv, mode="HSV").convert("RGB"), dtype=np.uint8).copy()


def _palette_from_pixels(pixels: np.ndarray, colors: int) -> np.ndarray:
    unique = np.unique(pixels.reshape(-1, 3), axis=0)
    if len(unique) <= colors:
        return unique.astype(np.uint8)
    strip = Image.fromarray(pixels.reshape(1, -1, 3), mode="RGB")
    quantized = strip.quantize(colors=int(colors), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    raw_palette = np.asarray(quantized.getpalette(), dtype=np.uint8).reshape(-1, 3)
    used = sorted(quantized.getcolors() or [], reverse=True)
    return np.asarray([raw_palette[index] for _, index in used], dtype=np.uint8)


def _map_to_palette(pixels: np.ndarray, palette: np.ndarray) -> np.ndarray:
    result = np.empty_like(pixels)
    weights = np.asarray([2.0, 4.0, 1.0], dtype=np.float32)
    for start in range(0, len(pixels), 4096):
        chunk = pixels[start : start + 4096].astype(np.float32)
        delta = chunk[:, None, :] - palette[None, :, :].astype(np.float32)
        distance = np.sum(delta * delta * weights[None, None, :], axis=2)
        result[start : start + len(chunk)] = palette[np.argmin(distance, axis=1)]
    return result


def _clean_binary_edge(mask: np.ndarray, passes: int) -> np.ndarray:
    result = mask.copy()
    support = _dilate(mask)
    for _ in range(max(0, int(passes))):
        neighbors = _neighbor_count(result)
        result |= (~result) & support & (neighbors >= 5)
        result &= ~(result & (neighbors <= 1))
        result = _largest_component(result)
    return _fill_small_holes(result, maximum_area=6)


class DNFPixelPerfectFinalize:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pixel_image": ("IMAGE",), "reference": ("IMAGE",),
            "mask_tolerance": ("FLOAT", {"default": 0.065, "min": 0.01, "max": 0.30, "step": 0.005}),
            "reference_color_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "reference_tone_strength": ("FLOAT", {"default": 0.48, "min": 0.0, "max": 1.0, "step": 0.01}),
            "saturation_gain": ("FLOAT", {"default": 1.24, "min": 0.5, "max": 2.0, "step": 0.01}),
            "foreground_colors": ("INT", {"default": 192, "min": 32, "max": 256, "step": 8}),
            "cleanup_passes": ("INT", {"default": 1, "min": 0, "max": 3, "step": 1}),
            "outline_width": ("INT", {"default": 1, "min": 1, "max": 2, "step": 1}),
            "outline_strength": ("FLOAT", {"default": 0.64, "min": 0.0, "max": 1.0, "step": 0.01}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("final_original_background", "green_edge_check", "subject_mask")
    FUNCTION = "finalize"
    CATEGORY = "DNF/Pixel Perfect"

    def finalize(self, pixel_image, reference, mask_tolerance, reference_color_strength,
                 reference_tone_strength, saturation_gain, foreground_colors,
                 cleanup_passes, outline_width, outline_strength):
        finals, green_checks, masks = [], [], []
        reference_count = int(reference.shape[0])
        for index, pixel_frame in enumerate(pixel_image):
            candidate = _to_rgb_u8(pixel_frame)
            height, width, _ = candidate.shape
            reference_rgb = _resize_rgb(_to_rgb_u8(reference[min(index, reference_count - 1)]), (width, height))
            mask = _clean_binary_edge(_foreground_mask(reference_rgb, candidate, mask_tolerance), cleanup_passes)

            candidate_y, candidate_cb, candidate_cr = _rgb_to_ycbcr(candidate)
            reference_y, reference_cb, reference_cr = _rgb_to_ycbcr(reference_rgb)
            color_strength, tone_strength = float(reference_color_strength), float(reference_tone_strength)
            y = candidate_y * (1.0 - tone_strength) + reference_y * tone_strength
            head = _head_region(mask)
            head_tone_strength = max(tone_strength, 0.82)
            y[head] = candidate_y[head] * (1.0 - head_tone_strength) + reference_y[head] * head_tone_strength
            detail = _reference_detail(reference_y)
            detail_gain = np.full(mask.shape, 0.30, dtype=np.float32)
            detail_gain[head] = 1.20
            y[mask] = np.clip(y[mask] + detail[mask] * detail_gain[mask], 0.0, 1.0)
            cb = candidate_cb * (1.0 - color_strength) + reference_cb * color_strength
            cr = candidate_cr * (1.0 - color_strength) + reference_cr * color_strength
            restored = (_ycbcr_to_rgb(y, cb, cr) * 255.0).round().astype(np.uint8)
            restored = _boost_saturation(restored, saturation_gain, mask)
            tone_steps = int(np.clip(round(np.sqrt(max(32, int(foreground_colors)))), 10, 18))
            body_mask = mask & ~head
            restored = _snap_luminance(restored, body_mask, tone_steps)
            restored = _snap_luminance(restored, head, min(18, tone_steps + 3))

            head_pixels = restored[head]
            body_pixels = restored[body_mask]
            head_color_budget = min(48, max(16, int(foreground_colors) // 4))
            body_color_budget = max(16, int(foreground_colors) - head_color_budget)
            if len(body_pixels):
                body_palette = _palette_from_pixels(body_pixels, body_color_budget)
                restored[body_mask] = _map_to_palette(body_pixels, body_palette)
            if len(head_pixels):
                head_palette = _palette_from_pixels(head_pixels, head_color_budget)
                restored[head] = _map_to_palette(head_pixels, head_palette)

            final = candidate.copy()
            final[mask] = restored[mask]
            eroded = mask.copy()
            for _ in range(int(outline_width)):
                eroded = _erode(eroded)
            boundary = mask & ~eroded
            final = _intrinsic_color_outline(final, boundary, outline_strength)

            green = final.copy()
            green[~mask] = np.asarray([0, 255, 0], dtype=np.uint8)
            finals.append(_to_tensor(final))
            green_checks.append(_to_tensor(green))
            masks.append(torch.from_numpy(mask.astype(np.float32)))
        return torch.stack(finals), torch.stack(green_checks), torch.stack(masks)


NODE_CLASS_MAPPINGS = {"DNFPixelPerfectFinalize": DNFPixelPerfectFinalize}
NODE_DISPLAY_NAME_MAPPINGS = {"DNFPixelPerfectFinalize": "DNF 完美像素精修（原色/色阶/连续轮廓）"}
