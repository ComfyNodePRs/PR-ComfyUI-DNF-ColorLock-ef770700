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
    rows, columns = np.nonzero(mask)
    result = np.zeros_like(mask, dtype=bool)
    if not len(rows):
        return result
    top, bottom = int(rows.min()), int(rows.max())
    left, right = int(columns.min()), int(columns.max())
    head_bottom = min(mask.shape[0] - 1, top + max(8, int(round((bottom - top + 1) * 0.30))))
    center_x = 0.5 * (left + right)
    half_width = max(5, int(round((right - left + 1) * 0.24)))
    head_left = max(0, int(round(center_x)) - half_width)
    head_right = min(mask.shape[1] - 1, int(round(center_x)) + half_width)
    result[top : head_bottom + 1, head_left : head_right + 1] = mask[top : head_bottom + 1, head_left : head_right + 1]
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


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    if not len(values):
        return 0.0
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    target = float(np.clip(quantile, 0.0, 1.0)) * float(cumulative[-1])
    return float(sorted_values[min(int(np.searchsorted(cumulative, target)), len(sorted_values) - 1)])


def _cluster_chroma(cb: np.ndarray, cr: np.ndarray, weights: np.ndarray, clusters: int) -> tuple[np.ndarray, np.ndarray]:
    """Cluster intrinsic colors while deliberately ignoring luminance."""
    features = np.stack([cb, cr], axis=1).astype(np.float32)
    count = min(max(1, int(clusters)), len(features))
    center = np.average(features, axis=0, weights=weights)
    centers = [center]
    nearest = np.sum((features - center[None, :]) ** 2, axis=1)
    for _ in range(1, count):
        score = nearest * np.sqrt(np.maximum(weights, 1e-4))
        centers.append(features[int(np.argmax(score))])
        distance = np.sum((features - centers[-1][None, :]) ** 2, axis=1)
        nearest = np.minimum(nearest, distance)
    centers_array = np.asarray(centers, dtype=np.float32)
    labels = np.zeros(len(features), dtype=np.int32)
    for iteration in range(12):
        distance = np.sum((features[:, None, :] - centers_array[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(distance, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels) and iteration > 0:
            break
        labels = new_labels
        for index in range(count):
            selected = labels == index
            if np.any(selected):
                centers_array[index] = np.average(features[selected], axis=0, weights=weights[selected])
    return labels, centers_array


def _majority_clean_labels(labels: np.ndarray, mask: np.ndarray, protected: np.ndarray, passes: int) -> np.ndarray:
    result = labels.copy()
    height, width = mask.shape
    for _ in range(max(0, int(passes))):
        updated = result.copy()
        for y, x in zip(*np.nonzero(mask & ~protected)):
            y0, y1 = max(0, y - 1), min(height, y + 2)
            x0, x1 = max(0, x - 1), min(width, x + 2)
            nearby_mask = mask[y0:y1, x0:x1]
            nearby = result[y0:y1, x0:x1][nearby_mask]
            if not len(nearby):
                continue
            values, counts = np.unique(nearby, return_counts=True)
            winner = int(values[int(np.argmax(counts))])
            same = int(np.count_nonzero(nearby == result[y, x]))
            if same <= 2 and int(counts.max()) >= 4:
                updated[y, x] = winner
        result = updated
    return result


def _majority_clean_tones(tones: np.ndarray, families: np.ndarray, mask: np.ndarray,
                          protected: np.ndarray, passes: int) -> np.ndarray:
    result = tones.copy()
    height, width = mask.shape
    for _ in range(max(0, int(passes))):
        updated = result.copy()
        for y, x in zip(*np.nonzero(mask & ~protected)):
            y0, y1 = max(0, y - 1), min(height, y + 2)
            x0, x1 = max(0, x - 1), min(width, x + 2)
            same_family = mask[y0:y1, x0:x1] & (families[y0:y1, x0:x1] == families[y, x])
            nearby = result[y0:y1, x0:x1][same_family]
            if len(nearby) < 3:
                continue
            values, counts = np.unique(nearby, return_counts=True)
            winner = int(values[int(np.argmax(counts))])
            same = int(np.count_nonzero(nearby == result[y, x]))
            if same <= 1 and int(counts.max()) >= 3:
                updated[y, x] = winner
        result = updated
    return result

def _three_tone_color_blocks(array: np.ndarray, mask: np.ndarray, head: np.ndarray,
                             cleanliness: float, color_cap: int,
                             shadow_depth: float) -> tuple[np.ndarray, np.ndarray]:
    """Reduce each chroma family to exactly shadow, midtone and highlight colors."""
    if not np.any(mask):
        return array.copy(), array.copy()
    clean = float(np.clip(cleanliness, 0.0, 1.0))
    y, cb, cr = _rgb_to_ycbcr(array)
    flat_mask = mask.reshape(-1)
    flat_head = head.reshape(-1)[flat_mask]
    values_y = y.reshape(-1)[flat_mask]
    values_cb = cb.reshape(-1)[flat_mask]
    values_cr = cr.reshape(-1)[flat_mask]
    sample_weights = np.where(flat_head, 3.0, 1.0).astype(np.float32)

    # One cleanliness slider controls palette breadth, chroma convergence and isolated noise.
    requested_families = int(round(5.0 + (1.0 - clean) * 19.0))
    family_cap = max(2, int(color_cap) // 3)
    family_count = min(requested_families, family_cap, len(values_y))
    compact_labels, centers = _cluster_chroma(values_cb, values_cr, sample_weights, family_count)
    label_map = np.full(mask.shape, -1, dtype=np.int32)
    label_map.reshape(-1)[flat_mask] = compact_labels
    label_map = _majority_clean_labels(label_map, mask, head, 1 + int(round(clean * 2.0)))
    compact_labels = label_map.reshape(-1)[flat_mask]

    compact_tones = np.zeros(len(values_y), dtype=np.int32)
    palette_y = np.zeros((family_count, 3), dtype=np.float32)
    palette_cb = np.zeros((family_count, 3), dtype=np.float32)
    palette_cr = np.zeros((family_count, 3), dtype=np.float32)
    chroma_pull = 0.68 + 0.30 * clean
    depth = float(np.clip(shadow_depth, 0.0, 1.0))

    for family in range(family_count):
        selected = compact_labels == family
        if not np.any(selected):
            continue
        family_y = values_y[selected]
        family_weights = sample_weights[selected]
        low = _weighted_quantile(family_y, family_weights, 0.18)
        mid = _weighted_quantile(family_y, family_weights, 0.52)
        high = _weighted_quantile(family_y, family_weights, 0.84)
        span = max(0.12, high - low)
        mid = float(np.clip(mid, low + 0.32 * span, high - 0.32 * span))
        low = float(np.clip(min(low, mid - (0.075 + 0.055 * depth)), 0.035, 0.90))
        high = float(np.clip(max(high, mid + 0.085), 0.10, 0.985))
        tone_values = np.asarray([low, mid, high], dtype=np.float32)
        thresholds = np.asarray([(low + mid) * 0.5, (mid + high) * 0.5], dtype=np.float32)
        tones = np.digitize(family_y, thresholds).astype(np.int32)
        compact_tones[selected] = tones

        center_cb, center_cr = centers[family]
        family_indices = np.flatnonzero(selected)
        palette_y[family] = tone_values
        for tone in range(3):
            tone_selected = tones == tone
            if np.any(tone_selected):
                tone_cb = float(np.average(values_cb[family_indices[tone_selected]], weights=family_weights[tone_selected]))
                tone_cr = float(np.average(values_cr[family_indices[tone_selected]], weights=family_weights[tone_selected]))
            else:
                tone_cb, tone_cr = float(center_cb), float(center_cr)
            palette_cb[family, tone] = tone_cb * (1.0 - chroma_pull) + float(center_cb) * chroma_pull
            palette_cr[family, tone] = tone_cr * (1.0 - chroma_pull) + float(center_cr) * chroma_pull

    tone_map = np.full(mask.shape, -1, dtype=np.int32)
    tone_map.reshape(-1)[flat_mask] = compact_tones
    tone_map = _majority_clean_tones(
        tone_map, label_map, mask, head,
        1 + int(clean >= 0.78) + int(clean >= 0.92),
    )
    compact_tones = tone_map.reshape(-1)[flat_mask]
    output_y = palette_y[compact_labels, compact_tones]
    output_cb = palette_cb[compact_labels, compact_tones]
    output_cr = palette_cr[compact_labels, compact_tones]
    shadow_y = palette_y[compact_labels, 0]
    shadow_cb = palette_cb[compact_labels, 0]
    shadow_cr = palette_cr[compact_labels, 0]

    rgb_pixels = _ycbcr_to_rgb(output_y, output_cb, output_cr)
    shadow_pixels = _ycbcr_to_rgb(shadow_y, shadow_cb, shadow_cr)
    result = array.copy()
    result.reshape(-1, 3)[flat_mask] = np.clip(rgb_pixels * 255.0, 0, 255).round().astype(np.uint8)
    darkest = array.copy()
    darkest.reshape(-1, 3)[flat_mask] = np.clip(shadow_pixels * 255.0, 0, 255).round().astype(np.uint8)
    return result, darkest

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


def _resize_structure_intensity(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    gray = np.asarray(Image.fromarray(array, mode="RGB").convert("L"), dtype=np.float32) / 255.0
    target_width, target_height = size
    source_height, source_width = gray.shape
    if source_width % target_width == 0 and source_height % target_height == 0:
        block_x = source_width // target_width
        block_y = source_height // target_height
        return gray.reshape(target_height, block_y, target_width, block_x).max(axis=(1, 3))
    image = Image.fromarray(np.clip(gray * 255.0, 0, 255).round().astype(np.uint8), mode="L")
    return np.asarray(image.resize(size, Image.Resampling.BOX), dtype=np.float32) / 255.0


def _edge_strength(array: np.ndarray) -> np.ndarray:
    image = Image.fromarray(np.clip(array * 255.0, 0, 255).round().astype(np.uint8), mode="L")
    smooth = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=0.60)), dtype=np.float32) / 255.0
    padded = np.pad(smooth, 1, mode="edge")
    horizontal = np.abs(padded[1:-1, 2:] - padded[1:-1, :-2]) * 0.5
    vertical = np.abs(padded[2:, 1:-1] - padded[:-2, 1:-1]) * 0.5
    diagonal_a = np.abs(padded[2:, 2:] - padded[:-2, :-2]) * 0.3536
    diagonal_b = np.abs(padded[2:, :-2] - padded[:-2, 2:]) * 0.3536
    return np.maximum.reduce([horizontal, vertical, diagonal_a, diagonal_b])


def _internal_structure_lines(structure: np.ndarray | None, reference: np.ndarray,
                              mask: np.ndarray, head: np.ndarray,
                              strength: float) -> np.ndarray:
    result = np.zeros_like(mask, dtype=bool)
    amount = float(np.clip(strength, 0.0, 1.0))
    if structure is None or amount <= 0.0 or not np.any(mask):
        return result
    height, width = mask.shape
    intensity = _resize_structure_intensity(structure, (width, height))
    candidate = (intensity >= 0.18) & _erode(mask)
    if not np.any(candidate):
        return result
    reference_y, _, _ = _rgb_to_ycbcr(reference)
    score = _edge_strength(reference_y)
    values = score[candidate]
    threshold = float(np.percentile(values, 76.0 - 42.0 * amount))
    threshold = max(0.025, threshold)
    result = candidate & (score >= threshold)
    if np.any(head):
        head_values = score[candidate & head]
        if len(head_values):
            head_threshold = max(0.018, float(np.percentile(head_values, 32.0)))
            result |= candidate & head & (score >= head_threshold)
    result &= _neighbor_count(candidate) >= 1
    return result

class DNFPixelPerfectFinalize:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pixel_image": ("IMAGE",), "reference": ("IMAGE",),
            "mask_tolerance": ("FLOAT", {"default": 0.065, "min": 0.01, "max": 0.30, "step": 0.005}),
            "reference_color_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "reference_tone_strength": ("FLOAT", {"default": 0.48, "min": 0.0, "max": 1.0, "step": 0.01}),
            "saturation_gain": ("FLOAT", {"default": 1.24, "min": 0.5, "max": 2.0, "step": 0.01}),
            "foreground_colors": ("INT", {"default": 36, "min": 18, "max": 256, "step": 3}),
            "color_block_cleanliness": ("FLOAT", {"default": 0.78, "min": 0.0, "max": 1.0, "step": 0.01}),
            "internal_line_strength": ("FLOAT", {"default": 0.72, "min": 0.0, "max": 1.0, "step": 0.01}),
            "cleanup_passes": ("INT", {"default": 1, "min": 0, "max": 3, "step": 1}),
            "outline_width": ("INT", {"default": 1, "min": 1, "max": 2, "step": 1}),
            "outline_strength": ("FLOAT", {"default": 0.64, "min": 0.0, "max": 1.0, "step": 0.01}),
        }, "optional": {
            "structure_map": ("IMAGE",),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("final_original_background", "green_edge_check", "subject_mask")
    FUNCTION = "finalize"
    CATEGORY = "DNF/Pixel Perfect"

    def finalize(self, pixel_image, reference, mask_tolerance, reference_color_strength,
                 reference_tone_strength, saturation_gain, foreground_colors,
                 color_block_cleanliness=0.78, internal_line_strength=0.72,
                 cleanup_passes=1, outline_width=1, outline_strength=0.64,
                 structure_map=None):
        finals, green_checks, masks = [], [], []
        reference_count = int(reference.shape[0])
        structure_count = int(structure_map.shape[0]) if structure_map is not None else 0
        for index, pixel_frame in enumerate(pixel_image):
            candidate = _to_rgb_u8(pixel_frame)
            height, width, _ = candidate.shape
            reference_rgb = _resize_rgb(_to_rgb_u8(reference[min(index, reference_count - 1)]), (width, height))
            structure_rgb = _to_rgb_u8(structure_map[min(index, structure_count - 1)]) if structure_count else None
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
            restored, darkest = _three_tone_color_blocks(
                restored, mask, head, color_block_cleanliness,
                foreground_colors, outline_strength,
            )

            final = candidate.copy()
            final[mask] = restored[mask]
            eroded = mask.copy()
            for _ in range(int(outline_width)):
                eroded = _erode(eroded)
            boundary = mask & ~eroded
            if float(outline_strength) > 0.0:
                final[boundary] = darkest[boundary]
            internal_lines = _internal_structure_lines(
                structure_rgb, reference_rgb, mask, head, internal_line_strength,
            )
            final[internal_lines] = darkest[internal_lines]

            green = final.copy()
            green[~mask] = np.asarray([0, 255, 0], dtype=np.uint8)
            finals.append(_to_tensor(final))
            green_checks.append(_to_tensor(green))
            masks.append(torch.from_numpy(mask.astype(np.float32)))
        return torch.stack(finals), torch.stack(green_checks), torch.stack(masks)


NODE_CLASS_MAPPINGS = {"DNFPixelPerfectFinalize": DNFPixelPerfectFinalize}
NODE_DISPLAY_NAME_MAPPINGS = {"DNFPixelPerfectFinalize": "DNF 像素艺术重构（三色阶/结构线/净色块）"}
