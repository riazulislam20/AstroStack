"""Scientific image processing for AstroStack."""
from dataclasses import dataclass
from pathlib import Path
import math
import shutil
import tempfile
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from scipy.ndimage import laplace, maximum_filter, gaussian_filter, median_filter, uniform_filter
from scipy.fft import fft2, ifft2, next_fast_len

FIT_EXTENSIONS = {".fit", ".fits", ".fts"}
JPEG_EXTENSIONS = {".jpg", ".jpeg"}
IMAGE_EXTENSIONS = {".tif", ".tiff", ".png"}


@dataclass
class Frame:
    path: str
    kind: str = "Light"
    enabled: bool = True
    data: np.ndarray | None = None
    header: object = None
    shape: tuple | None = None
    preview: np.ndarray | None = None
    correction_count: int = 0

    def load(self):
        if self.data is None:
            suffix = Path(self.path).suffix.lower()
            if suffix in JPEG_EXTENSIONS | IMAGE_EXTENSIONS:
                try:
                    from PIL import Image, ImageOps
                    with Image.open(self.path) as image:
                        image = ImageOps.exif_transpose(image)
                        if suffix in JPEG_EXTENSIONS: image = image.convert("RGB")
                        pixels = np.asarray(image)
                        if pixels.ndim == 3 and pixels.shape[-1] > 3: pixels = pixels[..., :3]
                        self.data = pixels.copy() if np.issubdtype(pixels.dtype,np.integer) else pixels.astype(np.float32)
                    self.header = {"FORMAT": suffix[1:].upper()}
                except Exception as exc:
                    raise ValueError(f"Could not decode image: {exc}") from exc
            elif suffix in RAW_EXTENSIONS:
                try:
                    import rawpy
                    with rawpy.imread(self.path) as raw:
                        rgb = raw.postprocess(output_color=rawpy.ColorSpace.sRGB, gamma=(1, 1),
                                              no_auto_bright=True, use_camera_wb=False,
                                              use_auto_wb=False, output_bps=16)
                        self.data = np.asarray(rgb, dtype=np.uint16).copy()
                        meta = raw.metadata
                        self.header = {"EXPTIME": float(meta.shutter) if meta.shutter else 0,
                                       "ISO": meta.iso_speed, "CAMERA": meta.make_model,
                                       "RAWFORMAT": suffix[1:].upper()}
                except ImportError as exc:
                    raise RuntimeError("Camera RAW support needs rawpy (included in the AstroStack build)") from exc
            else:
                with fits.open(self.path, memmap=False) as hdus:
                    hdu = next((h for h in hdus if h.data is not None and h.data.ndim in (2, 3)), None)
                    if hdu is None:
                        raise ValueError("No 2D image plane found")
                    self.data = np.asarray(hdu.data).copy()
                    self.header = hdu.header.copy()
        if self.data is not None:
            self.shape = self.data.shape
        return self.data


def display_plane(data):
    a = np.asarray(data)
    if a.ndim == 3:
        # FITS color cubes commonly use (channels, y, x).
        if a.shape[0] in (3, 4):
            a = np.moveaxis(a[:3], 0, -1)
        elif a.shape[-1] in (3, 4):
            a = a[..., :3]
        else:
            a = a[0]
    return a


def load_composite_image(path):
    """Read a linear image layer without dropping TIFF alpha or float precision."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in FIT_EXTENSIONS:
        with fits.open(p, memmap=False) as hdus:
            hdu = next((h for h in hdus if h.data is not None and h.data.ndim in (2, 3)), None)
            if hdu is None:
                raise ValueError(f"No image plane was found in {p.name}")
            image = np.asarray(hdu.data).copy()
            header = hdu.header.copy()
    elif suffix in (".tif", ".tiff"):
        import tifffile
        image = np.asarray(tifffile.imread(p)).copy()
        header = {"FORMAT": "TIFF"}
    else:
        from PIL import Image, ImageOps
        with Image.open(p) as opened:
            opened = ImageOps.exif_transpose(opened)
            image = np.asarray(opened).copy()
        header = {"FORMAT": suffix[1:].upper()}
    if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
        image = np.moveaxis(image, 0, -1)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[-1] not in (3, 4)):
        raise ValueError(f"Unsupported layer layout in {p.name}: {image.shape}")
    if np.issubdtype(image.dtype, np.integer):
        image = image.astype(np.float32) / float(np.iinfo(image.dtype).max)
    else:
        image = image.astype(np.float32, copy=False)
    if not np.isfinite(image).any():
        raise ValueError(f"{p.name} contains no finite pixels")
    return image, header


def combine_star_layers(background, star_layer):
    """Alpha-composite a transparent star layer over an externally edited background."""
    base = np.asarray(background, dtype=np.float32)
    layer = np.asarray(star_layer, dtype=np.float32)
    if layer.ndim != 3 or layer.shape[-1] != 4:
        raise ValueError("The rectified star image must be an RGBA TIFF with its transparency mask")
    if base.shape[:2] != layer.shape[:2]:
        raise ValueError(f"Layer dimensions do not match: background {base.shape[:2]}, stars {layer.shape[:2]}")
    if base.ndim == 2:
        base = np.repeat(base[..., None], 3, axis=-1)
    if base.ndim != 3 or base.shape[-1] not in (3, 4):
        raise ValueError("The edited starless image must be grayscale or RGB")
    if base.shape[-1] == 4:
        base = base[..., :3]
    alpha = np.clip(layer[..., 3:4], 0.0, 1.0)
    stars = layer[..., :3]
    valid = np.isfinite(base).all(axis=-1, keepdims=True) & np.isfinite(stars).all(axis=-1, keepdims=True)
    result = base * (1.0 - alpha) + stars * alpha
    return np.where(valid, result, 0).astype(np.float32)


def stretch(data, auto=True, color_enhance=False, strength=10):
    a = np.asarray(display_plane(data), dtype=np.float32)
    good = a[np.isfinite(a)]
    if not good.size:
        return np.zeros((*a.shape[:2], 3) if a.ndim == 3 else a.shape, np.uint8)
    lo, hi = np.percentile(good, [0.1, 99.95])
    # If the background occupies almost every pixel, percentile clipping can
    # collapse the range and hide sparse stars. Fall back to the finite max.
    if hi <= lo:
        hi = float(np.max(good))
    if hi <= lo:
        hi = lo + 1
    x = np.clip((a - lo) / (hi - lo), 0, 1)
    if auto:
        strength = max(0.1, float(strength))
        x = np.arcsinh(x * strength) / np.arcsinh(strength)
    if color_enhance and x.ndim == 3 and x.shape[-1] >= 3:
        lum = np.mean(x[..., :3], axis=-1, keepdims=True)
        x = np.concatenate((np.clip(lum + (x[..., :3] - lum) * 1.35, 0, 1), x[..., 3:]), axis=-1) if x.shape[-1] > 3 else np.clip(lum + (x - lum) * 1.35, 0, 1)
    return np.uint8(np.clip(x * 255, 0, 255))


def render_stacked(data, auto_stretch=True, color_enhance=False, dark_background=False, denoise=False, options=None, output_bits=8):
    """Create a non-destructive display/rendered copy of a linear integration."""
    opts = options or {}
    a = np.asarray(display_plane(data), dtype=np.float32).copy()
    if a.ndim == 3 and a.shape[-1] > 3: a = a[..., :3]
    valid = np.isfinite(a)
    vals = a[valid]
    if not vals.size:
        return stretch(a, auto_stretch, color_enhance, opts.get("stretch_strength", 10))
    if opts.get("remove_gradient", False):
        if a.ndim == 2:
            work = np.where(valid, a, float(np.nanmedian(a)))
            bg = gaussian_filter(work, sigma=max(12, min(a.shape) / 12), mode="reflect")
            a = a - (bg - np.median(bg))
        else:
            sigma = max(12, min(a.shape[:2]) / 12)
            for c in range(a.shape[-1]):
                plane = a[..., c]; finite = np.isfinite(plane)
                work = np.where(finite, plane, float(np.nanmedian(plane)))
                bg = gaussian_filter(work, sigma=sigma, mode="reflect")
                a[..., c] = plane - (bg - np.median(bg))
    if opts.get("neutralize", False) and a.ndim == 3 and a.shape[-1] >= 3:
        lum = np.mean(a[..., :3], axis=-1)
        sky = np.isfinite(lum) & (lum <= np.nanpercentile(lum, 40))
        medians = np.array([np.nanmedian(a[..., c][sky]) for c in range(3)])
        target = float(np.median(medians))
        for c in range(3): a[..., c] += target - medians[c]
    if a.ndim == 3 and a.shape[-1] >= 3:
        for c, key in enumerate(("red", "green", "blue")):
            a[..., c] *= float(opts.get(key, 1.0))
    if dark_background:
        black = float(np.nanpercentile(a, float(opts.get("black_point", 1.0))))
        a = np.where(valid, np.maximum(a - black, 0), np.nan)
    a *= 2 ** float(opts.get("exposure", 0.0))
    med = np.nanmedian(a)
    a = (a - med) * float(opts.get("contrast", 1.0)) + med
    if denoise:
        try:
            from skimage.restoration import denoise_wavelet
            low, high = np.nanpercentile(a, [0.5, 99.8])
            scale = max(float(high - low), 1e-12)
            normalized = np.clip((np.nan_to_num(a, nan=low) - low) / scale, 0, 1)
            sky_strength = float(opts.get("sky_denoise", opts.get("denoise_strength", 0.35)))
            object_strength = float(opts.get("object_denoise", 0.25))
            channel_axis = -1 if normalized.ndim == 3 else None
            if normalized.ndim == 3 and normalized.shape[0] in (3, 4) and normalized.shape[-1] not in (3, 4):
                normalized = np.moveaxis(normalized, 0, -1); channel_axis = -1
            sky = normalized.copy()
            if sky_strength > 0:
                sky = denoise_wavelet(normalized, channel_axis=channel_axis, method="BayesShrink", mode="soft", rescale_sigma=True, sigma=0.18*sky_strength)
            if object_strength > 0:
                objects = denoise_wavelet(normalized, channel_axis=channel_axis, method="BayesShrink", mode="soft", rescale_sigma=True, sigma=0.14*object_strength)
                lum = np.mean(normalized[..., :3], axis=-1) if normalized.ndim == 3 else normalized
                local = gaussian_filter(lum, sigma=8)
                signal = np.maximum(lum-local, 0)
                noise = max(float(np.median(np.abs(lum-local-np.median(lum-local)))*1.4826), 1e-5)
                mask = np.clip((signal-noise)/(5*noise), 0, 1)
                if normalized.ndim == 3: mask = mask[..., None]
                sky = sky*(1-mask)+objects*mask
            normalized = sky
            if normalized.ndim == 3 and a.ndim == 3 and a.shape[0] in (3,4) and a.shape[-1] not in (3,4):
                normalized = np.moveaxis(normalized, -1, 0)
            a = normalized.astype(np.float32) * scale + low
            a[~valid] = np.nan
        except (ImportError, ValueError, FloatingPointError):
            pass
    if opts.get("sharpen", False):
        amount = float(opts.get("sharpen_amount", 0.5))
        if a.ndim == 2:
            a = a + amount * (a - gaussian_filter(np.nan_to_num(a, nan=float(np.nanmedian(a))), 1.1))
        else:
            for c in range(a.shape[-1]):
                plane = a[..., c]; smooth = gaussian_filter(np.nan_to_num(plane, nan=float(np.nanmedian(plane))), 1.1)
                a[..., c] = plane + amount * (plane - smooth)
    image = stretch(a, auto=auto_stretch, color_enhance=False, strength=opts.get("stretch_strength", 10))
    x = image.astype(np.float32) / 255
    gamma = max(0.1, float(opts.get("gamma", 1.0)))
    if gamma != 1.0: x = np.power(np.clip(x, 0, 1), 1/gamma)
    if x.ndim == 3 and x.shape[-1] >= 3:
        lum = np.mean(x[..., :3], axis=-1, keepdims=True)
        saturation = float(opts.get("saturation", 1.0)) * (1.2 if color_enhance else 1.0)
        x[..., :3] = np.clip(lum + (x[..., :3] - lum) * saturation, 0, 1)
        vibrance = float(opts.get("vibrance", 0.0))
        x[..., :3] = np.clip(lum + (x[..., :3] - lum) * (1 + vibrance * (1 - np.max(x[..., :3], axis=-1, keepdims=True))), 0, 1)
        try:
            from skimage.color import rgb2hsv, hsv2rgb
            hsv = rgb2hsv(x[..., :3])
            hues = (0.0, 1/3, 2/3)
            for key, hue in zip(("red_saturation", "green_saturation", "blue_saturation"), hues):
                distance = np.minimum(np.abs(hsv[..., 0]-hue), 1-np.abs(hsv[..., 0]-hue))
                mask = np.exp(-0.5*(distance/0.09)**2)
                hsv[..., 1] *= 1 + (float(opts.get(key, 1.0))-1)*mask
            x[..., :3] = np.clip(hsv2rgb(hsv), 0, 1)
        except ImportError:
            pass
        chroma_strength = float(np.clip(opts.get("color_denoise", 0.65), 0.0, 1.0))
        if chroma_strength > 0.001:
            x = reduce_color_noise(x, chroma_strength)
    object_strength = float(np.clip(opts.get("object_enhance", 0.0), 0.0, 1.0))
    if object_strength > 0.001:
        x = adaptive_object_enhance(x, object_strength, opts.get("object_regions", ()))
    if output_bits == 16:
        return np.uint16(np.clip(x * 65535, 0, 65535))
    return np.uint8(np.clip(x * 255, 0, 255))


def reduce_color_noise(image, strength):
    """Smooth isolated chroma speckle while preserving luminance and edges."""
    h, w = image.shape[:2]
    strength = float(np.clip(strength, 0.0, 1.0))
    tile_rows = max(48, min(256, int(1_000_000 / max(w, 1))))
    for top in range(0, h, tile_rows):
        bottom = min(h, top + tile_rows)
        source_top = max(0, top - 1)
        source_bottom = min(h, bottom + 1)
        tile = image[source_top:source_bottom, :, :3]
        lum = (tile[..., 0] * 0.2126 + tile[..., 1] * 0.7152 + tile[..., 2] * 0.0722).astype(np.float32, copy=False)
        red_chroma = tile[..., 0] - lum
        blue_chroma = tile[..., 2] - lum
        local_lum = median_filter(lum, size=3, mode="reflect")
        luma_residual = lum - local_lum
        sample = luma_residual[::max(1, luma_residual.shape[0] // 128), ::max(1, luma_residual.shape[1] // 128)]
        center = float(np.median(sample))
        noise = max(float(np.median(np.abs(sample - center)) * 1.4826), 1.0 / 255.0)
        edge_protection = np.clip((np.abs(luma_residual) - 1.5 * noise) / (4.0 * noise), 0.0, 1.0)
        blend = strength * (1.0 - edge_protection)
        red_smooth = median_filter(red_chroma, size=3, mode="reflect")
        blue_smooth = median_filter(blue_chroma, size=3, mode="reflect")
        local_top = top - source_top
        local_bottom = local_top + (bottom - top)
        ys = slice(local_top, local_bottom)
        region = image[top:bottom, :, :3]
        y = lum[ys]
        red = red_chroma[ys] + blend[ys] * (red_smooth[ys] - red_chroma[ys])
        blue = blue_chroma[ys] + blend[ys] * (blue_smooth[ys] - blue_chroma[ys])
        region[..., 0] = y + red
        region[..., 2] = y + blue
        region[..., 1] = (y - 0.2126 * region[..., 0] - 0.0722 * region[..., 2]) / 0.7152
    np.clip(image, 0.0, 1.0, out=image)
    return image


def adaptive_object_enhance(image, strength, object_regions=()):
    """Enhance diffuse signal and its color while suppressing point-star changes.

    This is a local, signal-aware image-processing method rather than a trained
    neural network. Row tiles keep the temporary working set bounded on large
    camera images.
    """
    h, w = image.shape[:2]
    if h < 8 or w < 8:
        return image
    strength = float(np.clip(strength, 0.0, 1.0))
    scale = min(h, w) / 900.0
    fine_sigma = max(0.7, min(3.0, 1.0 * scale))
    object_sigma = max(1.1, min(8.0, 2.5 * scale))
    medium_sigma = max(object_sigma * 2.5, min(20.0, 7.0 * scale))
    background_sigma = max(medium_sigma * 2.5, min(48.0, 18.0 * scale))
    halo = int(np.ceil(background_sigma * 4.0))
    tile_rows = max(96, min(384, int(1_000_000 / max(w, 1))))

    for top in range(0, h, tile_rows):
        bottom = min(h, top + tile_rows)
        source_top = max(0, top - halo)
        source_bottom = min(h, bottom + halo)
        tile = image[source_top:source_bottom]
        if tile.ndim == 3 and tile.shape[-1] >= 3:
            lum = (tile[..., 0] * 0.2126 + tile[..., 1] * 0.7152 + tile[..., 2] * 0.0722).astype(np.float32, copy=False)
        else:
            lum = tile.astype(np.float32, copy=False)

        fine = gaussian_filter(lum, fine_sigma, mode="reflect")
        smooth = gaussian_filter(lum, object_sigma, mode="reflect")
        medium = gaussian_filter(lum, medium_sigma, mode="reflect")
        background = gaussian_filter(lum, background_sigma, mode="reflect")
        residual = lum - fine
        sample = residual[::max(1, residual.shape[0] // 128), ::max(1, residual.shape[1] // 128)]
        center = float(np.median(sample))
        noise = max(float(np.median(np.abs(sample - center)) * 1.4826), 1.0 / 255.0)

        object_signal = smooth - background
        mask = np.clip((object_signal - 1.6 * noise) / (7.0 * noise), 0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)
        star_peaks = np.clip((residual - 3.0 * noise) / (7.0 * noise), 0.0, 1.0)
        mask *= 1.0 - star_peaks

        # Plate-solved galaxy/nebula labels guide the mask. Catalogued stars stay
        # excluded here; the signal mask still handles unlabelled diffuse detail.
        catalog_mask = np.zeros(mask.shape, dtype=np.float32)
        diffuse_regions = []
        point_types = {"hd", "hip", "tyc", "gaia", "gsc", "ucac", "sao", "ppm", "bd", "gj", "hr", "2mass"}
        for obj in object_regions:
            try:
                kind = str(obj.get("type", "")).lower()
                name = str(obj.get("name", "")).lower()
                if kind in point_types or name.startswith(("hd ", "hip ", "tyc ", "gaia ", "2mass ", "sao ")):
                    continue
                cx = float(obj["x"]) * max(w - 1, 1)
                cy = float(obj["y"]) * max(h - 1, 1)
                radius = max(10.0, min(h, w) * 0.028)
                if cy < source_top - radius * 3 or cy >= source_bottom + radius * 3:
                    continue
                diffuse_regions.append((cx, cy, radius))
            except (TypeError, ValueError, KeyError):
                continue
        if diffuse_regions:
            gy = np.arange(source_top, source_bottom, dtype=np.float32)[:, None]
            gx = np.arange(w, dtype=np.float32)[None, :]
            for cx, cy, radius in diffuse_regions:
                x0, x1 = max(0, int(cx - radius * 3)), min(w, int(cx + radius * 3 + 1))
                y0, y1 = max(source_top, int(cy - radius * 3)), min(source_bottom, int(cy + radius * 3 + 1))
                yy, xx = gy[y0-source_top:y1-source_top], gx[:, x0:x1]
                guided = np.exp(-((xx-cx)**2 + (yy-cy)**2) / (2.0 * radius * radius)).astype(np.float32)
                target = catalog_mask[y0-source_top:y1-source_top, x0:x1]
                np.maximum(target, guided * 0.72, out=target)
            mask = np.maximum(mask, catalog_mask)

        local_structure = smooth - medium
        fine_structure = lum - fine
        structure = np.clip(local_structure * 0.65 + fine_structure * 0.2,
                            -4.0 * noise, 5.0 * noise)
        local_top = top - source_top
        local_bottom = local_top + (bottom - top)
        ys = slice(local_top, local_bottom)
        region_mask = mask[ys]
        region_structure = structure[ys]
        if image.ndim == 3 and image.shape[-1] >= 3:
            region = image[top:bottom, :, :3]
            region_lum = (region[..., 0] * 0.2126 + region[..., 1] * 0.7152 + region[..., 2] * 0.0722)
            region_mask_3d = region_mask[..., None]
            chroma = region - region_lum[..., None]
            region += strength * (region_mask_3d * region_structure[..., None] * 0.32
                                  + region_mask_3d * chroma * 0.48)
        else:
            image[top:bottom] += strength * region_mask * region_structure * 0.32
    np.clip(image, 0.0, 1.0, out=image)
    return image


RAW_EXTENSIONS = {".3fr", ".ari", ".arw", ".bay", ".cap", ".cr2", ".cr3", ".crw", ".dcs", ".dcr", ".dng", ".drf", ".eip", ".erf", ".fff", ".gpr", ".iiq", ".k25", ".kdc", ".mdc", ".mef", ".mos", ".mrw", ".nef", ".nrw", ".obm", ".orf", ".pef", ".ptx", ".pxn", ".r3d", ".raf", ".raw", ".rwl", ".rw2", ".rwz", ".sr2", ".srf", ".srw", ".x3f"}


def _master(frames):
    arrays = [f.load() for f in frames if f.enabled]
    if not arrays:
        return None
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError("Calibration frames must have matching dimensions")
    return np.mean(np.stack(arrays), axis=0, dtype=np.float32)


def measure_subframe_quality(data):
    """Estimate star FWHM, eccentricity, and a relative weight for a light frame."""
    try:
        import sep
        plane=display_plane(data).astype(np.float32)
        if plane.ndim==3: plane=np.mean(plane[...,:3],axis=-1)
        plane=np.ascontiguousarray(plane)
        background=sep.Background(plane,bw=64,bh=64,fw=3,fh=3)
        residual=np.ascontiguousarray(plane-background.back(),dtype=np.float32)
        sources=sep.extract(residual,3.0,err=background.globalrms,minarea=5)
        if len(sources)==0:return {"fwhm":float("nan"),"eccentricity":float("nan"),"snr":0.0,"weight":1.0}
        a=np.asarray(sources["a"],dtype=float); b=np.asarray(sources["b"],dtype=float)
        major=np.maximum(a,b); minor=np.minimum(a,b)
        stars=(major>=0.5)&(major<=10)&(minor>=0.4)&(major/minor<2.5)&(sources["npix"]<1200)
        if np.count_nonzero(stars)<5: stars=(major>=0.5)&(major<=10)&(minor>=0.4)&(major/minor<3.0)
        if np.count_nonzero(stars)==0:return {"fwhm":float("nan"),"eccentricity":float("nan"),"snr":0.0,"weight":1.0}
        fwhm=float(np.median(2.35482*np.sqrt(a[stars]*b[stars])))
        eccentricity=float(np.median(1-minor[stars]/major[stars]))
        snr=float(np.median(np.maximum(sources["flux"][stars],0))/(max(float(background.globalrms),1e-6)*np.sqrt(max(float(np.median(sources["npix"][stars])),1))))
        weight=float(max(snr,0.1)/(max(fwhm,0.5)**2*(1+max(eccentricity,0))))
        return {"fwhm":fwhm,"eccentricity":eccentricity,"snr":snr,"weight":weight}
    except Exception:
        return {"fwhm":float("nan"),"eccentricity":float("nan"),"snr":0.0,"weight":1.0}


def _cosmetic_correct(data):
    """Replace isolated single-pixel outliers without smoothing stellar profiles."""
    source=np.asarray(data,dtype=np.float32)
    channel_first=source.ndim==3 and source.shape[0] in (3,4) and source.shape[-1] not in (3,4)
    shown=display_plane(source)
    gray=np.mean(shown[...,:3],axis=-1) if shown.ndim==3 else shown
    valid=np.isfinite(gray)
    safe=np.where(valid,gray,np.nanmedian(gray)).astype(np.float32)
    local=median_filter(safe,size=3,mode="mirror")
    residual=safe-local
    sample=residual[::max(1,residual.shape[0]//1000),::max(1,residual.shape[1]//1000)]
    center=float(np.median(sample)); noise=max(1.4826*float(np.median(np.abs(sample-center))),1e-6)
    dynamic=float(np.percentile(safe,99.9)-np.percentile(safe,50))
    threshold=max(10*noise,0.005*dynamic,1e-5)
    isolated=uniform_filter((np.abs(residual)>4*noise).astype(np.float32),size=3,mode="mirror")*9<=2.1
    outliers=valid & isolated & (np.abs(residual)>threshold)
    count=int(np.count_nonzero(outliers))
    if not count:return source.copy(),0
    if shown.ndim==2:
        result=np.where(outliers,local,shown).astype(np.float32)
    else:
        result=shown.copy()
        for channel in range(result.shape[-1]):
            plane=result[...,channel]
            med=median_filter(np.where(np.isfinite(plane),plane,np.nanmedian(plane)),size=3,mode="mirror")
            result[...,channel]=np.where(outliers,med,plane)
    if channel_first:result=np.moveaxis(result,-1,0)
    return result,count


def _calibrate(light, bias, dark, flat, master_bias=None, master_dark=None, master_flat=None, auto_correct=True):
    light.correction_count=0
    if Path(light.path).suffix.lower() in JPEG_EXTENSIONS:
        data=light.load().astype(np.float32,copy=True)
        if auto_correct and master_dark is None:
            data,light.correction_count=_cosmetic_correct(data)
        return data
    data = light.load().astype(np.float32, copy=True)
    b, d, f = master_bias, master_dark, master_flat
    if b is not None:
        if b.shape != data.shape:
            raise ValueError(f"Bias size differs from {Path(light.path).name}")
        data -= b
    if d is not None:
        if d.shape != data.shape:
            raise ValueError(f"Dark size differs from {Path(light.path).name}")
        # Scale dark by exposure when both FITS headers provide it.
        de = float(next((x.header.get("EXPTIME") for x in dark if x.enabled and x.header and x.header.get("EXPTIME")), 0) or 0)
        le = float((light.header or {}).get("EXPTIME", 0) or 0)
        data -= d * (le / de if de > 0 and le > 0 else 1.0)
    if f is not None:
        if f.shape != data.shape:
            raise ValueError(f"Flat size differs from {Path(light.path).name}")
        fm = f - b if b is not None else f
        norm = np.nanmedian(fm[np.isfinite(fm)])
        if not np.isfinite(norm) or abs(norm) < 1e-12:
            raise ValueError("Flat has invalid normalization")
        data /= fm / norm
    if auto_correct and d is None:
        data,light.correction_count=_cosmetic_correct(data)
    return data


def round_stars(data):
    """Estimate common directional PSF blur from isolated stars and gently invert it."""
    a = np.asarray(data, dtype=np.float32)
    rgb_last = a.ndim == 3 and a.shape[-1] in (3, 4)
    rgb_first = a.ndim == 3 and a.shape[0] in (3, 4) and not rgb_last
    channels = np.moveaxis(a, 0, -1) if rgb_first else a
    luminance = np.mean(channels[..., :3], axis=-1) if channels.ndim == 3 else channels
    finite = np.isfinite(luminance)
    sample = luminance[finite]
    if sample.size < 100:
        return a, "Not enough valid image data to estimate star shape"
    background = float(np.percentile(sample, 40))
    noise = 1.4826 * float(np.median(np.abs(sample[sample <= background] - np.median(sample[sample <= background]))))
    threshold = background + max(5 * noise, 0.002 * (float(np.percentile(sample, 99.9)) - background))
    peaks = (luminance == maximum_filter(luminance, size=9)) & (luminance > threshold) & finite
    yy, xx = np.nonzero(peaks)
    if len(xx) < 8:
        return a, "Too few isolated stars found; image left unchanged"
    values = luminance[yy, xx]
    order = np.argsort(values)[::-1]
    radius = 7
    covariances = []
    chosen = []
    for idx in order[:1500]:
        x, y = int(xx[idx]), int(yy[idx])
        if x < radius or y < radius or x + radius >= luminance.shape[1] or y + radius >= luminance.shape[0]:
            continue
        if any((x - px) ** 2 + (y - py) ** 2 < 14 ** 2 for px, py in chosen):
            continue
        patch = luminance[y-radius:y+radius+1, x-radius:x+radius+1]
        if not np.all(np.isfinite(patch)): continue
        signal = np.clip(patch - np.percentile(patch, 20), 0, None)
        total = float(signal.sum())
        if total <= 0: continue
        gy, gx = np.mgrid[-radius:radius+1, -radius:radius+1]
        mx, my = float((signal*gx).sum()/total), float((signal*gy).sum()/total)
        dx, dy = gx-mx, gy-my
        cov = np.array([[(signal*dx*dx).sum()/total, (signal*dx*dy).sum()/total], [(signal*dx*dy).sum()/total, (signal*dy*dy).sum()/total]])
        eigval, eigvec = np.linalg.eigh(cov)
        if eigval[0] < 0.25 or eigval[1] / eigval[0] < 1.25 or eigval[1] > 16: continue
        covariances.append(cov); chosen.append((x,y))
        if len(covariances) >= 80: break
    if len(covariances) < 8:
        return a, f"Only {len(covariances)} elongated stars found; image left unchanged"
    median_cov = np.median(np.stack(covariances), axis=0)
    eigval, eigvec = np.linalg.eigh(median_cov)
    delta = eigvec @ np.diag([0, max(0, min(float(eigval[1]-eigval[0]), 2.25))]) @ eigvec.T
    if eigval[1] - eigval[0] < 0.15:
        return a, "Star shapes are already close to round; no correction applied"
    extent = max(2, int(np.ceil(4 * np.sqrt(max(float(eigval[1]-eigval[0]), 0.15)))))
    ky, kx = np.mgrid[-extent:extent+1, -extent:extent+1]
    inv = np.linalg.pinv(delta + np.eye(2)*0.06)
    coords = np.stack((kx,ky),axis=-1)
    kernel = np.exp(-0.5*np.einsum('...i,ij,...j->...',coords,inv,coords)); kernel /= kernel.sum()
    plane = luminance
    pad = extent + 8
    padded = np.pad(plane, ((pad,pad),(pad,pad)), mode='reflect')
    fh, fw = next_fast_len(padded.shape[0]), next_fast_len(padded.shape[1])
    padded = np.pad(padded, ((0,fh-padded.shape[0]),(0,fw-padded.shape[1])), mode='reflect')
    psf = np.zeros((fh,fw),np.float32); psf[:kernel.shape[0],:kernel.shape[1]]=kernel
    psf=np.roll(psf,(-extent,-extent),(0,1)); transfer=fft2(psf)
    # Small Wiener floor limits noise amplification and ringing.
    gain=np.conj(transfer)/(np.abs(transfer)**2 + 0.025)
    def deconvolve(channel):
        channel = np.asarray(channel, dtype=np.float32)
        valid = np.isfinite(channel)
        fill = float(np.nanmedian(channel))
        channel = np.where(valid, channel, fill)
        p=np.pad(channel,((pad,pad),(pad,pad)),mode='reflect')
        p=np.pad(p,((0,fh-p.shape[0]),(0,fw-p.shape[1])),mode='reflect')
        restored=ifft2(fft2(p)*gain).real
        restored = restored[pad:pad+channel.shape[0],pad:pad+channel.shape[1]].astype(np.float32)
        restored[~valid] = np.nan
        return restored
    if channels.ndim == 2:
        result=deconvolve(channels)
    else:
        result=np.stack([deconvolve(channels[...,i]) for i in range(channels.shape[-1])],axis=-1)
    if rgb_first: result=np.moveaxis(result,-1,0)
    ratio=float(eigval[1]/max(eigval[0],1e-6))
    return result, f"Corrected {len(covariances)} elongated stars · measured axis ratio {ratio:.2f}:1"


def _apply_transient_object_mask(arrays, sigma, progress=None, tile_size=256):
    """Mask positive per-light temporal outliers without building a full-size mask cube."""
    if arrays.shape[0] < 4:
        return 0
    channel_first = arrays.ndim == 4 and arrays.shape[1] in (3, 4) and arrays.shape[-1] not in (3, 4)
    height, width = arrays.shape[-2:] if channel_first else arrays.shape[1:3]
    rejected = 0
    tiles = math.ceil(height/tile_size)*math.ceil(width/tile_size)
    completed = 0
    for y0 in range(0,height,tile_size):
        y1=min(y0+tile_size,height)
        for x0 in range(0,width,tile_size):
            x1=min(x0+tile_size,width)
            if channel_first:
                block=np.moveaxis(arrays[:,:,y0:y1,x0:x1],1,-1)
            elif arrays.ndim==4:
                block=arrays[:,y0:y1,x0:x1,:]
            else:
                block=arrays[:,y0:y1,x0:x1]
            if not np.any(np.isfinite(block)):
                completed+=1
                continue
            center=np.nanmedian(block,axis=0)
            delta=block-center[None,...]
            if block.ndim==4:
                rgb_delta=delta[...,:3]
                score=np.max(np.where(np.isfinite(rgb_delta),rgb_delta,-np.inf),axis=-1)
                spread=np.nanmedian(np.abs(rgb_delta),axis=0)
                scale=1.4826*np.nanmean(spread,axis=-1)
            else:
                score=delta
                scale=1.4826*np.nanmedian(np.abs(delta),axis=0)
            finite_scale=scale[np.isfinite(scale)]
            global_noise=float(np.median(finite_scale)) if finite_scale.size else 0.0
            threshold=np.maximum(float(sigma)*scale,max(3.5*global_noise,1e-6))
            mask=(score>threshold[None,...])&np.isfinite(score)
            rejected+=int(np.count_nonzero(mask))
            for frame_index in range(block.shape[0]):
                if block.ndim==4: block[frame_index][mask[frame_index],:]=np.nan
                else: block[frame_index][mask[frame_index]]=np.nan
            completed+=1
        if progress is not None:
            progress(79+int(3*completed/max(tiles,1)),"Building transient-object rejection mask")
    return rejected


class _TransientWarmupBuffer:
    """Short-lived disk buffer for the first four registered lights in large sessions."""
    def __init__(self, image_shape, frame_count=4):
        self.directory=tempfile.TemporaryDirectory(prefix="AstroStack_mask_")
        self.data=None; self.weights=[]
        required=int(np.prod(image_shape,dtype=np.int64))*4*frame_count
        try:
            if shutil.disk_usage(self.directory.name).free < required*1.1:
                raise OSError("Not enough temporary disk space for the initial transient mask")
            self.data=np.lib.format.open_memmap(Path(self.directory.name)/"warmup.npy",mode="w+",
                dtype=np.float32,shape=(frame_count,*image_shape))
        except Exception:
            self.directory.cleanup(); self.directory=None
            raise
    def close(self):
        if self.data is not None:
            self.data.flush()
            self.data._mmap.close()
            self.data=None
        if self.directory is not None:
            self.directory.cleanup(); self.directory=None
    def __del__(self):
        try: self.close()
        except Exception: pass


def _stack_frames_legacy(frames, reference_index, method, sigma, calibration, progress, correct_stars=False, preview_callback=None, profile="Deepsky", auto_correct=True, mask_transients=True):
    """Calibrate, star-register, and integrate enabled lights."""
    lights = [f for f in frames if f.kind == "Light" and f.enabled]
    if not lights:
        raise ValueError("Add at least one enabled light frame")
    ref_path = frames[reference_index].path if 0 <= reference_index < len(frames) else None
    ref_frame = next((f for f in lights if f.path == ref_path), lights[0])
    bias, dark, flat = calibration
    master_bias = _master(bias)
    master_dark = _master(dark)
    if master_dark is not None and master_bias is not None:
        if master_dark.shape != master_bias.shape:
            raise ValueError("Bias and dark frames must have matching dimensions")
        master_dark = master_dark - master_bias
    master_flat = _master(flat)
    if master_flat is not None and master_bias is not None and master_flat.shape != master_bias.shape:
        raise ValueError("Bias and flat frames must have matching dimensions")
    prepared, errors = [], []
    for i, frame in enumerate(lights):
        progress(int(10 + 20 * (i + 1) / len(lights)), f"Calibrating {Path(frame.path).name}")
        try:
            if Path(frame.path).suffix.lower() in JPEG_EXTENSIONS and (master_bias is not None or master_dark is not None or master_flat is not None):
                errors.append(f"{Path(frame.path).name}: dark/bias/flat calibration skipped for processed JPEG data")
            prepared.append((frame, _calibrate(frame, bias, dark, flat, master_bias, master_dark, master_flat,auto_correct)))
        except Exception as exc:
            errors.append(f"{Path(frame.path).name}: {exc}")
    if not prepared:
        raise ValueError("No light frames could be calibrated")
    corrected=sum(f.correction_count for f,_ in prepared)
    if corrected: errors.append(f"Automatic light correction replaced {corrected:,} isolated hot/dead pixel(s).")
    if ref_path is None:
        def quality(item):
            plane = display_plane(item[1]); plane = np.mean(plane, axis=-1) if plane.ndim == 3 else plane
            sample = plane[::max(1, plane.shape[0]//1000), ::max(1, plane.shape[1]//1000)]
            return float(np.nanmedian(np.abs(laplace(sample))))
        ref_frame, ref = max(prepared, key=quality)
    else:
        ref = next((a for f, a in prepared if f.path == ref_frame.path), prepared[0][1])
    ref2 = display_plane(ref)
    if ref2.ndim == 3:
        ref2 = np.mean(ref2, axis=-1)
    registered = []
    try:
        import astroalign
    except ImportError as exc:
        raise RuntimeError("Astroalign is required for star registration. Install requirements.txt") from exc
    preview_sum=None; preview_count=None; preview_stride=max(1,int(np.ceil(max(ref2.shape)/900)))
    preview_interval=max(1,len(prepared)//24)
    for i, (frame, arr) in enumerate(prepared):
        progress(int(30 + 45 * (i + 1) / len(prepared)), f"Registering {Path(frame.path).name}")
        plane = display_plane(arr)
        if plane.ndim == 3:
            plane = np.mean(plane, axis=-1)
        try:
            if frame.path == ref_frame.path:
                warped, footprint = arr, np.ones(ref2.shape, bool)
            else:
                if arr.ndim == 2:
                    detection_sigma=3.5 if profile=="Widefield" else (4.5 if profile.startswith("Astroscape") else 5.0)
                    max_points=50 if profile=="Deepsky" else 80
                    transform,_=astroalign.find_transform(arr,ref,detection_sigma=detection_sigma,max_control_points=max_points)
                    warped, missing = astroalign.apply_transform(transform,arr,ref,fill_value=np.nan)
                    footprint = ~missing & np.isfinite(warped)
                else:
                    channel_first = arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4)
                    channels = np.moveaxis(arr, 0, -1) if channel_first else arr
                    ref_channels = np.moveaxis(ref, 0, -1) if ref.ndim == 3 and ref.shape[0] in (3,4) and ref.shape[-1] not in (3,4) else ref
                    src_gray = np.mean(channels[..., :3], axis=-1)
                    ref_gray = np.mean(ref_channels[..., :3], axis=-1) if ref_channels.ndim == 3 else ref_channels
                    detection_sigma=3.5 if profile=="Widefield" else (4.5 if profile.startswith("Astroscape") else 5.0)
                    max_points=50 if profile=="Deepsky" else 80
                    transform, _ = astroalign.find_transform(src_gray, ref_gray,detection_sigma=detection_sigma,max_control_points=max_points)
                    warped_channels = []
                    for channel in range(channels.shape[-1]):
                        plane, _ = astroalign.apply_transform(transform, channels[..., channel], ref_gray, fill_value=np.nan)
                        warped_channels.append(plane)
                    warped = np.stack(warped_channels, axis=-1)
                    if channel_first: warped = np.moveaxis(warped, -1, 0)
                    _, missing = astroalign.apply_transform(transform, np.ones(src_gray.shape, np.uint8), ref_gray, fill_value=0)
                    finite = np.all(np.isfinite(warped), axis=0 if channel_first else -1)
                    footprint = ~missing.astype(bool) & finite
            if warped.ndim == 2:
                spatial_shape = warped.shape
            elif warped.shape[0] in (3, 4) and warped.shape[-1] not in (3, 4):
                spatial_shape = warped.shape[-2:]
            else:
                spatial_shape = warped.shape[:2]
            if spatial_shape == ref2.shape:
                weight=measure_subframe_quality(arr)["weight"] if method=="Weighted sigma clipped mean" else 1.0
                registered.append((warped, footprint, weight))
                if preview_callback is not None:
                    small=display_plane(warped)[::preview_stride,::preview_stride].astype(np.float32)
                    good=np.isfinite(small) if small.ndim==2 else np.all(np.isfinite(small),axis=-1)
                    if preview_sum is None:
                        preview_sum=np.zeros_like(small,dtype=np.float32); preview_count=np.zeros(good.shape,np.float32)
                    if small.ndim==3: good3=good[...,None]
                    else: good3=good
                    preview_sum+=np.where(good3,small,0); preview_count+=good
                    if i==0 or (i+1)%preview_interval==0 or i+1==len(prepared):
                        denom=preview_count[...,None] if preview_sum.ndim==3 else preview_count
                        snapshot=np.divide(preview_sum,denom,out=np.full_like(preview_sum,np.nan),where=denom>0)
                        preview_callback(snapshot.copy(),len(registered))
        except Exception as exc:
            errors.append(f"{Path(frame.path).name}: registration failed ({exc})")
    if not registered:
        raise ValueError("No frames registered successfully")
    # Common footprint avoids black borders and unequal integration coverage.
    common = np.logical_and.reduce([m for _, m, _ in registered])
    if not np.any(common):
        raise ValueError("Registered frames have no common valid area")
    def apply_footprint(a):
        if a.ndim == 2: return np.where(common, a, np.nan)
        if a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4): return np.where(common[None, ...], a, np.nan)
        return np.where(common[..., None], a, np.nan)
    arrays = np.stack([apply_footprint(a) for a, _, _ in registered])
    weights=np.asarray([max(float(w),1e-6) for _,_,w in registered],dtype=np.float32)
    weights/=np.median(weights)
    weights=np.clip(weights,0.1,10.0)
    transient_pixels=0
    if mask_transients:
        if len(registered)>=4:
            transient_pixels=_apply_transient_object_mask(arrays,float(sigma),progress)
            if transient_pixels: errors.append(f"Transient-object mask rejected {transient_pixels:,} bright outlier pixel(s) across registered lights.")
        else:
            errors.append("Transient-object masking needs at least four registered lights; no transient mask was applied.")
    progress(83, "Rejecting outliers and integrating")
    if method == "Median":
        out = np.nanmedian(arrays, axis=0)
    elif method == "Sigma clipped mean" or (profile.startswith("Astroscape") and method=="Mean"):
        out = np.nanmean(sigma_clip(arrays, sigma=float(sigma), axis=0, masked=True, copy=False), axis=0)
    elif method == "Weighted sigma clipped mean":
        clipped=sigma_clip(arrays,sigma=float(sigma),axis=0,masked=True,copy=False)
        values=np.asarray(np.ma.filled(clipped,0),dtype=np.float32)
        valid=~np.ma.getmaskarray(clipped)&np.isfinite(arrays)
        wshape=(len(weights),)+(1,)*(arrays.ndim-1)
        weighted=weights.reshape(wshape)
        numerator=np.sum(np.where(valid,values*weighted,0),axis=0)
        denominator=np.sum(valid*weighted,axis=0)
        out=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan,dtype=np.float32),where=denominator>0)
    else:
        out = np.nanmean(arrays, axis=0)
    if out.ndim == 3 and out.shape[0] in (3, 4) and out.shape[-1] not in (3, 4):
        out[:, ~common] = np.nan
    elif out.ndim == 3:
        out[~common, :] = np.nan
    else:
        out[~common] = np.nan
    star_note = ""
    if correct_stars:
        progress(91, "Measuring stellar shapes and applying gentle roundness correction")
        out, star_note = round_stars(out)
    progress(100, f"Stack complete · {len(registered)} frames")
    if star_note: errors.append(star_note)
    if preview_callback is not None:
        final_preview=display_plane(out)[::preview_stride,::preview_stride].copy()
        preview_callback(final_preview,len(registered))
    return out.astype(np.float32), len(registered), errors, ref_frame.header


def _stack_frames_streaming(frames, reference_index, method, sigma, calibration, progress, correct_stars=False, preview_callback=None, profile="Deepsky", auto_correct=True, mask_transients=True):
    """Register and integrate one light at a time to keep large sessions in RAM."""
    lights=[f for f in frames if f.kind=="Light" and f.enabled]
    if not lights: raise ValueError("Add at least one enabled light frame")
    bias,dark,flat=calibration
    master_bias=_master(bias); master_dark=_master(dark); master_flat=_master(flat)
    if master_dark is not None and master_bias is not None:
        if master_dark.shape!=master_bias.shape: raise ValueError("Bias and dark frames must have matching dimensions")
        master_dark=master_dark-master_bias
    if master_flat is not None and master_bias is not None and master_flat.shape!=master_bias.shape:
        raise ValueError("Bias and flat frames must have matching dimensions")
    ref_frame=lights[reference_index] if 0<=reference_index<len(lights) else None
    if ref_frame is None:
        def score_preview(frame):
            image=frame.preview
            if image is None: return -np.inf
            plane=display_plane(image); gray=np.mean(plane[...,:3],axis=-1) if plane.ndim==3 else plane
            return float(np.nanmedian(np.abs(laplace(gray.astype(np.float32)))))
        ref_frame=max(lights,key=score_preview)
    progress(7,f"Loading alignment reference · {Path(ref_frame.path).name}")
    ref=display_plane(_calibrate(ref_frame,bias,dark,flat,master_bias,master_dark,master_flat,auto_correct)).astype(np.float32)
    ref_frame.data=None
    ref_gray=np.mean(ref[...,:3],axis=-1) if ref.ndim==3 else ref
    try: import astroalign
    except ImportError as exc: raise RuntimeError("Astroalign is required for star registration. Install requirements.txt") from exc
    mean=None; m2=None; count=None; common=np.ones(ref_gray.shape,bool); errors=[]; integrated=0; transient_pixels=0
    clip_sigma=float(sigma)
    preview_stride=max(1,int(np.ceil(max(ref_gray.shape)/900)))
    preview_interval=max(1,len(lights)//24)
    warmup=None
    if mask_transients and len(lights)>=4:
        try: warmup=_TransientWarmupBuffer(ref.shape)
        except OSError as exc: errors.append(f"Initial transient mask buffer unavailable ({exc}); only later-frame artifacts can be masked.")
    for i,frame in enumerate(lights):
        phase="Registering and masking" if mask_transients else "Registering and integrating"
        progress(int(23+56*i/len(lights)),f"{phase} {i+1}/{len(lights)} · {Path(frame.path).name}")
        try:
            arr=ref.copy() if frame.path==ref_frame.path else display_plane(_calibrate(frame,bias,dark,flat,master_bias,master_dark,master_flat,auto_correct)).astype(np.float32)
            if Path(frame.path).suffix.lower() in JPEG_EXTENSIONS and (master_bias is not None or master_dark is not None or master_flat is not None):
                if i==0: errors.append("Dark/bias/flat calibration is skipped for processed JPEG lights.")
            source_gray=np.mean(arr[...,:3],axis=-1) if arr.ndim==3 else arr
            if frame.path==ref_frame.path:
                warped=arr.copy(); footprint=np.ones(ref_gray.shape,bool)
            elif arr.ndim==2:
                detection_sigma=3.5 if profile=="Widefield" else (4.5 if profile.startswith("Astroscape") else 5.0)
                max_points=50 if profile=="Deepsky" else 80
                transform,_=astroalign.find_transform(arr,ref,detection_sigma=detection_sigma,max_control_points=max_points)
                warped,missing=astroalign.apply_transform(transform,arr,ref,fill_value=np.nan)
                warped=np.asarray(warped,dtype=np.float32); footprint=~np.asarray(missing,dtype=bool)&np.isfinite(warped)
            else:
                stride=max(1,int(np.ceil(max(ref_gray.shape)/1800)))
                small_source=source_gray[::stride,::stride]; small_ref=ref_gray[::stride,::stride]
                detection_sigma=3.5 if profile=="Widefield" else (4.5 if profile.startswith("Astroscape") else 5.0)
                max_points=50 if profile=="Deepsky" else 80
                small_transform,_=astroalign.find_transform(small_source,small_ref,detection_sigma=detection_sigma,max_control_points=max_points)
                from skimage.transform import SimilarityTransform
                scale=np.diag([float(stride),float(stride),1.0]); inverse=np.diag([1/float(stride),1/float(stride),1.0])
                transform=SimilarityTransform(matrix=scale@small_transform.params@inverse)
                channels=[np.asarray(astroalign.apply_transform(transform,arr[...,c],ref_gray,fill_value=np.nan)[0],dtype=np.float32) for c in range(arr.shape[-1])]
                warped=np.stack(channels,axis=-1).astype(np.float32)
                _,missing=astroalign.apply_transform(transform,np.ones(source_gray.shape,np.uint8),ref_gray,fill_value=0)
                footprint=~np.asarray(missing,dtype=bool)&np.all(np.isfinite(warped),axis=-1)
            if warped.shape[:2]!=ref_gray.shape: raise ValueError("registered dimensions differ from reference")
            if method=="Weighted sigma clipped mean":
                weight=measure_subframe_quality(arr)["weight"]
            else: weight=1.0
            w=float(np.clip(weight,0.1,10.0))
            valid=footprint & (np.isfinite(warped) if warped.ndim==2 else np.all(np.isfinite(warped),axis=-1))
            if mean is None:
                mean=np.zeros_like(warped,dtype=np.float32); m2=np.zeros_like(mean,dtype=np.float32); count=np.zeros(ref_gray.shape,np.float32)
            common &= footprint
            candidate_valid=valid.copy()
            if warmup is not None and integrated<4:
                if warped.ndim==3: warmup.data[integrated]=np.where(candidate_valid[...,None],warped,np.nan)
                else: warmup.data[integrated]=np.where(candidate_valid,warped,np.nan)
                warmup.weights.append(w)
            delta=warped-mean
            variance=np.mean(m2[...,:3],axis=-1) if m2.ndim==3 else m2
            sample_sigma=np.sqrt(np.maximum(variance,0)/np.maximum(count-1,1))
            if warped.ndim==3:
                residual=np.max(np.abs(delta[...,:3]),axis=-1)
                positive_residual=np.max(delta[...,:3],axis=-1)
            else:
                residual=np.abs(delta); positive_residual=delta
            tolerance=clip_sigma*sample_sigma
            if mask_transients and warmup is None and integrated>=4:
                noise_sample=positive_residual[candidate_valid]
                if noise_sample.size>250000: noise_sample=noise_sample[::int(np.ceil(noise_sample.size/250000))]
                if noise_sample.size:
                    noise_center=float(np.median(noise_sample))
                    robust_noise=1.4826*float(np.median(np.abs(noise_sample-noise_center)))
                    mask_threshold=np.maximum(tolerance,max(4.0*robust_noise,1e-6))
                    transient_mask=candidate_valid&(count>=3)&(positive_residual>mask_threshold)
                    transient_pixels+=int(np.count_nonzero(transient_mask))
                    valid &= ~transient_mask
            if (method in ("Sigma clipped mean","Weighted sigma clipped mean") or profile.startswith("Astroscape")) and integrated>=3:
                valid &= (count<4)|(residual<=np.maximum(tolerance,1e-6))
            new_count=count+valid*w
            delta=warped-mean
            factor=np.divide(valid*w,new_count,out=np.zeros_like(count),where=new_count>0)
            if warped.ndim==3: factor=factor[...,None]
            updated=mean+delta*factor
            m2+=np.where(valid[...,None] if warped.ndim==3 else valid,(delta*(warped-updated))*w,0)
            mean=np.where(valid[...,None] if warped.ndim==3 else valid,updated,mean)
            count=new_count; integrated+=1
            if warmup is not None and integrated==4:
                progress(int(23+56*i/len(lights)),"Building a mask from the first four aligned lights")
                transient_pixels+=_apply_transient_object_mask(warmup.data,clip_sigma)
                mean.fill(0); m2.fill(0); count.fill(0)
                for seed_index,seed_weight in enumerate(warmup.weights):
                    seed=warmup.data[seed_index]
                    seed_valid=np.isfinite(seed) if seed.ndim==2 else np.all(np.isfinite(seed),axis=-1)
                    seed_count=count+seed_valid*seed_weight
                    seed_delta=seed-mean
                    seed_factor=np.divide(seed_valid*seed_weight,seed_count,out=np.zeros_like(count),where=seed_count>0)
                    if seed.ndim==3: seed_factor=seed_factor[...,None]
                    seed_updated=mean+seed_delta*seed_factor
                    m2+=np.where(seed_valid[...,None] if seed.ndim==3 else seed_valid,
                                 (seed_delta*(seed-seed_updated))*seed_weight,0)
                    mean=np.where(seed_valid[...,None] if seed.ndim==3 else seed_valid,seed_updated,mean)
                    count=seed_count
                warmup.close(); warmup=None
            if preview_callback is not None and (integrated==1 or integrated%preview_interval==0 or integrated==len(lights)):
                sample=mean[::preview_stride,::preview_stride].copy()
                sample_count=count[::preview_stride,::preview_stride]
                if sample.ndim==2: sample[sample_count<=0]=np.nan
                else: sample[sample_count<=0,:]=np.nan
                preview_callback(sample,integrated)
        except Exception as exc:
            errors.append(f"{Path(frame.path).name}: registration failed ({exc})")
        finally:
            frame.data=None
    if warmup is not None:
        warmup.close(); warmup=None
    if mean is None or integrated==0: raise ValueError("No frames registered successfully. "+"; ".join(errors[:8]))
    if not np.any(common): raise ValueError("Registered frames have no common valid area")
    if mean.ndim==2: mean[~common]=np.nan
    else: mean[~common,:]=np.nan
    corrected=sum(f.correction_count for f in lights)
    if corrected: errors.append(f"Automatic light correction replaced {corrected:,} isolated hot/dead pixel(s).")
    if mask_transients:
        if integrated<4: errors.append("Transient-object masking needs at least four registered lights; no transient mask was applied.")
        elif transient_pixels: errors.append(f"Transient-object mask rejected {transient_pixels:,} bright outlier pixel(s) across registered lights.")
    if method=="Median": errors.append("Large-session memory mode used a streaming clipped mean as a safe approximation to median.")
    if correct_stars:
        if mean.size>40_000_000: errors.append("Elongated-star correction was skipped on this very large image to avoid exhausting memory.")
        else:
            progress(92,"Applying elongated-star correction")
            mean,star_note=round_stars(mean)
            if star_note: errors.append(star_note)
    progress(100,f"Integration complete · {integrated} frames")
    return mean.astype(np.float32),integrated,errors,ref_frame.header


def stack_frames(frames, reference_index, method, sigma, calibration, progress, correct_stars=False, preview_callback=None, profile="Deepsky", auto_correct=True, mask_transients=True):
    lights=[f for f in frames if f.kind=="Light" and f.enabled]
    total=0
    for frame in lights:
        shape=frame.shape or (frame.data.shape if frame.data is not None else None)
        if shape is None:
            try: frame.load(); shape=frame.shape
            finally: frame.data=None
        if shape:
            channels=int(shape[-1]) if len(shape)==3 and shape[-1] in (3,4) else 1
            total+=int(np.prod(shape))*4
    try:
        if len(lights)>20 or total>512*1024*1024:
            return _stack_frames_streaming(frames,reference_index,method,sigma,calibration,progress,correct_stars,preview_callback,profile,auto_correct,mask_transients)
        return _stack_frames_legacy(frames,reference_index,method,sigma,calibration,progress,correct_stars,preview_callback,profile,auto_correct,mask_transients)
    finally:
        for frame in frames:
            frame.data=None
        for group in calibration:
            for frame in group: frame.data=None


def save_stack(path, data, header, fmt, auto_stretch=True, color_enhance=False, dark_background=False, denoise=False, options=None):
    p = Path(path)
    if fmt in ("FITS", "FITS32", "FITS16"):
        pixels = np.asarray(data, dtype=np.float32) if fmt in ("FITS", "FITS32") else data
        if fmt == "FITS16":
            finite = np.asarray(pixels)[np.isfinite(pixels)]
            if not finite.size: raise ValueError("The image has no finite pixel values")
            lo, hi = float(np.min(finite)), float(np.max(finite))
            pixels = np.clip((np.nan_to_num(pixels, nan=lo)-lo)/max(hi-lo, 1e-20)*65535,0,65535).astype(np.uint16)
            if isinstance(header, fits.Header): header = header.copy()
            else:
                converted=fits.Header()
                for key,value in (header or {}).items():
                    try: converted[str(key)[:8].upper()]=value
                    except Exception: pass
                header=converted
            header["ASTMIN"]=(lo,"Original minimum before 16-bit scaling")
            header["ASTMAX"]=(hi,"Original maximum before 16-bit scaling")
        if data.ndim == 3 and data.shape[-1] in (3, 4) and data.shape[0] not in (3, 4):
            pixels = np.moveaxis(data, -1, 0)
        if not isinstance(header, fits.Header):
            converted = fits.Header()
            for key, value in (header or {}).items():
                try: converted[str(key)[:8].upper()] = value
                except Exception: pass
            header = converted
        fits.writeto(p, pixels, header=header, overwrite=True, output_verify="silentfix")
    elif fmt in ("TIFF", "TIFF8", "TIFF16", "TIFF32"):
        import tifffile
        if fmt == "TIFF32":
            pixels = np.asarray(display_plane(data), dtype=np.float32)
        else:
            bits = 16 if fmt == "TIFF16" else 8
            pixels = render_stacked(data, auto_stretch, color_enhance, dark_background, denoise, options, bits)
        tifffile.imwrite(p, pixels, metadata={"axes": "YXC" if pixels.ndim == 3 else "YX"})
    elif fmt == "JPEG":
        from PIL import Image
        pixels = render_stacked(data, auto_stretch, color_enhance, dark_background, denoise, options)
        if pixels.ndim == 3 and pixels.shape[-1] == 1: pixels=pixels[...,0]
        Image.fromarray(pixels).convert("RGB" if pixels.ndim==3 else "L").save(p,format="JPEG",quality=95,subsampling=0)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")


def remove_stars(data, strength=1.0):
    """Detect compact stellar sources and reconstruct their masked regions in linear data."""
    from skimage.restoration import inpaint_biharmonic
    try:
        import sep
    except ImportError as exc:
        raise RuntimeError("Star detection needs the SEP package") from exc
    original=np.asarray(data,dtype=np.float32)
    shown=display_plane(original)
    rgb=shown.ndim==3
    luminance=np.mean(shown[...,:3],axis=-1) if rgb else shown
    valid=np.isfinite(luminance)
    safe=np.ascontiguousarray(np.where(valid,luminance,np.nanmedian(luminance)).astype(np.float32))
    background=sep.Background(safe,bw=64,bh=64,fw=3,fh=3)
    residual=np.ascontiguousarray(safe-background.back(),dtype=np.float32)
    rms_map=np.ascontiguousarray(background.rms(),dtype=np.float32)
    # SEP has a default 300k-pixel object buffer. Dense Milky Way fields can
    # exceed it across a full 24MP image, so detect tile by tile. Each tile is
    # smaller than the buffer and overlapping borders are assigned once.
    tile=512; overlap=32; step=tile-overlap; found=[]
    for y0 in range(0,residual.shape[0],step):
        y1=min(y0+tile,residual.shape[0])
        for x0 in range(0,residual.shape[1],step):
            x1=min(x0+tile,residual.shape[1])
            local=sep.extract(np.ascontiguousarray(residual[y0:y1,x0:x1]),3.0,
                err=np.ascontiguousarray(rms_map[y0:y1,x0:x1]),minarea=5,deblend_nthresh=32,deblend_cont=0.003)
            if not len(local): continue
            left=x0+(0 if x0==0 else overlap//2); right=x1-(0 if x1==residual.shape[1] else overlap//2)
            top=y0+(0 if y0==0 else overlap//2); bottom=y1-(0 if y1==residual.shape[0] else overlap//2)
            keep=(local['x']>=left-x0)&(local['x']<right-x0)&(local['y']>=top-y0)&(local['y']<bottom-y0)
            local=local[keep].copy()
            local['x']+=x0; local['y']+=y0
            if len(local): found.append(local)
    if not found: return display_plane(original).copy(),0,np.zeros(luminance.shape,dtype=bool)
    objects=np.concatenate(found)
    if len(objects)==0: return display_plane(original).copy(),0,np.zeros(luminance.shape,dtype=bool)
    mask=np.zeros(luminance.shape,dtype=bool)
    # A broader mask removes more of each stellar halo before reconstruction.
    factor=3.0+max(0,float(strength))*1.6
    count=0
    for obj in objects:
        major=max(float(obj["a"]),float(obj["b"]))
        minor=max(0.35,min(float(obj["a"]),float(obj["b"])))
        # Compact, approximately PSF-sized detections are treated as stars.
        if major>10 or major/minor>3.0 or obj["npix"]>1200: continue
        px=int(np.clip(round(float(obj["x"])),0,rms_map.shape[1]-1))
        py=int(np.clip(round(float(obj["y"])),0,rms_map.shape[0]-1))
        if obj["peak"]<2.5*max(float(rms_map[py,px]),1e-8): continue
        radius_a=max(3.0,factor*float(obj["a"]))
        radius_b=max(3.0,factor*float(obj["b"]))
        extent=int(np.ceil(max(radius_a,radius_b)*1.5+1))
        x0,y0=int(obj["x"]),int(obj["y"])
        xa,xb=max(0,x0-extent),min(mask.shape[1],x0+extent+1)
        ya,yb=max(0,y0-extent),min(mask.shape[0],y0+extent+1)
        yy,xx=np.mgrid[ya:yb,xa:xb]
        dx=xx-float(obj["x"]); dy=yy-float(obj["y"]); theta=float(obj["theta"])
        xr=dx*np.cos(theta)+dy*np.sin(theta); yr=-dx*np.sin(theta)+dy*np.cos(theta)
        mask[ya:yb,xa:xb] |= (xr/radius_a)**2+(yr/radius_b)**2 <= 1
        count+=1
    mask &= valid
    if count==0 or not np.any(mask): return display_plane(original).copy(),0,np.zeros(luminance.shape,dtype=bool)
    if rgb:
        channels=shown[...,:3]
        safe_channels=np.where(np.isfinite(channels),channels,np.nanmedian(channels,axis=(0,1)))
        starless=inpaint_biharmonic(safe_channels,mask,channel_axis=-1,split_into_regions=True).astype(np.float32)
        starless[~valid]=np.nan
    else:
        starless=inpaint_biharmonic(np.where(valid,shown,np.nanmedian(shown)),mask,channel_axis=None,
                                    split_into_regions=True).astype(np.float32)
        starless[~valid]=np.nan
    return starless,count,mask
