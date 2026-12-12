"""Paint the reviewed Gaia halo/spike mask on the VIS tile and update the weight."""
from pathlib import Path
import argparse
import json
import math
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parents[1]

def read_config(path: Path, band: str) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if str(config.get("band", "")).upper() != band:
        raise ValueError(f"{path} 中 band={config.get('band')!r}，预期 {band}")
    parameters = config.get("mask")
    if not isinstance(parameters, dict):
        raise ValueError(f"{path} 缺少 mask 参数")
    required = (
        "reference_mag", "halo_radius_pix", "spike_length_pix",
        "spike_width_pix", "growth_per_mag", "n_axes", "angle_deg",
    )
    missing = [key for key in required if key not in parameters]
    if missing:
        raise ValueError(f"{path} 缺少遮罩参数：{', '.join(missing)}")
    return {key: float(parameters[key]) for key in required}

def paint_star(mask: np.ndarray, x: float, y: float, mag: float, params: dict) -> None:
    """Add one circular halo and its diffraction spikes to a boolean mask."""
    scale = params["growth_per_mag"] ** (params["reference_mag"] - mag)
    radius = params["halo_radius_pix"] * scale
    length = params["spike_length_pix"] * scale
    width = params["spike_width_pix"] * scale
    axes = max(0, int(params["n_axes"]))
    if not all(math.isfinite(v) for v in (radius, length, width)):
        return

    # The configured halo and spikes meet at the circle edge, matching the
    # white mask outlines drawn by gaia_mask_web in image pixel coordinates.
    extent = max(radius, length) + 2.0
    ny, nx = mask.shape
    x0, x1 = max(0, int(math.floor(x - extent))), min(nx, int(math.ceil(x + extent + 1)))
    y0, y1 = max(0, int(math.floor(y - extent))), min(ny, int(math.ceil(y + extent + 1)))
    if x0 >= x1 or y0 >= y1:
        return

    half_width = width / 2.0
    join = math.sqrt(max(0.0, radius * radius - min(half_width, radius) ** 2)) if radius > 0 else 0.0
    base_angle = math.radians(params["angle_deg"])
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dx = xx - x
    dy = yy - y
    local = mask[y0:y1, x0:x1]
    if radius > 0:
        local[(dx * dx + dy * dy) <= radius * radius] = True
    if axes <= 0 or width <= 0 or length <= 0:
        return
    for axis in range(axes):
        theta = base_angle + axis * math.pi / axes
        along = dx * math.cos(theta) + dy * math.sin(theta)
        across = -dx * math.sin(theta) + dy * math.cos(theta)
        arm = (np.abs(along) >= join) & (np.abs(along) <= length) & (np.abs(across) <= half_width)
        local[arm] = True

def make_mask(settings):
    params = read_config(settings, 'VIS')
    g_max = float(json.loads(settings.read_text())['g_max'])
    cat = Table.read(ROOT/'data/gaia_dr3_sources.fits')
    science, header = fits.getdata(ROOT/'data/vis.fits', header=True)
    weight, wh = fits.getdata(ROOT/'data/weight.fits', header=True)
    wcs = WCS(header).celestial
    masked = np.zeros(science.shape, bool)
    usable = np.ma.filled(cat['mask_as_star'], False) & (cat['phot_g_mean_mag'] < g_max)
    for row in cat[usable]:
        x, y = wcs.world_to_pixel_values(row['ra'], row['dec'])
        if np.isfinite([x,y]).all():
            paint_star(masked, x, y, row['phot_g_mean_mag'], params)
    out = ROOT/'gaia_mask/output'
    out.mkdir(exist_ok=True)
    science[masked & np.isfinite(science)] = 0
    weight[(science == 0) | ~np.isfinite(science)] = 0
    fits.writeto(out/'gaia_mask.fits', masked.astype('u1'), header, overwrite=True)
    fits.writeto(out/'masked_vis.fits', science, header, overwrite=True)
    fits.writeto(out/'masked_weight.fits', weight, wh, overwrite=True)
    print(f'Gaia mask covers {masked.sum():,}/{masked.size:,} pixels.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'gaia_mask/vis.json')
    make_mask(parser.parse_args().config)
