"""Reproduce the bundled VIS cutout, local Gaia catalogue and tile detections."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
DATA = ROOT / 'data'
X0, Y0, SIDE = 31109, 20554, 5000
SOURCE_DIR = PROJECT / 'data/ERO-Perseus'
DETECTION = PROJECT / 'galfitx_sex/perseus_galfitx_detection/SEx'


def prepare():
    region = np.s_[Y0:Y0+SIDE, X0:X0+SIDE]
    inputs = {'vis': SOURCE_DIR / 'Euclid-VIS-ERO-Perseus-LSB.DR3.fits',
              'weight': SOURCE_DIR / 'Euclid-VIS-ERO-Perseus-Flattened.DR3.weight.fits',
              'segmentation': DETECTION / 'HDR_outseg.fits'}
    for name, path in inputs.items():
        with fits.open(path) as h:
            hdr = h[0].header.copy()
            if 'CRPIX1' in hdr:
                hdr['CRPIX1'] -= X0
                hdr['CRPIX2'] -= Y0
            hdr['CROPX0'], hdr['CROPY0'] = X0, Y0
            fits.writeto(DATA / f'{name}.fits', h[0].data[region], hdr, overwrite=True)
    w = WCS(fits.getheader(DATA / 'vis.fits')).celestial
    mid = (SIDE - 1) / 2
    center = w.pixel_to_world(mid, mid)
    low, high = -0.5, SIDE - 0.5
    corners = w.pixel_to_world([low, high, low, high], [low, low, high, high])
    cone = center.separation(corners).max()*1.05 + 2*u.arcmin
    g = Table.read(PROJECT/'data/gaia/gaia_dr3_sources.fits')
    g[center.separation(SkyCoord(g['ra'], g['dec'], unit='deg')) <= cone].write(DATA/'gaia_dr3_sources.fits', overwrite=True)
    cols = ['label','xcentroid','ycentroid','ra','dec','mag_auto','class_star','combined_flags','elongation',
            'semimajor_sigma','semiminor_sigma','segment_flux','segment_fluxerr','flux_radius']
    chunks = []
    for part in pd.read_csv(DETECTION/'HDR_out.cat', sep=r'\s+', usecols=cols, chunksize=50000):
        part = part.loc[part.xcentroid.between(X0,X0+SIDE,inclusive='left') &
                        part.ycentroid.between(Y0,Y0+SIDE,inclusive='left')].copy()
        part['xcentroid'] -= X0
        part['ycentroid'] -= Y0
        chunks.append(part)
    local = pd.concat(chunks)
    local.to_csv(DATA/'detections.csv', index=False)
    config_path = ROOT/'gaia_mask/vis.json'
    config_source = config_path if config_path.is_file() else PROJECT/'data/mask/vis.json'
    cfg = json.loads(config_source.read_text())
    cfg.update(center_x=mid, center_y=mid)
    config_path.write_text(json.dumps(cfg,indent=2)+'\n')


if __name__ == '__main__':
    prepare()
