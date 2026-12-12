#!/usr/bin/env python3
"""Run GalfitX cold/hot HDR detection on the demo tile or the full Perseus field."""
import argparse
import os
os.environ.setdefault("MPLBACKEND", "Agg")
import atexit
from datetime import datetime
import faulthandler
import subprocess
import time

faulthandler.enable(all_threads=True)
RUN_PID = os.getpid()
RUN_START = time.monotonic()
STEP_NAME = None
STEP_START = RUN_START


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def progress(message):
    print(f"[RUN {timestamp()} pid={RUN_PID}] {message}", flush=True)


def step(name):
    """Close the previous step and start a timed one."""
    global STEP_NAME, STEP_START
    now = time.monotonic()
    if STEP_NAME is not None:
        progress(f"END {STEP_NAME}; elapsed={now - STEP_START:.1f}s")
    STEP_NAME = name
    STEP_START = now
    if name is not None:
        progress(f"START {name}; total_elapsed={now - RUN_START:.1f}s")


def report_exit():
    if STEP_NAME is not None:
        progress(f"EXIT during {STEP_NAME}; step_elapsed={time.monotonic() - STEP_START:.1f}s")
    progress(f"Process exiting; total_elapsed={time.monotonic() - RUN_START:.1f}s")


atexit.register(report_exit)


def start_process_monitor():
    """Log ps output once a minute, including while a C/Numba call is busy."""
    if args.preflight:
        return
    monitor_code = """
import datetime
import subprocess
import sys
import time

pid = sys.argv[1]
while True:
    result = subprocess.run(
        ['ps', '-p', pid, '-o', 'pid=,stat=,etime=,time=,%cpu=,rss=,args='],
        capture_output=True, text=True,
    )
    stamp = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    if result.returncode or not result.stdout.strip():
        print(f'[PROCESS {stamp}] pid={pid} exited', flush=True)
        break
    print(f'[PROCESS {stamp}] {result.stdout.strip()}', flush=True)
    time.sleep(60)
"""
    monitor = subprocess.Popen(
        [sys.executable, "-u", "-c", monitor_code, str(RUN_PID)],
        stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=sys.stderr,
        start_new_session=True,
    )
    progress(f"Process monitor started: monitor_pid={monitor.pid}; interval=60s")

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.io import fits, ascii
from astropy.table import Table
from astropy.wcs import WCS
display = print  # Headless replacement for notebook display.

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--full-field", action="store_true",
                    help="Use the full Perseus mosaics, match bright/dwarf galaxies, and cut VIS/Y/J/H stamps.")
parser.add_argument("--preflight", action="store_true", help="Check input files and WCS, then exit.")
args = parser.parse_args()

progress(f"Started: ppid={os.getppid()}; python={sys.executable}; cwd={os.getcwd()}")
start_process_monitor()
step("初始化与输入检查")

DEMO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PERSEUS_DATA_DIR", DEMO.parent / "data")).expanduser()
MASKED = DATA / "mask"
RUN = DEMO / "sex/output" / ("full_field" if args.full_field else "tile")
SEX_DIR = RUN / "SEx"
STAMP_FILE = RUN / "matched_stamps.txt"
SCI_CUTOUT_DIR = RUN / "matched_cutouts" / "science"
WEIGHT_CUTOUT_DIR = RUN / "matched_cutouts" / "weight"

GALFITX_ROOT = Path(os.environ.get("GALFITX_ROOT", Path.home() / "ruanjian/GalfitX-main")).expanduser()
KERNEL_FILE = DEMO / "psf/config" / "gauss_4.0_7x7.conv"
NNW_FILE = DEMO / "psf/config" / "default.nnw"

VIS_IMAGE = MASKED / "masked_Euclid-VIS-ERO-Perseus-LSB.DR3.fits"
VIS_WEIGHT = MASKED / "masked_Euclid-VIS-ERO-Perseus-Flattened.DR3.weight.fits"
TARGETS = {
    "bright": DATA / "bright(1).fits",
    "dwarf": DATA / "dwarf(1).fits",
}

BANDS = [
    {"label": "VIS", "science": VIS_IMAGE, "weight": VIS_WEIGHT, "pixel_scale": 0.1},
    {"label": "Y", "science": MASKED / "masked_Euclid-NISP-Y-ERO-Perseus-LSB.DR3.fits",
     "weight": MASKED / "masked_Euclid-NISP-Y-ERO-Perseus-Flattened.DR3.weight.fits", "pixel_scale": 0.3},
    {"label": "J", "science": MASKED / "masked_Euclid-NISP-J-ERO-Perseus-LSB.DR3.fits",
     "weight": MASKED / "masked_Euclid-NISP-J-ERO-Perseus-Flattened.DR3.weight.fits", "pixel_scale": 0.3},
    {"label": "H", "science": MASKED / "masked_Euclid-NISP-H-ERO-Perseus-LSB.DR3.fits",
     "weight": MASKED / "masked_Euclid-NISP-H-ERO-Perseus-Flattened.DR3.weight.fits", "pixel_scale": 0.3},
]

if not args.full_field:
    VIS_IMAGE = DEMO / "gaia_mask/output/masked_vis.fits"
    VIS_WEIGHT = DEMO / "gaia_mask/output/masked_weight.fits"
    TARGETS = {}
    BANDS = [{"label": "VIS", "science": VIS_IMAGE, "weight": VIS_WEIGHT, "pixel_scale": 0.1}]

for path in [VIS_IMAGE, VIS_WEIGHT, KERNEL_FILE, NNW_FILE, GALFITX_ROOT / "galfitx", *TARGETS.values()]:
    assert path.exists(), f"Input not found: {path}"
for band in BANDS:
    assert band["science"].exists(), f"Missing {band['label']} science image: {band['science']}"
    assert band["weight"].exists(), f"Missing {band['label']} weight image: {band['weight']}"

# GalfitX imports every subpackage at package initialization, including PSF
# modules requiring psfr. This run uses only source_detection/postage_stamp.
import types
package = types.ModuleType("galfitx")
package.__path__ = [str(GALFITX_ROOT / "galfitx")]
sys.modules["galfitx"] = package
import galfitx.source_detection as detection_module
from galfitx.source_detection import SExtractor_HDR
from galfitx.postage_stamp import create_stamp_file, cut_stamps

# SExtractor_HDR performs cold, hot, and HDR in one call. Instrument its
# internal calls so the log identifies which pass is consuming time.
_original_sextractor = detection_module.SExtractor
_original_sexcomb = detection_module.sexcomb
_pass_count = 0


def timed_sextractor(*args, **kwargs):
    global _pass_count
    _pass_count += 1
    name = {1: "1/4 Cold 检测", 2: "1/4 Hot 检测"}.get(_pass_count, f"1/4 检测 pass {_pass_count}")
    step(name)
    if _pass_count == 2:
        kwargs["memory_pixstack"] = 10_000_000
        progress("Hot MEMORY_PIXSTACK=10000000; NUMBA_BOUNDSCHECK=" + os.environ.get("NUMBA_BOUNDSCHECK", "unset"))
    return _original_sextractor(*args, **kwargs)


def timed_sexcomb(*args, **kwargs):
    step("1/4 HDR 合并")
    return _original_sexcomb(*args, **kwargs)


detection_module.SExtractor = timed_sextractor
detection_module.sexcomb = timed_sexcomb

print("GalfitX:", GALFITX_ROOT)
print("Run output:", RUN)
print("Cluster redshift assumption:", 0.017)


# %% [code] cell 3
# Confirm that the full VIS image and weight map have matching dimensions and valid celestial WCS.
image_header = fits.getheader(VIS_IMAGE)
weight_header = fits.getheader(VIS_WEIGHT)
image_shape = fits.getdata(VIS_IMAGE, memmap=True).shape
weight_shape = fits.getdata(VIS_WEIGHT, memmap=True).shape
assert image_shape == weight_shape, (image_shape, weight_shape)
assert WCS(image_header).has_celestial
print("VIS image shape (y, x):", image_shape)
print("VIS weight shape (y, x):", weight_shape)
print("VIS WCS center:", WCS(image_header).celestial.pixel_to_world((image_shape[1]-1)/2, (image_shape[0]-1)/2))

for band in BANDS:
    sci_shape = fits.getdata(band["science"], memmap=True).shape
    wht_shape = fits.getdata(band["weight"], memmap=True).shape
    assert sci_shape == wht_shape, f"{band['label']} science/weight shapes differ: {sci_shape}, {wht_shape}"
    assert WCS(fits.getheader(band["science"])).has_celestial
    print(f"{band['label']}: image={sci_shape}, weight={wht_shape}, pixel scale={band['pixel_scale']} arcsec/pixel")

CLUSTER_REDSHIFT = 0.017
MATCH_RADII_ARCSEC = {"bright": 2.0, "dwarf": 3.0}

def numeric_column(table, name):
    values = np.ma.asarray(table[name])
    return np.asarray(np.ma.filled(values, np.nan), dtype=float)

def string_values(column):
    result = []
    for value in column:
        if isinstance(value, (bytes, np.bytes_)):
            result.append(value.decode("utf-8", "replace").strip())
        else:
            result.append(str(value).strip())
    return result

def read_target_catalog(path, kind, ra_col, dec_col, id_col, mag_col, radius, re_col, q_col, pa_col, pa_to_deg):
    table = Table.read(path)
    return pd.DataFrame({
        "catalog": kind,
        "catalog_row": np.arange(len(table), dtype=int),
        "source_id": [f"{kind}:{item}" for item in string_values(table[id_col])],
        "ra": numeric_column(table, ra_col),
        "dec": numeric_column(table, dec_col),
        "paper_mag_ie": numeric_column(table, mag_col),
        "catalog_re_arcsec": numeric_column(table, re_col),
        "catalog_axis_ratio": numeric_column(table, q_col),
        "catalog_pa_deg": numeric_column(table, pa_col) * pa_to_deg,
        "match_radius_arcsec": float(radius),
        "z_cluster_assumed": CLUSTER_REDSHIFT,
    })

if args.full_field:
    bright = read_target_catalog(TARGETS["bright"], "bright", "_RAJ2000_1", "_DEJ2000_1",
                                "ID_1", "IEmag_1", MATCH_RADII_ARCSEC["bright"],
                                "Rearcsec", "b/a", "PA", 1.0)
    dwarf = read_target_catalog(TARGETS["dwarf"], "dwarf", "_RAJ2000", "_DEJ2000",
                                "ID_1", "IEmag", MATCH_RADII_ARCSEC["dwarf"],
                                "Re", "AR", "PA", 180.0 / np.pi)
    targets = pd.concat([bright, dwarf], ignore_index=True)


# %% [markdown]
# ## 2. GalfitX 完整源探测、星表匹配和裁切
#
# 完整执行 cold/hot/HDR 探测、与 bright/dwarf 星表匹配，并裁切匹配源的四波段 science 与 weight 图。下面整段放在同一个代码单元中。

# %% [code] cell 5
if args.preflight:
    print("PREFLIGHT OK")
    step(None)
    raise SystemExit(0)

SEX_DIR.mkdir(parents=True, exist_ok=True)
if args.full_field:
    for directory in (SCI_CUTOUT_DIR, WEIGHT_CUTOUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)

kernel = np.loadtxt(KERNEL_FILE, skiprows=1)

# Parameter values copied from 01_prepare_before_fitting_new.py.
detection_parameters = {
    "detect_minarea": (10, 7),
    "detect_thresh": (3, 1.5),
    "deblend": (True, True),
    "deblend_nthresh": (32, 64),
    "deblend_mincont": (0.01, 0.001),
    "clean": (True, True),
    "back_type": (True, True),
    "back_value": (0.0, 0.0),
    "back_size": (64, 32),
    "back_filtersize": (3, 3),
    "weight_type": "MAP_WEIGHT",
    "scale_factor": 1.1,
    "pixel_scale": 0.1,
    "nnw_sex": str(NNW_FILE),
    "fwhm_arcsec": 0.16,
    "mag_zeropoint": 30.132,
}

print("[1/4] Running full cold + hot + HDR source detection on VIS...")
step("1/4 探测准备")
outtab, outsegm = SExtractor_HDR(
    str(VIS_IMAGE),
    kernel=(kernel, kernel),
    path=str(SEX_DIR),
    segmap_name=("cold_seg.fits", "hot_seg.fits", "HDR_outseg.fits"),
    catalog_name=("cold.cat", "hot.cat", "HDR_out.cat"),
    weight_name=str(VIS_WEIGHT),
    verbose=True,
    **detection_parameters,
)
step("1/4 保存探测结果")

catalog_path = SEX_DIR / "HDR_out.cat"
segmentation_paths = [SEX_DIR / name for name in ("cold_seg.fits", "hot_seg.fits", "HDR_outseg.fits")]
assert catalog_path.exists()
assert all(path.exists() for path in segmentation_paths)

# Save a FITS-table copy for convenient downstream inspection.
Table(outtab).write(RUN / "galfitx_VIS_detections.fits", overwrite=True)
print(f"HDR detections: {len(outtab)}")
print("Cold/hot/combined segmentation files:", *segmentation_paths, sep="\n  ")
display(outtab[:5])


if not args.full_field:
    step(None)
    progress(f"Tile HDR detection complete: {catalog_path}")
    raise SystemExit(0)

print("[2/4] Matching the HDR catalog to bright/dwarf targets...")
step("2/4 星表匹配")

# Read the exact HDR catalog written by GalfitX; row indices here are the
# indices consumed by create_stamp_file/cut_stamps, while label is the stable ID.
gx_table = ascii.read(catalog_path)
gx = {name: numeric_column(gx_table, name) for name in ("ra", "dec", "mag_auto", "flux_radius", "ellipticity", "orientation")}
gx["label"] = np.asarray(gx_table["label"], dtype=np.int64)

# Mark targets outside this cropped VIS image before searching for detections.
image_wcs = WCS(image_header).celestial
nx, ny = int(image_header["NAXIS1"]), int(image_header["NAXIS2"])
targets["vis_x"] = np.nan
targets["vis_y"] = np.nan
targets["match_status"] = "bad_coordinate"
targets["gx_row"] = -1
targets["gx_label"] = -1
targets["separation_arcsec"] = np.nan
targets["n_candidates"] = 0
targets["gx_ra"] = np.nan
targets["gx_dec"] = np.nan
targets["galfitx_mag_auto"] = np.nan
targets["galfitx_flux_radius_pix"] = np.nan
targets["galfitx_re_arcsec"] = np.nan

ra = targets["ra"].to_numpy(float)
dec = targets["dec"].to_numpy(float)
valid_coord = np.isfinite(ra) & np.isfinite(dec) & (dec >= -90) & (dec <= 90)
valid_target_rows = np.flatnonzero(valid_coord)
x, y = image_wcs.world_to_pixel_values(ra[valid_target_rows], dec[valid_target_rows])
targets.loc[valid_target_rows, "vis_x"] = x
targets.loc[valid_target_rows, "vis_y"] = y
in_frame = (np.isfinite(x) & np.isfinite(y) & (x >= -0.5) & (x < nx - 0.5)
            & (y >= -0.5) & (y < ny - 0.5))
targets.loc[valid_target_rows, "match_status"] = np.where(in_frame, "no_detection", "outside_image")
eligible_rows = valid_target_rows[in_frame]
targets["inside_vis_cutout"] = False
targets.loc[eligible_rows, "inside_vis_cutout"] = True
valid_gx = np.flatnonzero(np.isfinite(gx["ra"]) & np.isfinite(gx["dec"])
                          & (gx["dec"] >= -90) & (gx["dec"] <= 90))

if len(eligible_rows) and len(valid_gx):
    target_sky = SkyCoord(ra=ra[eligible_rows] * u.deg, dec=dec[eligible_rows] * u.deg)
    gx_sky = SkyCoord(ra=gx["ra"][valid_gx] * u.deg, dec=gx["dec"][valid_gx] * u.deg)
    ti, gi, separation, _ = search_around_sky(target_sky, gx_sky, 3.0 * u.arcsec)
    radii = targets["match_radius_arcsec"].to_numpy(float)
    candidate_pairs = []
    for local_t, local_g, sep_arcsec in zip(ti, gi, separation.arcsec):
        target_row = int(eligible_rows[local_t])
        gx_row = int(valid_gx[local_g])
        distance = float(sep_arcsec)
        if distance <= radii[target_row]:
            targets.loc[target_row, "n_candidates"] += 1
            candidate_pairs.append((distance, target_row, gx_row))

    # Greedy global one-to-one assignment, closest pair first.
    used_targets, used_detections = set(), set()
    for distance, target_row, gx_row in sorted(candidate_pairs):
        if target_row in used_targets or gx_row in used_detections:
            continue
        used_targets.add(target_row)
        used_detections.add(gx_row)
        targets.loc[target_row, "match_status"] = "matched"
        targets.loc[target_row, "gx_row"] = gx_row
        targets.loc[target_row, "gx_label"] = int(gx["label"][gx_row])
        targets.loc[target_row, "separation_arcsec"] = distance
        targets.loc[target_row, "gx_ra"] = gx["ra"][gx_row]
        targets.loc[target_row, "gx_dec"] = gx["dec"][gx_row]
        targets.loc[target_row, "galfitx_mag_auto"] = gx["mag_auto"][gx_row]
        targets.loc[target_row, "galfitx_flux_radius_pix"] = gx["flux_radius"][gx_row]
        targets.loc[target_row, "galfitx_re_arcsec"] = gx["flux_radius"][gx_row] * 0.1

    shared = targets["match_status"].eq("no_detection") & targets["n_candidates"].gt(0)
    targets.loc[shared, "match_status"] = "shared_detection"

match_table_path = RUN / "bright_dwarf_galfitx_match.csv"
targets.to_csv(match_table_path, index=False, encoding="utf-8-sig")
matched = targets["match_status"].eq("matched")
print(pd.crosstab(targets["catalog"], targets["match_status"]))
print(f"Matched targets: {int(matched.sum())} / {len(targets)}")
print(f"Assumed Perseus cluster redshift: z={CLUSTER_REDSHIFT}")
display(targets.loc[matched].head())


print("[3/4] Creating four-band science and weight cutouts...")
step("3/4 准备切图")

matched_indices = sorted(set(targets.loc[matched, "gx_row"].astype(int).tolist()))
matched_labels = sorted(set(targets.loc[matched, "gx_label"].astype(int).tolist()))
assert len(matched_indices) == len(matched_labels)

create_stamp_file(
    str(VIS_IMAGE),
    str(catalog_path),
    sizefac=2.5,
    outfile=str(STAMP_FILE),
    pixel_scale=0.1,
)

# The weight map is also cut with GalfitX's WCS-aware cut_stamps routine.
# Rename its generic *_sci.fits product suffix to *_weight.fits for clarity.
for band in BANDS:
    label = band["label"]
    ps = band["pixel_scale"]
    step(f"3/4 {label} science 切图")
    cut_stamps(
        str(band["science"]), str(SCI_CUTOUT_DIR), label=label,
        stampfile=str(STAMP_FILE), ps=ps, cut_indices=matched_indices,
    )
    step(f"3/4 {label} weight 切图")
    cut_stamps(
        str(band["weight"]), str(WEIGHT_CUTOUT_DIR), label=label,
        stampfile=str(STAMP_FILE), ps=ps, cut_indices=matched_indices,
    )
    for object_label in matched_labels:
        folder = WEIGHT_CUTOUT_DIR / f"obj{object_label}"
        old = folder / f"obj{object_label}_{label}_sci.fits"
        new = folder / f"obj{object_label}_{label}_weight.fits"
        if old.exists():
            old.replace(new)

# Save an explicit mapping from paper-catalog rows to cutout files.
step("3/4 写入切图清单")
manifest_rows = []
for _, row in targets.loc[matched].iterrows():
    object_label = int(row["gx_label"])
    for band in BANDS:
        label = band["label"]
        science_path = SCI_CUTOUT_DIR / f"obj{object_label}" / f"obj{object_label}_{label}_sci.fits"
        weight_path = WEIGHT_CUTOUT_DIR / f"obj{object_label}" / f"obj{object_label}_{label}_weight.fits"
        manifest_rows.append({
            "catalog": row["catalog"],
            "source_id": row["source_id"],
            "catalog_row": int(row["catalog_row"]),
            "z_cluster_assumed": CLUSTER_REDSHIFT,
            "galfitx_row": int(row["gx_row"]),
            "galfitx_label": object_label,
            "separation_arcsec": float(row["separation_arcsec"]),
            "band": label,
            "science_cutout": str(science_path),
            "weight_cutout": str(weight_path),
            "science_exists": science_path.exists(),
            "weight_exists": weight_path.exists(),
        })
manifest = pd.DataFrame(manifest_rows)
manifest_path = RUN / "matched_four_band_cutout_manifest.csv"
manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")

print(f"Matched GalfitX sources selected for cutouts: {len(matched_indices)}")
print(f"Science cutouts: {SCI_CUTOUT_DIR}")
print(f"Weight cutouts: {WEIGHT_CUTOUT_DIR}")
print(f"Manifest: {manifest_path}")
print("Missing files:", int((~manifest["science_exists"]).sum()), "science;",
      int((~manifest["weight_exists"]).sum()), "weight")
display(manifest.head(8))


print("[4/4] Previewing one matched source across all four bands...")
step("4/4 四波段预览图")

# Preview one matched source in all four science bands with RA/Dec axes.
# Set PREVIEW_LABEL to another GalfitX label to inspect a different target.
PREVIEW_LABEL = matched_labels[0] if matched_labels else None
if PREVIEW_LABEL is None:
    print("No catalog matches fell inside this VIS cutout; no cutout preview to display.")
else:
    from astropy.wcs import WCS
    fig = plt.figure(figsize=(13, 3.6), constrained_layout=True)
    for i, band in enumerate(BANDS, start=1):
        image_path = SCI_CUTOUT_DIR / f"obj{PREVIEW_LABEL}" / f"obj{PREVIEW_LABEL}_{band['label']}_sci.fits"
        with fits.open(image_path, memmap=True) as hdul:
            data = np.asarray(hdul[0].data, dtype=float)
            wcs = WCS(hdul[0].header).celestial
        ax = fig.add_subplot(1, 4, i, projection=wcs)
        finite = data[np.isfinite(data)]
        if finite.size:
            vmin, vmax = np.nanpercentile(finite, [5, 99.5])
            ax.imshow(data, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(band["label"])
        ax.coords[0].set_axislabel("RA (deg)" if i == 1 else "")
        ax.coords[1].set_axislabel("Dec (deg)" if i == 1 else "")
    fig.suptitle(f"GalfitX matched source label {PREVIEW_LABEL}")
    fig.savefig(RUN / f"obj{PREVIEW_LABEL}_four_band_preview.png", dpi=180, bbox_inches="tight")
    plt.show()


# %% [markdown]
# ## 3. 绘图
#
# 展示视场内 paper catalog 的星等分布与匹配 GalfitX 源的 MAG_AUTO 数量，并绘制 paper catalog apparent magnitude 对 GalfitX VIS MAG_AUTO 的 1:1 图。


# %% [code] cell 7
step("4/4 星等统计与绘图")
BLUE, PALE_BLUE = "#2166AC", "#9ECAE1"
RED, PALE_RED = "#B2182B", "#F4A6A6"
MAG_EDGES = np.arange(9.0, 29.5, 0.5)

fig, ax = plt.subplots(figsize=(10, 6.5), constrained_layout=True)
counts = {"mag_left": MAG_EDGES[:-1], "mag_right": MAG_EDGES[1:]}
for group, pale, dark in [("bright", PALE_BLUE, BLUE), ("dwarf", PALE_RED, RED)]:
    catalog_mag = targets.loc[targets["catalog"].eq(group) & targets["inside_vis_cutout"], "paper_mag_ie"].to_numpy(float)
    catalog_mag = catalog_mag[np.isfinite(catalog_mag) & (catalog_mag > 0) & (catalog_mag < 90)]
    gx_mag = targets.loc[matched & targets["catalog"].eq(group), "galfitx_mag_auto"].to_numpy(float)
    gx_mag = gx_mag[np.isfinite(gx_mag) & (gx_mag > 0) & (gx_mag < 90)]
    counts[f"paper_catalog_{group}"] = np.histogram(catalog_mag, bins=MAG_EDGES)[0]
    counts[f"galfitx_matched_{group}"] = np.histogram(gx_mag, bins=MAG_EDGES)[0]
    ax.hist(catalog_mag, bins=MAG_EDGES, color=pale, alpha=0.45,
            label=f"Paper catalog — {group} (n={len(catalog_mag)})")
    ax.hist(gx_mag, bins=MAG_EDGES, histtype="step", linewidth=2, color=dark,
            label=f"GalfitX catalog — matched {group} (n={len(gx_mag)})")
ax.set_xlabel(r"Apparent magnitude in $I_E$ (mag)")
ax.set_ylabel("Number of sources per 0.5 mag")
ax.set_title("Perseus paper catalog and matched GalfitX detections in VIS cutout")
ax.grid(axis="y", linestyle=":", alpha=0.45)
ax.legend(framealpha=0.95, fontsize=9)
counts_path = RUN / "galfitx_matched_mag_counts.csv"
pd.DataFrame(counts).to_csv(counts_path, index=False)
fig.savefig(RUN / "galfitx_matched_mag_counts.png", dpi=200, bbox_inches="tight")
plt.show()

valid_mag = (matched & np.isfinite(targets["paper_mag_ie"])
             & np.isfinite(targets["galfitx_mag_auto"])
             & targets["paper_mag_ie"].between(0, 90)
             & targets["galfitx_mag_auto"].between(0, 90))
fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
for group, color in [("bright", BLUE), ("dwarf", RED)]:
    part = targets.loc[valid_mag & targets["catalog"].eq(group)]
    ax.scatter(part["paper_mag_ie"], part["galfitx_mag_auto"], s=25, alpha=0.7,
               color=color, edgecolors="none", rasterized=True,
               label=f"{group.capitalize()} (n={len(part)})")
limits = [9, 29]
ax.plot(limits, limits, "--", color="black", linewidth=1.2, label="1:1")
ax.set_xlim(limits)
ax.set_ylim(limits)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel(r"Paper catalog: apparent magnitude $m_{I_E}$ (mag)")
ax.set_ylabel("GalfitX catalog: VIS MAG_AUTO (mag)")
ax.set_title("Paper catalog vs. GalfitX matched sources")
ax.grid(linestyle=":", alpha=0.45)
ax.legend(title="Catalog", framealpha=0.95)
fig.savefig(RUN / "galfitx_matched_mag_1to1.png", dpi=200, bbox_inches="tight")
plt.show()


# %% [markdown]
# ### Matched-source DS9 regions
#
# Export the matched bright/dwarf paper-catalog sources as unlabeled ellipses. Their centers, effective radii, axis ratios, and position angles come from the paper catalogs, with the same geometry as the catalog region files.


# %% [code] cell 9
step("4/4 DS9 匹配区域")
# Export matched paper-catalog sources as DS9 ellipses without text labels.
# Use the same catalog geometry as data/bright.reg and data/dwarf.reg:
# Re is the semi-major radius, b/a (AR) sets the semi-minor radius, and PA
# is converted to degrees (bright PA is already degrees; dwarf PA is radians).
matched_region_path = SEX_DIR / "matched_bright_dwarf.reg"
region_lines = ["# Region file format: DS9 version 4.1", "fk5"]
region_counts = {"bright": 0, "dwarf": 0}

for catalog_name, color in (("bright", "blue"), ("dwarf", "red")):
    subset = targets.loc[matched & targets["catalog"].eq(catalog_name)]
    for row in subset.itertuples(index=False):
        re_arcsec = float(row.catalog_re_arcsec)
        q = float(row.catalog_axis_ratio)
        pa_deg = float(row.catalog_pa_deg)
        if not (np.isfinite(row.ra) and np.isfinite(row.dec)
                and -90.0 <= row.dec <= 90.0 and np.isfinite(re_arcsec)
                and np.isfinite(q) and np.isfinite(pa_deg)
                and re_arcsec > 0.0 and 0.0 < q <= 1.0):
            continue

        # Catalog PA is used as the DS9 FK5 ellipse angle in degrees.
        # The angle is axial, so values separated by 180 degrees are equivalent.
        angle_ds9 = pa_deg % 180.0
        semi_major_arcsec = re_arcsec
        semi_minor_arcsec = re_arcsec * q
        region_lines.append(
            f"ellipse({row.ra:.8f},{row.dec:.8f},{semi_major_arcsec:.4f}\", "
            f"{semi_minor_arcsec:.4f}\",{angle_ds9:.3f}) # color={color}"
        )
        region_counts[catalog_name] += 1

matched_region_path.write_text("\n".join(region_lines) + "\n", encoding="utf-8")
print(f"Wrote {matched_region_path}")
print("Matched bright ellipses:", region_counts["bright"])
print("Matched dwarf ellipses:", region_counts["dwarf"])
print("Total ellipses:", sum(region_counts.values()))
step(None)
progress("All steps completed")
