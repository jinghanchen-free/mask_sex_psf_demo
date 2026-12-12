"""Download Gaia DR3 sources plus DSC star/galaxy/quasar classification."""

from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FITS = ROOT / 'data/vis.fits'
DEFAULT_OUTDIR = ROOT / 'data'
GAIA_TABLE_NAME = "gaiadr3.gaia_source"
DSC_TABLE_NAME = "gaiadr3.astrophysical_parameters"
GAIA_SOURCE_COLUMNS = [
    "source_id", "ra", "dec", "ref_epoch", "ra_error", "dec_error",
    "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp",
    "phot_g_mean_flux_over_error", "parallax", "parallax_error",
    "pmra", "pmdec", "pmra_error", "pmdec_error", "ruwe",
    "astrometric_params_solved", "in_qso_candidates", "in_galaxy_candidates",
]
DSC_PROBABILITY_COLUMNS = [
    "classprob_dsc_combmod_star",
    "classprob_dsc_combmod_whitedwarf",
    "classprob_dsc_combmod_binarystar",
    "classprob_dsc_combmod_galaxy",
    "classprob_dsc_combmod_quasar",
]
DOWNLOAD_COLUMNS = GAIA_SOURCE_COLUMNS + DSC_PROBABILITY_COLUMNS
DSC_LABELS = ("star", "white_dwarf", "binary_star", "galaxy", "quasar")
STELLAR_DSC_LABELS = ("star", "white_dwarf", "binary_star")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="读取 FITS WCS，下载对应天区的 Gaia DR3 数据及 DSC 天体分类。"
    )
    parser.add_argument("--fits", default=DEFAULT_FITS, help="参考二维 science FITS 路径")
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, help="输出目录；同名文件会被替换")
    parser.add_argument("--hdu", default=None, help="HDU 编号或扩展名；默认自动识别")
    parser.add_argument("--g-max", type=float, default=None, help="可选 G 星等上限；默认不限制")
    parser.add_argument("--margin-arcmin", type=float, default=2.0, help="额外天空边界，角分；默认 2")
    parser.add_argument("--radius-scale", type=float, default=1.05, help="边界半径扩展倍率；默认 1.05")
    parser.add_argument("--edge-samples", type=int, default=128, help="每条边采样点数；默认 128")
    args = parser.parse_args(argv)
    return args


def load_dependencies():
    global np, fits, WCS, u, Gaia, TapPlus
    try:
        import numpy as np
        from astropy.io import fits
        from astropy.wcs import WCS
        import astropy.units as u
        from astroquery.gaia import Gaia
        from astroquery.utils.tap.core import TapPlus
    except ImportError as exc:
        raise RuntimeError(
            "缺少依赖，请在当前环境运行：python -m pip install numpy astropy astroquery"
        ) from exc


def read_image_geometry(path, requested_hdu=None):
    failures = []
    with fits.open(path, memmap=True) as hdul:
        hdul.info()
        candidates = [hdul.index_of(requested_hdu)] if requested_hdu is not None else range(len(hdul))
        for index in candidates:
            hdu = hdul[index]
            header = hdu.header.copy()
            if int(header.get("NAXIS", 0)) != 2:
                failures.append(f"HDU {index}: 不是二维图像")
                continue
            nx = int(header.get("NAXIS1", 0))
            ny = int(header.get("NAXIS2", 0))
            if nx < 1 or ny < 1 or isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
                failures.append(f"HDU {index}: 不是有效图像")
                continue
            try:
                w = WCS(header, fobj=hdul).celestial
                if not w.has_celestial or w.pixel_n_dim != 2:
                    raise ValueError("没有二维天球 WCS")
                center = w.pixel_to_world((nx-1)/2, (ny-1)/2).icrs
                if not np.all(np.isfinite([center.ra.deg, center.dec.deg])):
                    raise ValueError("中心坐标不是有限数")
                return {"hdu": index, "name": hdu.name, "header": header,
                        "wcs": w, "nx": nx, "ny": ny, "center": center}
            except Exception as exc:
                failures.append(f"HDU {index}: {exc}")
    raise ValueError("未找到二维 science image 的有效 WCS。\n" + "\n".join(failures))


def sample_boundary(nx, ny, n=128):
    xs = np.linspace(-0.5, nx-0.5, int(n))
    ys = np.linspace(-0.5, ny-0.5, int(n))
    return np.concatenate([
        np.column_stack([xs, np.full_like(xs, -0.5)]),
        np.column_stack([np.full_like(ys, nx-0.5), ys]),
        np.column_stack([xs[::-1], np.full_like(xs, ny-0.5)]),
        np.column_stack([np.full_like(ys, -0.5), ys[::-1]]),
    ])


def float_values(column):
    # 先转为浮点 masked array，再填 NaN，兼容缺失值和整数列。
    return np.asarray(np.ma.asarray(column, dtype=float).filled(np.nan), dtype=float)


def bool_values(column):
    return np.asarray(np.ma.asarray(column, dtype=bool).filled(False), dtype=bool)


def add_source_classification(table):
    """Add a conservative Gaia DR3 class and the mask eligibility flag."""
    probabilities = np.column_stack(
        [float_values(table[name]) for name in DSC_PROBABILITY_COLUMNS]
    )
    finite = np.isfinite(probabilities)
    scores = np.where(finite, probabilities, -np.inf)
    has_dsc = np.any(finite, axis=1)
    labels = np.full(len(table), "unknown", dtype="U16")
    dsc_labels = np.asarray(DSC_LABELS, dtype="U16")
    if np.any(has_dsc):
        labels[has_dsc] = dsc_labels[np.argmax(scores[has_dsc], axis=1)]

    # Published candidate-table membership takes precedence over DSC scores.
    # A source present in both candidate tables is treated as a galaxy, which
    # is the safer choice for the purpose of protecting extended sources.
    in_qso = bool_values(table["in_qso_candidates"])
    in_galaxy = bool_values(table["in_galaxy_candidates"])
    labels[in_qso] = "quasar"
    labels[in_galaxy] = "galaxy"

    mask_as_star = np.isin(labels, STELLAR_DSC_LABELS)
    table["dsc_class"] = labels
    table["mask_as_star"] = mask_as_star
    return table


def validate_catalog(table, expected_rows=None):
    missing = set(DOWNLOAD_COLUMNS) - set(table.colnames)
    if missing:
        raise ValueError(f"缺少所需 Gaia 字段：{sorted(missing)}")
    if expected_rows is not None and len(table) != int(expected_rows):
        raise ValueError(f"下载行数 {len(table)} 与记录/服务器数量 {expected_rows} 不一致")
    ids = table["source_id"]
    if np.asarray(ids).dtype.kind not in "iu":
        raise ValueError("source_id 必须保持整数类型，不能转为 float")
    if np.any(np.ma.getmaskarray(ids)) or len(np.unique(np.asarray(ids))) != len(table):
        raise ValueError("source_id 存在缺失或重复，请检查返回结果")
    ra, dec = float_values(table["ra"]), float_values(table["dec"])
    if not np.all(np.isfinite(ra) & np.isfinite(dec) & (ra >= 0) & (ra < 360) & (np.abs(dec) <= 90)):
        raise ValueError("Gaia RA/Dec 包含无效值")


def atomic_table_write(table, path, fmt):
    temp = path.with_name(path.name + ".tmp")
    try:
        table.write(temp, format=fmt, overwrite=True)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def main(argv=None):
    args = parse_args(argv)
    path = Path(args.fits).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"参考 FITS 不存在：{path}；请用 --fits 指定真实路径。")
    load_dependencies()
    if not np.isfinite(args.radius_scale) or args.radius_scale < 1:
        raise ValueError("--radius-scale 必须为有限数且 >= 1")
    if not np.isfinite(args.margin_arcmin) or args.margin_arcmin < 0:
        raise ValueError("--margin-arcmin 必须为有限非负数")
    if args.edge_samples < 4:
        raise ValueError("--edge-samples 至少为 4")
    if args.g_max is not None and not np.isfinite(args.g_max):
        raise ValueError("--g-max 必须是有限星等")
    requested_hdu = args.hdu
    if requested_hdu is not None:
        try:
            requested_hdu = int(requested_hdu)
        except ValueError:
            pass
    geometry = read_image_geometry(path, requested_hdu)
    w = geometry["wcs"]
    center = geometry["center"]
    xy = sample_boundary(geometry["nx"], geometry["ny"], args.edge_samples)
    boundary = w.pixel_to_world(xy[:, 0], xy[:, 1]).icrs
    separations = center.separation(boundary).to_value(u.deg)
    if not np.all(np.isfinite(separations)):
        raise ValueError("图像边界 WCS 包含无效坐标，请检查 HDU 与 WCS")
    base_radius = float(np.max(separations))
    radius = base_radius * args.radius_scale + args.margin_arcmin / 60.0
    if not 0 < radius < 180:
        raise ValueError(f"查询半径不合法：{radius} 度")
    if radius > 5:
        warnings.warn("查询半径超过 5 度；不限星等时数据量可能很大，可考虑分区下载。")
    where = (
        "1 = CONTAINS(POINT('ICRS', gs.ra, gs.dec), "
        f"CIRCLE('ICRS', {center.ra.deg:.12f}, {center.dec.deg:.12f}, {radius:.12f}))"
    )
    if args.g_max is not None:
        where += f"\nAND gs.phot_g_mean_mag < {args.g_max:.6f}"
    select_columns = (
        [f"gs.{name}" for name in GAIA_SOURCE_COLUMNS]
        + [f"ap.{name}" for name in DSC_PROBABILITY_COLUMNS]
    )
    query = (
        "SELECT\n    " + ",\n    ".join(select_columns)
        + f"\nFROM {GAIA_TABLE_NAME} AS gs"
        + f"\nLEFT OUTER JOIN {DSC_TABLE_NAME} AS ap"
        + "\nON gs.source_id = ap.source_id"
        + f"\nWHERE {where}"
    )
    count_query = (
        f"SELECT COUNT(*) AS n_sources FROM {GAIA_TABLE_NAME} AS gs WHERE {where}"
    )
    print(f"参考图像：{path}", flush=True)
    print(f"HDU：{geometry['hdu']} ({geometry['name']})；尺寸：{geometry['nx']} × {geometry['ny']}", flush=True)
    print(f"中心：RA={center.ra.deg:.8f}°, Dec={center.dec.deg:.8f}°；查询半径={radius:.8f}°", flush=True)
    print("正在核对服务器源数……", flush=True)
    try:
        count_result = Gaia.launch_job_async(count_query, dump_to_file=False).get_results()
        expected = int(count_result[0][count_result.colnames[0]])
        # Gaia Archive 3.15 currently defaults raw TAP jobs to MAXREC=50000.
        # Gaia.launch_job_async() in astroquery 0.4.11 does not expose maxrec,
        # so call its TapPlus parent explicitly and request enough rows. The
        # extra row lets validation also catch an unexpected one-to-many join.
        requested_maxrec = expected + 1
        print(
            f"服务器记录 {expected} 个源；正在下载 Gaia DR3 "
            f"（TAP MAXREC={requested_maxrec}）……",
            flush=True,
        )
        job = TapPlus.launch_job_async(
            Gaia,
            query=query,
            output_format="votable_gzip",
            dump_to_file=False,
            maxrec=requested_maxrec,
            format_with_results_compressed=("votable_gzip",),
        )
        table = job.get_results()
        validate_catalog(table, expected)
        add_source_classification(table)
    except Exception as exc:
        raise RuntimeError(
            "Gaia 下载或完整性核对失败，本次结果未写入输出文件。"
            "请检查网络、服务器维护状态或原始错误，再重新运行。"
        ) from exc
    g = float_values(table["phot_g_mean_mag"])
    order = np.argsort(np.where(np.isfinite(g), g, np.inf), kind="stable")
    table = table[order]
    outdir.mkdir(parents=True, exist_ok=True)
    fits_path = outdir / "gaia_dr3_sources.fits"
    csv_path = outdir / "gaia_dr3_sources.csv"
    query_path = outdir / "gaia_query.adql"
    metadata_path = outdir / "gaia_download_metadata.json"
    atomic_table_write(table, fits_path, "fits")
    csv_table = table.copy()
    csv_table.replace_column("source_id", np.asarray([str(int(v)) for v in table["source_id"]]))
    atomic_table_write(csv_table, csv_path, "ascii.csv")
    query_path.write_text(query + "\n", encoding="utf-8")
    metadata = {
        "tables": [GAIA_TABLE_NAME, DSC_TABLE_NAME],
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "fits_path": str(path), "hdu": geometry["hdu"],
        "shape_yx": [geometry["ny"], geometry["nx"]],
        "center_ra_deg": float(center.ra.deg), "center_dec_deg": float(center.dec.deg),
        "base_radius_deg": base_radius, "radius_deg": radius,
        "radius_scale": args.radius_scale, "extra_margin_arcmin": args.margin_arcmin,
        "edge_samples": args.edge_samples, "g_mag_max": args.g_max,
        "n_downloaded": len(table), "server_count": expected, "server_count_verified": True,
        "tap_maxrec": requested_maxrec,
        "classification_rule": (
            "Exclude Gaia DR3 galaxy/QSO candidates; mask only sources whose highest "
            "finite DSC combmod probability is star, white_dwarf, or binary_star. "
            "Unclassified sources are not masked."
        ),
        "classification_counts": {
            label: int(np.count_nonzero(np.asarray(table["dsc_class"]) == label))
            for label in (*DSC_LABELS, "unknown")
        },
        "n_mask_as_star": int(np.count_nonzero(bool_values(table["mask_as_star"]))),
        "query": query, "count_query": count_query,
        "position_epoch": "Gaia ref_epoch; proper motion not propagated",
    }
    temp = metadata_path.with_name(metadata_path.name + ".tmp")
    temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(metadata_path)
    print(f"下载完成：{len(table)} 个 Gaia 源（服务器数量核对通过）", flush=True)
    if len(table) == 0:
        print("查询结果为空，请核对图像天区/WCS及星等条件。", flush=True)
    for item in [fits_path, csv_path, query_path, metadata_path]:
        print(item, flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已中止下载。", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        cause = exc.__cause__
        if cause is not None:
            print(f"原始错误：{type(cause).__name__}: {cause}", file=sys.stderr)
        sys.exit(1)
