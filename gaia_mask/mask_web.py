#!/usr/bin/env python3
"""Local interactive FITS/Gaia viewer for the Perseus LSB images."""

from __future__ import annotations

import argparse
import io
import json
import math
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS


ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGES = {'VIS': ROOT.parent / 'data/vis.fits'}
DEFAULT_CATALOG = ROOT.parent / 'data/gaia_dr3_sources.fits'
MIN_RENDER_WIDTH = 320
MIN_RENDER_HEIGHT = 240
MAX_RENDER_WIDTH = 4096
MAX_RENDER_HEIGHT = 2160


def first_image_hdu(hdul):
    for index, hdu in enumerate(hdul):
        if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
            continue
        if int(hdu.header.get("NAXIS", 0)) == 2:
            ny = int(hdu.header.get("NAXIS2", 0))
            nx = int(hdu.header.get("NAXIS1", 0))
            if nx > 0 and ny > 0:
                return index
    raise ValueError("FITS 中没有二维图像 HDU")


def finite_column(table, name):
    if name not in table.colnames:
        raise ValueError(f"Gaia 星表缺少字段：{name}")
    return np.asarray(np.ma.asarray(table[name], dtype=float).filled(np.nan), dtype=float)


class DataStore:
    def __init__(self):
        self.lock = threading.RLock()
        self.bands = {}
        self.catalog_path = None
        self.catalog = None
        self.gaia_ra = np.array([], dtype=float)
        self.gaia_dec = np.array([], dtype=float)
        self.gaia_mag = np.array([], dtype=float)
        self.gaia_ids = np.array([], dtype=str)
        self.projections = {}

    def close_band(self, band):
        old = self.bands.pop(band, None)
        if old is not None:
            old["hdul"].close()
        self.projections.pop(band, None)

    def load_image(self, band, path):
        band = str(band).strip().upper()
        if not band:
            raise ValueError("波段名不能为空")
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"图像不存在：{path}")
        hdul = fits.open(path, memmap=True)
        try:
            ext = first_image_hdu(hdul)
            hdu = hdul[ext]
            data = hdu.data
            if data is None or data.ndim != 2:
                raise ValueError("所选 HDU 不是二维图像")
            wcs = WCS(hdu.header, fobj=hdul).celestial
            if not wcs.has_celestial:
                raise ValueError("图像没有可用的天球 WCS")
            ny, nx = map(int, data.shape)
            center_ra, center_dec = wcs.pixel_to_world_values((nx - 1) / 2, (ny - 1) / 2)
        except Exception:
            hdul.close()
            raise
        with self.lock:
            self.close_band(band)
            self.bands[band] = {
                "path": path,
                "hdul": hdul,
                "ext": ext,
                "data": data,
                "wcs": wcs,
                "shape": (ny, nx),
                "center_world": (float(center_ra), float(center_dec)),
            }
        return self.band_info(band)

    def load_catalog(self, path):
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Gaia 星表不存在：{path}")
        table = Table.read(path)
        ra = finite_column(table, "ra")
        dec = finite_column(table, "dec")
        mag = finite_column(table, "phot_g_mean_mag")
        if "source_id" not in table.colnames:
            raise ValueError("Gaia 星表缺少字段：source_id")
        if "mask_as_star" not in table.colnames:
            raise ValueError(
                "Gaia 星表缺少字段：mask_as_star；请先用新版 download_gaia.py "
                "下载含 DR3 分类的星表"
            )
        ids = np.asarray([str(int(value)) for value in table["source_id"]], dtype=str)
        mask_as_star = np.asarray(
            np.ma.asarray(table["mask_as_star"], dtype=bool).filled(False), dtype=bool
        )
        valid = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag) & mask_as_star
        order = np.argsort(mag[valid], kind="stable")
        with self.lock:
            self.catalog_path = path
            self.catalog = table
            self.gaia_ra = ra[valid][order]
            self.gaia_dec = dec[valid][order]
            self.gaia_mag = mag[valid][order]
            self.gaia_ids = ids[valid][order]
            self.projections.clear()
        return {
            "path": str(path),
            "count": int(valid.sum()),
            "excluded_nonstellar": int(np.count_nonzero(~mask_as_star)),
        }

    def band_info(self, band):
        item = self.bands[band]
        ny, nx = item["shape"]
        return {
            "band": band,
            "path": str(item["path"]),
            "hdu": int(item["ext"]),
            "width": nx,
            "height": ny,
            "center_x": (nx - 1) / 2,
            "center_y": (ny - 1) / 2,
            "center_ra": item["center_world"][0],
            "center_dec": item["center_world"][1],
        }

    def state(self):
        with self.lock:
            bands = {name: self.band_info(name) for name in sorted(self.bands)}
            return {
                "bands": bands,
                "catalog": None if self.catalog_path is None else {
                    "path": str(self.catalog_path), "count": int(len(self.gaia_ra))
                },
                "defaults": {
                    "images": {k: str(v) for k, v in DEFAULT_IMAGES.items()},
                    "catalog": str(DEFAULT_CATALOG),
                },
            }

    def projection(self, band):
        with self.lock:
            if band in self.projections:
                return self.projections[band]
            if self.catalog is None:
                return np.array([], dtype=float), np.array([], dtype=float)
            item = self.bands[band]
            x, y = item["wcs"].world_to_pixel_values(self.gaia_ra, self.gaia_dec)
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            self.projections[band] = (x, y)
            return x, y

    def sources(self, band, cx, cy, spp, width, height, gmax, limit=4000):
        if band not in self.bands:
            raise ValueError(f"尚未导入波段 {band}")
        x, y = self.projection(band)
        if not len(x):
            return {"sources": [], "total": 0, "limited": False}
        half_w = width * spp / 2
        half_h = height * spp / 2
        keep = (
            np.isfinite(x) & np.isfinite(y) & (self.gaia_mag < gmax)
            & (x >= cx - half_w) & (x <= cx + half_w)
            & (y >= cy - half_h) & (y <= cy + half_h)
        )
        indices = np.flatnonzero(keep)
        total = int(len(indices))
        if total > limit:
            indices = indices[:limit]
        rows = [
            {
                "id": self.gaia_ids[i], "x": float(x[i]), "y": float(y[i]),
                "g": float(self.gaia_mag[i]), "ra": float(self.gaia_ra[i]),
                "dec": float(self.gaia_dec[i]),
            }
            for i in indices
        ]
        return {"sources": rows, "total": total, "limited": total > limit}

    def pixel_to_world(self, band, x, y):
        if band not in self.bands:
            raise ValueError(f"尚未导入波段 {band}")
        ra, dec = self.bands[band]["wcs"].pixel_to_world_values(float(x), float(y))
        return {"x": float(x), "y": float(y), "ra": float(ra), "dec": float(dec)}

    def render(self, band, cx, cy, spp, out_width, out_height, p_low, p_high, stretch):
        if band not in self.bands:
            raise ValueError(f"尚未导入波段 {band}")
        if not (math.isfinite(spp) and spp > 0):
            raise ValueError("像素比例必须为正数")
        if not (0 <= p_low < p_high <= 100):
            raise ValueError("百分位必须满足 0 <= low < high <= 100")
        out_width = int(out_width)
        out_height = int(out_height)
        if not MIN_RENDER_WIDTH <= out_width <= MAX_RENDER_WIDTH:
            raise ValueError(
                f"渲染宽度必须在 {MIN_RENDER_WIDTH}–{MAX_RENDER_WIDTH} 像素之间"
            )
        if not MIN_RENDER_HEIGHT <= out_height <= MAX_RENDER_HEIGHT:
            raise ValueError(
                f"渲染高度必须在 {MIN_RENDER_HEIGHT}–{MAX_RENDER_HEIGHT} 像素之间"
            )
        item = self.bands[band]
        data = item["data"]
        ny, nx = item["shape"]

        left = cx - out_width * spp / 2
        right = cx + out_width * spp / 2
        bottom = cy - out_height * spp / 2
        top = cy + out_height * spp / 2
        x1 = max(0, int(math.floor(left)))
        x2 = min(nx, int(math.ceil(right)))
        y1 = max(0, int(math.floor(bottom)))
        y2 = min(ny, int(math.ceil(top)))
        canvas = Image.new("L", (out_width, out_height), color=0)
        if x1 >= x2 or y1 >= y2:
            return canvas

        step = max(1, int(math.floor(spp)))
        sampled = np.asarray(data[y1:y2:step, x1:x2:step], dtype=np.float32)
        finite = np.isfinite(sampled)
        if finite.any():
            values = sampled[finite]
            vmin, vmax = np.percentile(values, [p_low, p_high])
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                vmin = float(np.nanmin(values))
                vmax = float(np.nanmax(values))
            if vmax <= vmin:
                vmax = vmin + 1.0
            scaled = np.clip((sampled - vmin) / (vmax - vmin), 0, 1)
            if stretch == "log":
                scaled = np.log1p(1000 * scaled) / math.log1p(1000)
            elif stretch == "asinh":
                scaled = np.arcsinh(10 * scaled) / math.asinh(10)
            scaled[~finite] = 0
            pixels = np.asarray(np.rint(scaled * 255), dtype=np.uint8)
        else:
            pixels = np.zeros(sampled.shape, dtype=np.uint8)
        pixels = np.flipud(pixels)

        dest_left = int(round((x1 - left) / spp))
        dest_right = int(round((x2 - left) / spp))
        dest_top = int(round((top - y2) / spp))
        dest_bottom = int(round((top - y1) / spp))
        dest_left = max(0, min(out_width, dest_left))
        dest_right = max(0, min(out_width, dest_right))
        dest_top = max(0, min(out_height, dest_top))
        dest_bottom = max(0, min(out_height, dest_bottom))
        dw, dh = dest_right - dest_left, dest_bottom - dest_top
        if dw > 0 and dh > 0:
            source = Image.fromarray(pixels, mode="L")
            method = Image.Resampling.NEAREST if spp <= 1.25 else Image.Resampling.BILINEAR
            source = source.resize((dw, dh), resample=method)
            canvas.paste(source, (dest_left, dest_top))
        return canvas


STORE = DataStore()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def one(query, name, default=None, cast=str):
    value = query.get(name, [default])[0]
    if value is None:
        raise ValueError(f"缺少参数：{name}")
    return cast(value)


class Handler(BaseHTTPRequestHandler):
    server_version = "GaiaMaskWeb/1.0"

    def send_bytes(self, body, content_type, status=200, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, value, status=200):
        self.send_bytes(json_bytes(value), "application/json; charset=utf-8", status=status)

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            if parsed.path.startswith("/api/"):
                return self.api_get(parsed.path, parse_qs(parsed.query))
            path = "index.html" if parsed.path in ("", "/") else parsed.path.lstrip("/")
            candidate = (ROOT / "static" / path).resolve()
            static_root = (ROOT / "static").resolve()
            if static_root not in candidate.parents and candidate != static_root:
                return self.send_json({"error": "非法路径"}, 403)
            if not candidate.is_file():
                return self.send_json({"error": "文件不存在"}, 404)
            mime = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            return self.send_bytes(candidate.read_bytes(), mime, cache="no-cache")
        except Exception as exc:
            self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def api_get(self, path, q):
        if path == "/api/state":
            return self.send_json(STORE.state())
        if path == "/api/render":
            image = STORE.render(
                one(q, "band"), one(q, "cx", cast=float), one(q, "cy", cast=float),
                one(q, "spp", cast=float), one(q, "width", 1200, int),
                one(q, "height", 800, int), one(q, "p_low", 1, float),
                one(q, "p_high", 99, float), one(q, "stretch", "asinh"),
            )
            output = io.BytesIO()
            image.save(output, format="PNG", optimize=False)
            return self.send_bytes(output.getvalue(), "image/png")
        if path == "/api/sources":
            result = STORE.sources(
                one(q, "band"), one(q, "cx", cast=float), one(q, "cy", cast=float),
                one(q, "spp", cast=float), one(q, "width", 1200, int),
                one(q, "height", 800, int), one(q, "gmax", 16, float),
            )
            return self.send_json(result)
        if path == "/api/coordinate":
            result = STORE.pixel_to_world(
                one(q, "band"), one(q, "x", cast=float), one(q, "y", cast=float)
            )
            return self.send_json(result)
        return self.send_json({"error": "未知 API"}, 404)

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if parsed.path == "/api/load-image":
                return self.send_json(STORE.load_image(payload["band"], payload["path"]))
            if parsed.path == "/api/load-catalog":
                return self.send_json(STORE.load_catalog(payload["path"]))
            if parsed.path == "/api/load-defaults":
                loaded = {}
                errors = {}
                for band, path in DEFAULT_IMAGES.items():
                    try:
                        loaded[band] = STORE.load_image(band, path)
                    except Exception as exc:
                        errors[band] = str(exc)
                try:
                    catalog = STORE.load_catalog(DEFAULT_CATALOG)
                except Exception as exc:
                    catalog = None
                    errors["catalog"] = str(exc)
                return self.send_json({"loaded": loaded, "catalog": catalog, "errors": errors})
            return self.send_json({"error": "未知 API"}, 404)
        except Exception as exc:
            self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")


def preload_defaults():
    for band, path in DEFAULT_IMAGES.items():
        if path.is_file():
            STORE.load_image(band, path)
    if DEFAULT_CATALOG.is_file():
        STORE.load_catalog(DEFAULT_CATALOG)


def main():
    parser = argparse.ArgumentParser(description="Perseus LSB Gaia mask interactive website")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-preload", action="store_true", help="不自动载入默认四波段和 Gaia 星表")
    args = parser.parse_args()
    if not args.no_preload:
        preload_defaults()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Gaia mask website: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
