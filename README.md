# Perseus VIS mask, source detection and PSF demo

This demo uses a 5000 × 5000 pixel Euclid VIS tile. Run the commands from the demo directory in the GalfitX environment.

## Workflow

1. **Mask bright stars.** Use the bundled Gaia DR3 catalogue or refresh it with `python gaia_mask/download_gaia.py`. Open the mask editor with `python gaia_mask/mask_web.py`, save the settings as `gaia_mask/vis.json`, then run `python gaia_mask/make_mask.py`. The masked VIS image and weight map are written to `gaia_mask/output/`.
2. **Detect sources.** Run `python -u sex/gxsex_full.py` for cold and hot GalfitX detection on the masked tile. The merged catalogue and its corresponding segmentation map are `sex/output/tile/SEx/HDR_out.cat` and `HDR_outseg.fits`. This step is optional when using the bundled PSF inputs.
3. **Build the PSF.** Open [the VIS notebook](psf/vis_psf_demo.ipynb). The defaults, `RESELECT_DATA = False` and `BUILD_PSF = True`, build four round models and a final model from saved stars and sky-subtracted stamps. The outputs go to `psf/from_saved_stars/`. Set `RESELECT_DATA = True` to repeat selection using the bundled detection catalogue and segmentation. This workflow includes Gaia matching, local sky subtraction, re-detection, residual screening and optional visual review. Set `BUILD_PSF = False` to skip modeling.

For the original full-field detection, run `python -u sex/gxsex_full.py --full-field`. It also matches bright and dwarf galaxies and extracts VIS/Y/J/H science and weight stamps under `sex/output/full_field/`. This mode reads the full mosaics from `../data/mask/` and the two galaxy catalogues from `../data/`. Set `PERSEUS_DATA_DIR` for another data location. Add `--preflight` to either detection command to check its inputs.

## Files

- `data/prepare_cutout.py` prepares the tile and catalogues. `data/detections.csv` and `data/segmentation.fits` are the matched pair used by the notebook for fresh selection.
- `data/full_field_selection/` contains the saved round and final star lists and stamps. `data/reference/` contains the official VIS PSF and the comparison display scale.
- `gaia_mask/` contains the Gaia downloader, mask editor, saved settings and mask generator.
- `sex/gxsex_full.py` performs GalfitX HDR source detection. Both detection modes use the filter and classifier in `psf/config/`.
- `psf/vis_psf_demo.ipynb` contains the PSFEx and GALFIT workflow, the review viewer and the radial-profile and FWHM comparisons.

The saved final PSF, radial profiles and FWHM table are in `psf/from_saved_stars/final/`. Paths in bundled result tables are relative to the demo root. The full_field_archive/ prefix in the saved star lists records the provenance of the original full-field fits.
