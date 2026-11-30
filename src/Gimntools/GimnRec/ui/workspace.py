"""Toolkit-independent desktop workspace: acquisitions, reconstructions, jobs.

The PySide6 window mixes this class in. Panels talk to it through
``log``/``error``/``start_worker``/``set_sinogram``/``run_recon`` and the
``sinograms``/``reconstructions`` registries; workers never touch widgets and
post results to ``_q``, which the window drains on the GUI thread.
"""

import json
import queue
import re
import sys
import threading
import traceback
from pathlib import Path

import numpy as np

from Gimntools.GimnRec.cuda_worker import CudaWorkerError
from Gimntools.GimnRec.detector_response import crystal_response_settings
from Gimntools.GimnRec.filters import resolve_pad_length
from Gimntools.GimnRec.storage import dumps


class Workspace:
    """State and jobs shared by every panel. Subclasses provide the UI hooks:
    ``append_log``, ``show_error``, ``show_info``, ``show_page``, ``watch_pages``,
    ``show_analytical_lut`` and ``set_busy``."""

    def init_workspace(self, store, session):
        self.sino = None
        self.angles = None
        self.volume = None
        self.detector_config = None
        self.fov_mm = None
        self.sino_range_mm = None
        self.cor_mm = 0.0
        self.last_source = "-"
        self.last_method = "-"
        self.vol_zoom = 1
        self.sinograms = []
        self.reconstructions = []
        self.current_sino_name = None
        self._q = queue.Queue()
        self._active_task = None
        self._study_generation = 0
        self.store = store
        self.session = session

    def restore(self):
        self._profile_revisions = {"gate": None, "petsys": None}
        self._restore_acquisition_profiles()
        self._restore_session()

    def shutdown(self):
        if hasattr(self, "_acquisition_drafts"):
            self._save_files()
        if hasattr(self, "iteration_panel"):
            self.iteration_panel.close_histories()

    def refresh_acquisition_profiles(self, profiles=None):
        if profiles is None:
            profiles = self.store.list_profiles()
        return {fmt: getattr(self, fmt).profile.refresh(profiles) for fmt in ("gate", "petsys")}

    def load_acquisition_profile(self, name, *, expected=None, remember=True):
        profile = self.store.get_profile(name)
        if profile is None:
            raise ValueError(f"Profile {name!r} was not found in the database")
        fmt = str(profile.get("fmt")).strip().lower()
        if fmt not in ("gate", "petsys") or (expected is not None and fmt != expected):
            raise ValueError(f"Profile {name!r} has format {fmt.upper()}. Select it in its matching tab")
        tab = getattr(self, fmt)
        tab.cfg_form._populate(profile["detector_config"])
        tab.angles.set_data(profile["angles"], profile["rsectors"])
        if fmt == "petsys":
            tab.calibration = profile["calibration"] or None
            tab.var_apply_corr.set(bool(tab.calibration))
            tab.var_cal.set("")
        tab.profile.selected.set(name)
        self._profile_revisions[fmt] = [name, profile.get("updated_at")]
        if remember:
            self.store.set_setting(f"last_profile_{fmt}", name)
        self.log(f"[profile] '{name}' loaded into the {fmt.upper()} tab.")
        return profile

    def _restore_acquisition_profiles(self):
        for fmt, names in self.refresh_acquisition_profiles().items():
            previous = self.store.get_setting(f"last_profile_{fmt}")
            canonical = next((name for name in names if name.casefold() == fmt), None)
            name = previous if previous in names else canonical or (names[0] if len(names) == 1 else None)
            if name:
                try:
                    self.load_acquisition_profile(name, expected=fmt, remember=False)
                except (TypeError, ValueError) as exc:
                    self.log(f"[profile] {name!r} could not be loaded: {exc}")

    def _restore_session(self):
        paths = {
            "gate_root": self.gate.var_root,
            "petsys_meas": self.petsys.var_meas, "petsys_bg": self.petsys.var_bg,
            "petsys_cal": self.petsys.var_cal, "cal_bg": self.petsys.cal_bg,
            "cal_out": self.petsys.cal_out,
        }
        legacy = self.store.get_setting("last_files", {})
        self.session.watch("files", paths, defaults=legacy if isinstance(legacy, dict) else None)

        panels = {
            "gate": (self.gate, "var_interp var_gnorm var_ndist var_asigma var_sino_threads var_name var_window_ns var_policy var_min_transaxial var_plane var_start_angle"),
            "petsys": (self.petsys, "var_apply_corr var_gnorm var_bg_scale var_ndist var_asigma var_sino_threads var_name"),
            "sinogram": (self.sino_panel, "var_click"),
            "volume": (self.recon_panel, "var_recon_name var_fmt"),
            "listmode": (self.listmode_panel, "path matrix voxel center energy_enabled energy iterations subsets relaxation ratio_cap "
                         "sensitivity_floor phantom_support psf_mode psf_fwhm psf_growth psf_lut archive_geometry detector_radius "
                         "backend use_physical physical_lut"),
            "convergence": (self.convergence_panel, "iterations subsets radius background_gap source_count threshold search_radius "
                            "matrix voxel record_steps compare_cor x_axis metric noise_metric title font legend style palette dpi"),
            "iteration_viewer": (self.iteration_panel, "plane fixed_scale"),
            "dicom": (self.dicom_panel, "study equipment"),
            "pseudo": (self.pseudo_panel, "phantom_type diameter height sectors sector_angles rods spheres contrast geometry "
                       "background center_clearance sector_gap primaries steps arc start_angle seed hit_mode root_format "
                       "root_path gate_unit gate_global gate_angle_branch gate_angle_unit"),
            "profiles": (self.profiles_panel, "var_name var_pesq var_exp var_fmt"),
            "nema": (self.nema_panel, "plane roi_shape side radius"),
            "plot": (self.plot_panel, "v_aspect v_row_title_pos v_fs_title v_fs_row v_fs_label v_fs_tick v_fs_cbar "
                     "v_colw v_dpi v_suptitle v_letters v_letter_color v_cbars v_family v_axes_off v_col_titles_top v_fmt "
                     "v_wspace v_hspace v_cbar_pad"),
        }
        for group, (panel, names) in panels.items():
            # Qt panels keep persisted values in ``fields`` so names such as
            # "font" or "metric" never shadow QWidget methods.
            holder = getattr(panel, "fields", panel)
            self.session.watch(group, {name: getattr(holder, name) for name in names.split()})
        self.listmode_panel.sync_response_fields()
        batch_paths = self.session.get("listmode.batch_paths")
        if isinstance(batch_paths, list):
            self.listmode_panel.set_batch(path for path in batch_paths if isinstance(path, str) and Path(path).is_file())
        self.session.watch("reconstruction", {key: var for key, var in self.recon_panel.v.items() if key != "cor_mm"})
        for key, panel in (("sinogram", self.sino_panel), ("volume", self.recon_panel), ("nema", self.nema_panel)):
            self.session.watch(f"{key}.display", {"cmap": panel.ctrl.cmap, "scale": panel.ctrl.mode})

        self._acquisition_drafts = {}
        for fmt in ("gate", "petsys"):
            tab = getattr(self, fmt)
            draft = self.session.get(f"draft.{fmt}")
            if isinstance(draft, dict) and draft.get("profile_revision") == self._profile_revisions[fmt]:
                try:
                    tab.cfg_form._populate(draft["config"])
                    tab.angles.set_data(draft["angles"], draft["rsectors"])
                    if fmt == "petsys":
                        tab.calibration = draft.get("calibration")
                except (KeyError, TypeError, ValueError) as exc:
                    self.log(f"[{fmt.upper()}] Could not restore the last detector settings: {exc}")
            self._acquisition_drafts[fmt] = self._acquisition_snapshot(fmt)
        self.watch_pages()
        self.pseudo_panel.preview()

    def _acquisition_snapshot(self, fmt):
        tab = getattr(self, fmt)
        try:
            draft = {
                "profile_revision": self._profile_revisions[fmt],
                "config": tab.cfg_form.get_config(), "angles": tab.angles.get_angles(),
                "rsectors": tab.angles.get_rsectors(),
            }
            if fmt == "petsys":
                draft["calibration"] = tab.calibration
        except ValueError:
            return None
        return json.loads(dumps(draft))

    def _save_files(self):
        for fmt, previous in self._acquisition_drafts.items():
            draft = self._acquisition_snapshot(fmt)
            if draft is not None and draft != previous:
                self.session.remember(f"draft.{fmt}", draft)
                self._acquisition_drafts[fmt] = draft
        self.session.flush()

    def log(self, msg):
        self._q.put(("log", msg))

    def error(self, msg):
        if isinstance(msg, CudaWorkerError):
            self.log(str(msg))
            print(str(msg), file=sys.stderr)
            msg = msg.args[0]
        self._q.put(("error", msg))

    def start_worker(self, operation, target, *args):
        """Run one job at a time; Tk reads belong to caller, not worker."""
        if self._active_task is not None:
            self.log(f"[BUSY] Cannot start {operation}: {self._active_task} still running")
            return False
        self._active_task = operation
        self.set_busy(operation)

        def run():
            try:
                target(*args)
            finally:
                self._q.put(('task_done', operation))
        threading.Thread(target=run, daemon=True).start()
        return True

    def set_sinogram(self, sino, fov_mm, sino_range_mm, source,
                     detector_config=None, angles_override=None, name=None,
                     norm=None, background=None, dx_cor_mm=0.0, dy_cor_mm=0.0,
                     acquisition=None, rebinned=False, cor_mm=0.0):
        """Queue a complete acquisition; never update Tk state from a worker."""
        data = np.asarray(sino, dtype=np.float64).copy()
        if data.ndim != 3 or not data.size or not np.isfinite(data).all() or (data < 0).any():
            raise ValueError('measured sinogram must be finite and nonnegative')
        if background is not None:
            background = np.asarray(background, dtype=float).copy()
            if (background.shape != data.shape or not np.isfinite(background).all()
                    or (background < 0).any()):
                raise ValueError('background has invalid shape or values')
        angles = (np.asarray(angles_override, float).copy() if angles_override is not None
                  else (np.arange(data.shape[2]) + .5) * (180.0 / data.shape[2]))
        if angles.shape != (data.shape[2],) or not np.isfinite(angles).all():
            raise ValueError('invalid acquisition angles')
        fov_mm, sino_range_mm = float(fov_mm), float(sino_range_mm)
        cor_mm, dx_cor_mm, dy_cor_mm = map(float, (cor_mm, dx_cor_mm, dy_cor_mm))
        if not np.isfinite([fov_mm, sino_range_mm, cor_mm, dx_cor_mm, dy_cor_mm]).all() or min(fov_mm, sino_range_mm) <= 0:
            raise ValueError("Invalid sinogram field of view or COR")
        if norm is not None:
            norm = np.asarray(norm, dtype=float)
            if norm.shape != data.shape[1:] or not np.isfinite(norm).all() or np.any(norm < 0):
                raise ValueError("Invalid sinogram normalization")
        entry = {
            'name': name or f'{source}_{len(self.sinograms)+1}',
            'sino': data, 'fov_mm': float(fov_mm),
            'sino_range_mm': float(sino_range_mm), 'source': source,
            'detector_config': detector_config, 'angles': angles,
            'norm': norm, 'background': background, 'cor_mm': cor_mm,
            'dx_cor_mm': float(dx_cor_mm), 'dy_cor_mm': float(dy_cor_mm),
            'acquisition': acquisition, 'rebinned': rebinned,
        }
        if threading.current_thread() is threading.main_thread():
            self._register_sinogram(entry)
        else:
            self._q.put(('new_sinogram', entry))

    def _register_sinogram(self, entry):
        count = (entry.get("acquisition") or {}).get("observed_count")
        if count is not None:
            name = re.sub(r"_rotang_\d+(?:_\d+)?$", "", entry["name"])
            entry["name"] = f"{name}_rotang_{count}"
        entry['name'] = self._unique_name(entry['name'],
                    [s['name'] for s in self.sinograms])
        self._study_generation += 1
        self.sino = entry['sino']
        self.angles = entry['angles']
        self.volume = None            # do not display a previous acquisition
        self.recon_panel.current_recon = None
        self.recon_panel.set_psf_save_enabled(False)
        self.fov_mm = entry['fov_mm']
        self.sino_range_mm = entry['sino_range_mm']
        self.last_source = entry['source']
        self.detector_config = entry['detector_config']
        self.sinograms.append(entry)
        self.current_sino_name = entry['name']
        self._q.put(('sino_refresh', entry['name']))
        self._q.put(('persist', None))

    @staticmethod
    def _unique_name(name, existing):
        if name not in existing:
            return name
        i = 2
        while f"{name}_{i}" in existing:
            i += 1
        return f"{name}_{i}"

    def get_sinogram(self, name):
        for s in self.sinograms:
            if s["name"] == name:
                return s
        return None

    def add_reconstruction(self, entry):
        entry["name"] = self._unique_name(
            entry.get("name", "recon"), [r["name"] for r in self.reconstructions])
        self.reconstructions.append(entry)
        self._q.put(("recon_list_refresh", None))
        return entry["name"]

    def set_volume(self, vol, method):
        self.volume = vol
        self.last_method = method
        self._q.put(("vol_refresh", None))

    def _publish_reconstruction(self, generation, rec, source, method):
        if generation != self._study_generation:
            self.log('[STALE] Discarded reconstruction from previous acquisition')
            return
        self.volume = rec['volume']
        self.last_source = source
        self.last_method = method
        self.vol_zoom = 1
        self.recon_panel.current_recon = rec
        self.add_reconstruction(rec)
        self._q.put(('vol_refresh', None))

    # ---- image-grid resolution for the Reconstruction tab ----
    @staticmethod
    def _grid_kwargs(params, fov_mm, srange):
        """Translate the GUI 'Image grid' controls into constructor kwargs.

        'sinogram' reproduces the legacy behaviour exactly (image matrix =
        number of radial bins). The other modes define the grid explicitly.
        """
        mode = params["grid_mode"].get() if "grid_mode" in params else "sinogram"
        rays = ("auto" if (("rays_auto" not in params)
                           or params["rays_auto"].get())
                else int(params["rays_per_bin"].get()))
        chunks = int(params["bp_chunks"].get()) if "bp_chunks" in params else 1
        cor = float(params["cor_mm"].get()) if "cor_mm" in params else 0.0
        kw = dict(fov_mm=fov_mm, sino_range_mm=srange,
                  rays_per_bin=rays, backproject_chunks=chunks,
                  cor_mm=cor)
        if mode == "sinogram":
            return kw
        n_img = int(params["n_img"].get())
        voxel = float(params["voxel_mm"].get())
        if mode == "sampled field":
            # Pixels beyond the radial span are seen at only some angles; EM
            # piles activity there, so the default grid covers the span only.
            if voxel <= 0:
                raise ValueError("voxel (mm) must be > 0 in 'sampled field' grid mode")
            kw["fov_mm"] = srange
            kw["voxel_mm"] = voxel
            return kw
        if mode == "matrix":
            kw["n_img"] = n_img
        elif mode == "voxel":
            if voxel <= 0:
                raise ValueError("voxel (mm) must be > 0 in 'voxel' grid mode")
            kw["voxel_mm"] = voxel
        elif mode == "matrix+voxel":
            if voxel <= 0:
                raise ValueError("voxel (mm) must be > 0 in 'matrix+voxel' mode")
            kw["n_img"] = n_img
            kw["voxel_mm"] = voxel
            kw["fov_mm"] = None       # FOV becomes n_img * voxel
        else:
            raise ValueError(f"unknown grid mode: {mode!r}")
        return kw

    @staticmethod
    def _axial_spacing(entry, default):
        from Gimntools.GimnRec.utils import resolve_slice_thickness

        config = entry.get("detector_config") or {}
        if "sipm_pitch" in config or "slice_thickness_mm" in config:
            return resolve_slice_thickness(config, entry["sino"].shape[0])
        return default

    # ---- reconstruction (from the Reconstruction tab) ----
    def run_recon(self, params, sino_name=None, recon_name=None, *, sweep=None):
        try:
            from Gimntools.GimnRec.reconstructor import siddon_reconstructor
            from Gimntools.GimnRec.filters import ramLak, make_psf_kernel
            entry = self.get_sinogram(sino_name) if sino_name else None
            if entry is None and self.sinograms:
                entry = self.sinograms[-1]
            if entry is None:
                self.error("No sinogram to reconstruct.")
                return
            generation = self._study_generation
            sino = entry["sino"]; angles = entry["angles"]
            fov_mm = entry["fov_mm"]; srange = entry["sino_range_mm"]
            cfg = entry.get("detector_config"); source = entry["source"]
            norm = entry.get("norm")
            background = entry.get('background')
            method = params["method"].get()
            self.log(f"[{entry['name']}] reconstructing ({method}"
                     f"{', geom-norm' if norm is not None else ''})… "
                     "(first time compiles Numba)")
            sino_for_r = sino
            if method == 'fbp' and background is not None:
                sino_for_r = sino - background
            if method == "fbp" and norm is not None:
                from Gimntools.GimnRec.normalization import apply_norm_to_sinogram
                sino_for_r = apply_norm_to_sinogram(sino_for_r, norm)
            # Radial resampling of the PROJECTIONS (FBP only). Applied after
            # the flood normalization, which is defined per measured
            # detector bin and would be meaningless on a resampled axis.
            interp_kind, interp_k = "none", 1
            if method == "fbp":
                interp_kind = params["fbp_interp"].get()
                interp_k = max(1, int(params["fbp_interp_factor"].get()))
                if interp_kind != "none" and interp_k > 1:
                    from Gimntools.GimnRec.filters import interpolate_distance
                    n_out = interp_k * sino_for_r.shape[1]
                    sino_for_r = interpolate_distance(
                        sino_for_r, n_out=n_out, kind=interp_kind,
                        align="centers")
                    self.log(f"[{entry['name']}] radial interpolation "
                             f"'{interp_kind}' x{interp_k}: "
                             f"{sino.shape[1]} -> {n_out} bins over the same "
                             f"{srange:.3f} mm (bin "
                             f"{srange/n_out:.4f} mm). This resamples the "
                             f"projections; it is NOT an interpolating "
                             f"back-projector.")
                    if params["grid_mode"].get() == "sinogram":
                        self.log(f"[{entry['name']}] NOTE: grid mode is "
                                 f"'sinogram', so the image matrix follows "
                                 f"the radial bins and also becomes "
                                 f"{n_out}x{n_out}. Use grid mode "
                                 f"'matrix'/'voxel' to interpolate the "
                                 f"projections without changing the volume.")
            grid_kw = self._grid_kwargs(params, fov_mm, srange)
            grid_kw['dx_cor_mm'] = entry.get('dx_cor_mm', 0.0)
            grid_kw['dy_cor_mm'] = entry.get('dy_cor_mm', 0.0)
            if "backend" in params:
                grid_kw["backend"] = params["backend"].get()
            r = siddon_reconstructor(sino_for_r, **grid_kw)
            self.log(f"[{entry['name']}] grid: {r.n_img}x{r.n_img} px @ "
                     f"{r.voxel_mm:.4f} mm | radial bin {r.sino_pixel:.4f} mm "
                     f"| rays/bin {r.rays_per_bin} | COR {r.cor_mm:+.4f} mm "
                     f"({r.cor_mm/r.sino_pixel:+.3f} bins)")
            self.log(f"[{entry['name']}] Reconstruction backend · {r.geometry()['backend'].upper()}")
            psf = response = auto_lut = None
            mode = params["response_mode"].get() if "response_mode" in params else "Conventional"
            automatic_psf = mode == "Automatic SV-PSF"
            if method != "fbp":
                use_doi = mode in ("DOI-aware", "DOI + residual SV response", "Analytical detector response")
                use_lut = mode in ("Spatially variant PSF", "DOI + residual SV response")
                if use_doi or use_lut or automatic_psf:
                    from Gimntools.GimnRec.detector_response import DetectorResponse, ResponseSettings
                    if entry.get("rebinned"):
                        raise ValueError("Build the raw sinogram without radial interpolation for DOI/SV-PSF")
                    if (use_doi or automatic_psf) and norm is not None:
                        raise ValueError("Build the sinogram with geometric normalization disabled for this detector response")
                    if params["legacy"].get():
                        raise ValueError("Disable Legacy EM for DOI/SV-PSF")
                    lut = params["sv_lut"].get() if use_lut else None
                    if use_lut and not lut:
                        raise ValueError("Select an SV-PSF LUT file")
                    settings = ResponseSettings(lut_path=lut)
                    if use_doi or automatic_psf:
                        settings = crystal_response_settings(
                            cfg,
                            material=params["doi_material"].get() if "doi_material" in params else None,
                            mu=params["doi_mu"].get(), face=params["doi_face"].get(),
                            face_order=params["doi_face_order"].get(),
                            depth_order=params["doi_depth_order"].get(),
                            lut_path=lut, analytical=automatic_psf or mode == "Analytical detector response",
                        )
                        self.log(f"[{entry['name']}] {settings.material}, "
                                 f"μ={settings.mu_per_mm:.5g} mm⁻¹, face={settings.face_width_mm:.4g} mm")
                    self.log(f"[{entry['name']}] {mode} (exploratory 2D model)")
                    acquisition = entry.get("acquisition")
                    if automatic_psf:
                        from Gimntools.GimnRec.analytical_response import (
                            DEFAULT_LUT_FIT_TOLERANCE, generate_analytical_lut, pack_analytical_lut,
                        )

                        self.log(f"[{entry['name']}] Fitting the PSF map on the current grid…")
                        response = DetectorResponse(r, angles, settings, acquisition)
                        half_support = min(2, (r.n_img - 1) // 2)
                        sample_count = min(5, r.n_img - 2 * half_support)
                        fit = {"tolerance": DEFAULT_LUT_FIT_TOLERANCE, "used_lut": False}
                        try:
                            fitted = generate_analytical_lut(
                                r, angles, settings, acquisition,
                                sample_count=sample_count, half_support=half_support,
                                analytical_matrix=response.doi, fit_tolerance=fit["tolerance"],
                            )
                        except ValueError as exc:
                            fit["failure"] = str(exc)
                            self.log(f"[{entry['name']}] PSF fit unavailable · {exc} · using analytical response")
                        else:
                            auto_lut = pack_analytical_lut(fitted)
                            maximum = fit["maximum_projection_error"] = float(fitted["relative_error"].max())
                            fit["used_lut"] = maximum <= fit["tolerance"]
                            if fit["used_lut"]:
                                response = DetectorResponse(r, angles, ResponseSettings(), acquisition, lut_bytes=auto_lut)
                                used_model = "fitted PSF"
                            else:
                                used_model = "full analytical response"
                            self.log(f"[{entry['name']}] PSF map fitted in {fitted['elapsed_seconds']:.1f} s"
                                     f" · maximum projection error {maximum:.1%} · using {used_model}")
                        response.metadata["automatic_psf"] = fit
                        if not fit["used_lut"]:
                            mode += " (analytical projector)"
                    else:
                        response = DetectorResponse(r, angles, settings, acquisition)
                    if use_doi:
                        self.log(f"[{entry['name']}] crystal quadrature: "
                                 f"face={response.metadata['face_order_used']}, depth={response.metadata['depth_order_used']}")
                    if use_lut and response.metadata["lut"]["reference_factors_recomputed"]:
                        self.log(f"[{entry['name']}] LUT acceptance recomputed for "
                                 f"{r.n_img}×{r.n_img} at {r.voxel_mm:.4g} mm")
                    if norm is not None and response.reference_factors is not None:
                        raise ValueError("Build the sinogram with geometric normalization disabled for an analytical LUT")
                elif mode == "Existing radial Gaussian" or params["use_psf"].get():
                    psf = make_psf_kernel(float(params["fwhm"].get()), srange / sino.shape[1])
            if response is None and params.get("model_coverage") is not None and params["model_coverage"].get():
                coverage = None
                if entry.get("rebinned"):
                    self.log(f"[{entry['name']}] crystal-pair coverage skipped: the sinogram was radially rebinned")
                else:
                    from Gimntools.GimnRec.normalization import crystal_pair_coverage
                    try:
                        coverage = crystal_pair_coverage(entry.get("acquisition"), sino.shape[1:], srange)
                    except (KeyError, TypeError, ValueError) as exc:
                        self.log(f"[{entry['name']}] crystal-pair coverage unavailable ({exc}); "
                                 "every bin is treated as measured")
                if coverage is not None:
                    measured = np.count_nonzero(coverage)
                    self.log(f"[{entry['name']}] crystal-pair coverage: {measured} of {coverage.size} "
                             "bins measured" + ("; the others get zero sensitivity" if method != "fbp" else ""))
                    if method == "fbp" and measured < coverage.size:
                        self.log(f"[{entry['name']}] WARNING: FBP assumes every angle and radial bin is sampled. "
                                 f"{coverage.size - measured} bins are unmeasured here, which produces streaks "
                                 "and false peaks; prefer MLEM/OSEM for this acquisition.")
                    elif method != "fbp":
                        norm = coverage if norm is None else norm * (coverage > 0)
            if method != "fbp" and r.fov_mm > srange * 1.01:
                self.log(f"[{entry['name']}] NOTE: the image FOV ({r.fov_mm:.1f} mm) is larger than the sampled radial "
                         f"span ({srange:.2f} mm). Pixels farther than {srange / 2:.2f} mm from the axis are seen at "
                         "only some angles and EM can place spurious activity there; grid mode 'sampled field' "
                         "avoids this.")
            if method != "fbp" and r.voxel_mm > r.sino_pixel * 1.01:
                self.log(f"[{entry['name']}] NOTE: the image voxel ({r.voxel_mm:.3f} mm) is coarser than the radial "
                         f"bin ({r.sino_pixel:.3f} mm); positions snap to the voxel grid and FWHM is limited by it. "
                         "Use grid mode 'voxel' with a smaller voxel.")
            if method in ("osem", "mlem"):
                auto_floor = 0.005 if automatic_psf or mode == "Analytical detector response" else 0.0
                floor_control = params.get("sensitivity_pct")
                floor = str(floor_control.get()).strip().lower() if floor_control else "0"
                sensitivity_floor = auto_floor if floor == "auto" else float(floor) / 100
                if sensitivity_floor:
                    self.log(f"[{entry['name']}] relative sensitivity floor {100*sensitivity_floor:.3g}%")
                em_options = dict(
                    psf_kernel=psf, norm_sino=norm, background_sino=background,
                    regularization_every=int(params["gevery"].get()),
                    regularization_sigma=float(params["gsigma"].get()),
                    legacy=params["legacy"].get(), verbose=False,
                    relaxation=float(params["em_relaxation"].get()) if "em_relaxation" in params else 1.0,
                    ratio_cap=float(params["ratio_cap"].get()) if "ratio_cap" in params else 1e6,
                    response=response,
                    sensitivity_floor=sensitivity_floor,
                )

                def run(iterations, subsets, checkpoint=None, *, update_callback=None):
                    if subsets > 1:
                        return r.osem(angles, iterations=iterations, subsets_n=subsets,
                                      checkpoint=checkpoint, update_callback=update_callback, **em_options)
                    return r.mlem(angles, iterations=iterations, checkpoint=checkpoint,
                                  update_callback=update_callback, **em_options)

                if sweep is not None:
                    from functools import partial
                    from Gimntools.GimnRec.convergence import (
                        DEFAULT_BACKGROUND_GAP_MM, convergence_series, detect_source_regions,
                    )

                    if max(sweep["subsets"]) > r.n_ang:
                        raise ValueError(f"The sweep can use at most {r.n_ang} subsets for this sinogram")
                    iterations = sweep["iterations"]
                    shape = (r.n_slices, r.n_img, r.n_img)
                    spacing = (r.voxel_mm, r.voxel_mm, self._axial_spacing(entry, r.voxel_mm))
                    history = sweep.get("history")
                    regions = sweep.get("regions")
                    if regions is None:
                        reference = run(min(4, max(iterations)), 1)
                        support = None
                        if response is not None:
                            _, backproject = response.operators()
                            sensitivity = backproject(norm if norm is not None else np.ones(sino.shape[1:]))
                            support = sensitivity > sensitivity.max() * sensitivity_floor
                        regions = detect_source_regions(
                            reference, spacing,
                            radius_mm=sweep["radius_mm"], source_count=sweep["source_count"],
                            background_gap_mm=sweep.get("background_gap_mm", DEFAULT_BACKGROUND_GAP_MM),
                            relative_threshold=sweep["threshold"],
                            search_radius_mm=sweep.get("search_radius_mm") or srange / 2, support=support)
                        if history is not None:
                            history.set_reference(reference, spacing, regions)
                    recording = None
                    if history is not None and sweep.get("record_steps"):
                        recording = partial(history.record, sweep["case"], shape=shape, spacing=spacing)
                    rows = convergence_series(run, regions, iterations, sweep["subsets"],
                                              cor_mm=r.cor_mm, label=sweep["case"], recording=recording)
                    return rows, regions
                num_iterations = int(params["iters"].get())
                if method == "osem":
                    num_subsets = int(params["subsets"].get())
                    acquisition = entry.get("acquisition") or {}
                    if acquisition.get("observed_count") and acquisition.get("object_angles_deg"):
                        from Gimntools.GimnRec.reconstructor import check_subset_count

                        check_subset_count(len(acquisition["object_angles_deg"]), num_subsets)
                    vol = r.osem(angles, iterations=num_iterations, subsets_n=num_subsets, **em_options)
                else:
                    vol = r.mlem(angles, iterations=num_iterations, **em_options)
            else:
                from Gimntools.GimnRec.filters import make_fbp_filter
                window = params["fbp_window"].get()
                cutoff = float(params["fbp_cutoff"].get())
                order = int(params["fbp_order"].get())
                hard = bool(params["fbp_hard_cut"].get())
                pad_mode = params["fbp_pad_mode"].get()
                pad_factor = int(params["fbp_pad_factor"].get())
                legacy_scale = bool(params["fbp_legacy_scale"].get())
                flt = make_fbp_filter(window, cutoff=cutoff, order=order,
                                      hard_cutoff=hard)
                n_pad = resolve_pad_length(r.n_dist, pad_factor, pad_mode)
                nyq_mm = 1.0 / (2.0 * r.sino_pixel)
                self.log(
                    f"[{entry['name']}] FBP filter: {window}"
                    + (f" (order {order})" if window == "butterworth" else "")
                    + f", cutoff {cutoff:.3g}x Nyquist = "
                      f"{cutoff * nyq_mm:.3f} mm^-1 "
                      f"({cutoff * nyq_mm * 10:.2f} cycles/cm)"
                    + ("" if window in ("ramp", "butterworth")
                       else f", window {'rescaled onto' if hard else 'shaped to Nyquist, truncated at'} the cutoff")
                    + f" | zero-padding '{pad_mode}' x{pad_factor} -> "
                      f"{n_pad} bins (from {r.n_dist})"
                    + f" | radial interp '{interp_kind}' x{interp_k}"
                    + (" | LEGACY scale" if legacy_scale else ""))
                vol = r.fbp(angles, filter_type=flt, pad_factor=pad_factor,
                            pad_mode=pad_mode, legacy_scale=legacy_scale)
            zoom = int(params["zoom"].get()) if "zoom" in params else 1
            if zoom > 1:
                from scipy.ndimage import zoom as ndzoom
                vol = ndzoom(vol, (zoom, 1, 1), order=1)
                self.log(f"[{entry['name']}] Z upsample x{zoom} (interpolation) -> {vol.shape}")
            # physical spacing (upsample already folded into dz).
            # dxy comes from the RESOLVED grid, not from fov/n_dist: the two
            # are independent once a volume-driven grid is selected.
            dxy = r.voxel_mm
            dz = self._axial_spacing(entry, dxy) / zoom
            nm = (recon_name or "").strip() or f"{entry['name']}_{method}"
            rec = {"name": nm, "volume": vol, "spacing": (dxy, dxy, dz),
                   "source": entry["name"], "method": method,
                   "geometry": r.geometry(),
                   "info": f"{entry['name']} · {method} · {vol.shape} · "
                           f"COR {r.cor_mm:+.3f} mm"}
            if response is not None:
                rec["geometry"]["detector_response"] = response.metadata
                rec["info"] += f" · {mode}"
            if auto_lut is not None:
                rec["psf_lut_bytes"] = auto_lut
            if method == "fbp":
                rec["fbp"] = {
                    "window": window, "cutoff_nyquist": cutoff,
                    "cutoff_mm_inv": cutoff / (2.0 * r.sino_pixel),
                    "order": order, "hard_cutoff": hard,
                    "pad_mode": pad_mode, "pad_factor": pad_factor,
                    "pad_length": n_pad,
                    "interp": interp_kind, "interp_factor": interp_k,
                    "legacy_scale": legacy_scale,
                }
                rec["info"] += (f" · {window} @ {cutoff:.3g}xNyq"
                                + (f" · interp {interp_kind} x{interp_k}"
                                   if interp_kind != "none" else ""))
            if threading.current_thread() is threading.main_thread():
                self._publish_reconstruction(generation, rec, source, method)
            else:
                self._q.put(('reconstruction_ready', (generation, rec, source, method)))
            self.log(f"[{nm}] reconstruction ready: {vol.shape}, "
                     f"voxel {dxy:.3f}×{dxy:.3f}×{dz:.3f} mm")
        except CudaWorkerError as exc:
            if sweep is not None:
                raise
            self.error(exc)
        except ValueError as exc:
            if sweep is not None:
                raise
            self.error(str(exc))
        except Exception:
            if sweep is not None:
                raise
            self.error(traceback.format_exc())

    # ---- results posted by workers, handled on the GUI thread ----
    def drain(self):
        try:
            while True:
                kind, payload = self._q.get_nowait()
                self._handle(kind, payload)
        except queue.Empty:
            pass

    def _handle(self, kind, payload):
        if kind == "log":
            self.append_log(payload)
        elif kind == "error":
            self.show_error(payload)
        elif kind == "task_done":
            if self._active_task == payload:
                self._active_task = None
                self.set_busy(None)
        elif kind == "new_sinogram":
            self._register_sinogram(payload)
        elif kind == "calibration_ready":
            par, output = payload
            self.petsys.calibration = par
            self.petsys.var_cal.set(output)
            self.log(f"[CAL] calibration saved: {output}")
            self.show_info("Calibration", f"Calibration saved to:\n{output}")
        elif kind == "analytical_lut_ready":
            self.show_analytical_lut(*payload)
        elif kind == "reconstruction_ready":
            self._publish_reconstruction(*payload)
        elif kind == "sino_refresh":
            self.sino_panel.on_new()
            self.recon_panel.refresh_sino_list(select=payload)
            self.convergence_panel.refresh()
            self.show_page("sinogram")
        elif kind == "vol_refresh":
            self.recon_panel.on_new_volume()
            self.show_page("reconstruction")
        elif kind == "recon_list_refresh":
            self.recon_panel.refresh_recon_list()
            self.plot_panel.refresh_available()
            self.dicom_panel.refresh()
        elif kind == "convergence_ready":
            self.convergence_panel.show_results(payload)
        elif kind == "convergence_failed":
            self.convergence_panel.status.set("The sweep could not be completed.")
        elif kind == "listmode_ready":
            self._publish_reconstruction(self._study_generation, payload, "List mode", payload["method"])
            self.listmode_panel.result.set(payload["info"])
        elif kind == "listmode_batch_done":
            self.listmode_panel.result.set(payload)
        elif kind == "listmode_batch_status":
            self.listmode_panel.batch_status(*payload)
        elif kind == "dicom_ready":
            self.dicom_panel.export_ready(payload)
            self.log(f"[DICOM] saved series in {payload}")
        elif kind == "pseudo_complete":
            self.pseudo_panel.complete(payload)
        elif kind == "persist":
            self._save_files()
