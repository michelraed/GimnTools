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


from Gimntools.GimnRec.cuda_worker import CudaWorkerError
from Gimntools.GimnRec.reconstruct import reconstruct, sinogram_entry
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
                     detector_config=None, angles_deg=None, name=None, **entry_options):
        """Validate and register an acquisition; from a worker thread it is queued for the GUI thread."""
        entry = sinogram_entry(sino, fov_mm, sino_range_mm, source, name=name or f"{source}_{len(self.sinograms) + 1}",
                               angles_deg=angles_deg, detector_config=detector_config, **entry_options)
        if threading.current_thread() is threading.main_thread():
            self._register_sinogram(entry)
        else:
            self._q.put(("new_sinogram", entry))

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

    def run_recon(self, params, sino_name=None, recon_name=None, *, sweep=None):
        """Reconstruct a registered sinogram with the panel's options and publish the volume.

        With ``sweep`` it returns ``(rows, regions)`` for the convergence tool and lets errors
        propagate to it; otherwise errors are reported to the user.
        """
        entry = self.get_sinogram(sino_name) if sino_name else None
        if entry is None and self.sinograms:
            entry = self.sinograms[-1]
        if entry is None:
            self.error("No sinogram to reconstruct.")
            return None
        generation = self._study_generation
        try:
            result = reconstruct(entry, params, name=recon_name, sweep=sweep, log=self.log)
        except Exception as exc:
            if sweep is not None:
                raise
            self.error(exc if isinstance(exc, CudaWorkerError) else str(exc) if isinstance(exc, ValueError)
                       else traceback.format_exc())
            return None
        if sweep is not None:
            return result
        if threading.current_thread() is threading.main_thread():
            self._publish_reconstruction(generation, result, entry["source"], result["method"])
        else:
            self._q.put(("reconstruction_ready", (generation, result, entry["source"], result["method"])))
        return None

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
