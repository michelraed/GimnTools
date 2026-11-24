# Changelog

## Unreleased

- **Breaking:** `calibration.load_calibration` rejects a file missing `dx_cor_mm`, `dy_cor_mm` or `phi_offset_deg`, or holding a non-finite value. A misspelled key previously meant a silent zero correction. Write `0.0` explicitly for no correction.
- **Breaking:** `coincidence_to_lor` returns `(sinogram, None)` unless `return_events=True`; the per-event DataFrame cost 24 bytes per event and no pipeline used it.
- GUI ROI FWHM now uses the shared `quality_metrics.fwhm_by_bins(baseline="zero", parabolic_peak=True)`; `roi_box_mask`/`roi_metrics` moved to `quality_metrics`.
- `reconstruct_petsys --rays-per-bin` rejects invalid values (as `reconstruct_gate` already did) instead of silently using `auto`.
- Removed unused `conf.py`, `sinogramer.generateRsectorAngle`, `Sinogramer.get_slice_seg`, `data_loaders.get_coincidence_loader`/`get_pipeline_functions` and `utils.salvar_reconstrucoes_mhd`.
- Tk GUI tests are skipped when `tkinter` is unavailable.

## 2.1.0

- Added optional depth-of-interaction modeling and spatially varying PSF for MLEM and OSEM in PETSYS and GATE.
- Added GUI and CLI controls, LUT validation, and detector response provenance in exports.
- Added synthetic numerical verification and a point-source benchmark. Scanner-specific validation requires independent calibration data.

## 2.0.0 — Public release

- Unified PyPI distribution name: `GimnTools` (previous internal distribution name `GimnToolsV2`).
- The importable namespace remains `Gimntools.GimnRec` (case-sensitive on Linux).
- **Breaking change:** GimnTools 2.0.0 targets preclinical PET reconstruction (PETSYS/GATE). It does not preserve the complete `GimnTools.ImaGIMN` API from PyPI version 1.0.0.0. Users requiring older APIs should pin `GimnTools==1.0.0.0`.
- Numerical, statistical and geometrical fixes described in the 0.4.3 development changelog.
- Scanner-specific experimental validation is pending.


## 0.4.3 — 2026-10-15 — revisão estatística, geométrica e de integridade

- Separação explícita dos prompts e do fundo aditivo no MLEM/OSEM. `--background-scale` obrigatório na CLI PETSYS.
- Calibração COR e encoder integrada à geometria, sem alterar bins medidos de EM. A função de reamostragem angular auxiliar agora respeita a paridade de 180 graus.
- Rebin radial e suavização angular limitados ao ramo FBP (CLI PETSYS/GATE, GUI); nova seleção real de algoritmos em PETSYS.
- Correção da grade retangular de SiPMs e do mapeamento CrystalID parametrizado; suporte a `runID` não consecutivo no GATE.
- Regras estritas para dimensões de hardware, intervalos de energia e parâmetros inválidos.
- Metadados NPZ sem objetos serializados. Para abrir: `np.load(..., allow_pickle=False)` e `json.loads(str(f['geometry_json']))`. **Incompatibilidade intencional** com o antigo formato NPZ `geometry` de objeto Python.
- Métricas FWHM cartesiana e em eixos principais separadas.
- Isolamento mais robusto de aquisições e resultados assíncronos da GUI; importação sob demanda de dependências ROOT e SimpleITK.
- Regressões expandidas e documentação de escopo científico.

**Avisos de compatibilidade**: novos resultados iterativos podem diferir materialmente dos anteriores, em especial com fundo, interpolação, suavização e offsets calibrados. Essa diferença é intencional. Reprocessar datasets anteriores e registrar versão, flags, calibrações e parâmetros antes de comparar valores.

## <= 0.4.2

Código de base distribuído anteriormente pelo projeto. Ver documentação no histórico original.
