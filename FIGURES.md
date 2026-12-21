# Paper figures: how each one is made

Commands run from the repository root with the pinned `requirements.txt`
(Python 3.12). Several figure scripts refuse to overwrite an existing
output, so move or rename the shipped file first (or pass a new output
stem) to regenerate it. The `round2_*` scripts overwrite their JSON
outputs in place. The paper uses copies of these files under its own names.

| Paper file | Command | Output |
|---|---|---|
| `overview_hadronic_v4.pdf` (Fig. 1) | `PYTHONPATH=. python scripts/fig_overview_hadronic.py OUTDIR` (heat-map panel `W_q.png`), `PYTHONPATH=. python scripts/fig_overview_heavyhex.py OUT.tex --hex` (chip panel), then `pdflatex figures_src/overview_hadronic_v4.tex` | `figures_src/overview_parts/`, `overview_hadronic_v4.pdf` |
| `spectrum_an27_r3.pdf` (Fig. 2) | `PYTHONPATH=. python scripts/round2_mstar.py`, `PYTHONPATH=. python scripts/round2_spectrum_bands.py`, then `PYTHONPATH=. python scripts/fig_spectrum_an27_r3.py` | `data/fig_spectrum_an27_r3.pdf` |
| `circuit_schematic_BPhi.pdf` (Fig. 3) | `pdflatex figures_src/circuit_schematic_BPhi.tex` | `circuit_schematic_BPhi.pdf` |
| `hw_vac_combined_t35.pdf` (Fig. 4) | `PYTHONPATH=.:scripts python scripts/kingston_vac_tensor_direct_t35b.py`, then `PYTHONPATH=.:scripts python scripts/fig_vac_combined_t35b.py data/kingston_j1vac_2026-12-20/fig_vac_combined_t35b_lg2` | `data/kingston_j1vac_2026-12-20/fig_vac_combined_t35b_lg2.pdf` |
| `hw_j0vac_kingston_q_sym_sy.pdf` (Fig. 5) | `PYTHONPATH=.:scripts python scripts/kingston_vac_j0_sym.py data/kingston_j1vac_2026-12-20/fig_j0vac_sym_sy` | `data/kingston_j1vac_2026-12-20/fig_j0vac_sym_sy.pdf` |
| `hw_vac_tensor_direct_t35.pdf` (Fig. 6) | `PYTHONPATH=.:scripts python scripts/kingston_vac_tensor_direct_t35b.py` | `data/kingston_j1vac_2026-12-20/fig_vac_tensor_direct_zc00_t35b.pdf` |
| `hw_sigma_term_nt_lg.pdf` | `PYTHONPATH=. python scripts/hw_sigma_term_nt_lg.py` | `data/hw_sigma_term_nt_lg.pdf` |
| `hwsf_figure_a_labels_lg.pdf` | `PYTHONPATH=. python scripts/hw_sq_figure_panel_a_labels_lg.py` | `data/hwsq_figure_a_labels_lg.pdf` |
| `hw_t3_slices_nt_lg.pdf` | `PYTHONPATH=. python scripts/hw_t3_figure_nt_lg.py` | `data/hw_t3_slices_nt_lg.pdf` |
| `hw_packet_combined_r3_lg.pdf` | `PYTHONPATH=. python scripts/fig_packet_combined_r3_lg.py` | `data/fig_packet_combined_r3_lg.pdf` |
| `synthesis_combined_1col_lin.pdf` (App. B) | `PYTHONPATH=. python scripts/synthesis_combined_1col_lin.py` | `data/synthesis_combined_1col_lin.pdf` |

Figure numbers follow the current draft and may shift.

The Kingston vacuum figures (Figs. 4 to 6) read the per-shot bits in
`data/hw/runs/kingston/2026-12-20/raw/` (one `htq_bits_<job>.npz` per job:
job id, backend, and a uint8 shots-by-qubits array per pub) through
`scripts/kingston_j1vac_t35b_common.py` and `scripts/kingston_j1vac_tensor.py`.
The job records are in `data/hw/runs/kingston/2026-12-20/jobs/`.

Supporting numbers quoted in the text that come from the `round2_*` and
`round3_*` studies are produced by the scripts of the same name in
`scripts/`, with outputs `data/round2_*` and `data/round3_*`.
