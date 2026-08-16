# Paper 1 figure redesign contract

Backend: R only (`ggplot2`, `patchwork`, `svglite`, `cairo_pdf`, `ragg`).  Final
width is 183 mm for full-width composites and 89 mm for compact support plots.
Every quantitative panel remains bound to the existing CSV/JSON source data.

Visual language: Helvetica, 6.5--7.5 pt body text, 8 pt lowercase panel labels,
0.32 pt axes, white background, muted blue/teal/ochre/lilac/rose palette, no
rainbow maps, no repeated legends, and PDF/SVG/TIFF output.

| Current file | Core conclusion | Archetype | Revised role |
|---|---|---|---|
| `paper1_solver_verification` | Force, collision and voxel calculations meet their declared numerical tolerances. | quantitative grid | Supplementary validation; compact four-panel layout |
| `paper1_siahaan2020_orifice_validation` | The model reproduces the mean throat-passage timescale but not the weak position ordering. | quantitative comparison | Supplementary benchmark; observed/predicted pairing emphasized |
| `paper1_rescue_fig9_published_benchmark` | The packed-bed profile shape agrees, while the amplitude criterion is not met. | asymmetric comparison | Main validation composite input |
| `paper1_rescue_fig1_pore_accessibility` | Pore accessibility changes systematically with fine-particle size. | schematic-led quantitative composite | Main Fig. 1 anchor |
| `paper1_rescue_fig2_btc_matrix` | Finite-window breakthrough varies across the complete size--velocity design. | quantitative heatmap | Main Fig. 2 hero panel |
| `paper1_rescue_fig3b_wall_void_mechanism` | Outlet release is enriched near persistent wall-connected void pathways. | asymmetric mechanism composite | Main Fig. 3 anchor |
| `paper1_rescue_fig3_first_passage` | Leading release and bulk migration are distinct finite-time responses. | quantitative grid | Main Fig. 3 support |
| `paper1_rescue_fig4_descriptor_comparison` | Drag-to-weight organizes part of the response but is not a transferable scalar threshold. | quantitative comparison | Main Fig. 4 hero panel |
| `paper1_rescue_fig5a_prebreakthrough_seed_mechanism` | Leading-pathway identity evolves and is not fixed by initial position alone. | quantitative mechanism grid | Main Fig. 4 support |
| `paper1_rescue_fig5_reporting_sensitivity` | Reported breakthrough time depends on observation window and finite-count reporting level. | robustness grid | Supplementary robustness |
| `paper1_rescue_fig6_stagewise_penetration` | Size selection is amplified serially from access to entry and deep penetration. | schematic-led quantitative composite | Main Fig. 5 hero panel |
| `paper1_rescue_fig6b_equal_volume_ct` | Equal fine-solid volume produces consistent size-dependent structural response across three beds. | quantitative grid | Main Fig. 5 support |
| `paper1_rescue_fig7c_ct_resolution` | Numerical-CT conclusions are stable to voxel size and grid origin within the stated range. | robustness grid | Supplementary robustness |
| `paper1_rescue_fig7_clogging_ct` | Particle size and supplied loading jointly control pore occupation and connected-void loss. | image/field plus quantification | Main Fig. 6 hero panel |
| `paper1_rescue_fig7b_screening_clogging_pathway` | Continued admission, not fixed-domain compaction, explains the post-feed structural evolution. | time-course composite | Main Fig. 6 support |
| `paper1_rescue_fig8_breakthrough_hydraulic` | Outlet release and bed degradation are related but non-equivalent observables. | paired-response comparison | Main Fig. 7 |
| `paper1_rescue_fig10_model_form_sensitivity` | The main conclusions remain bounded under the tested force and bed-motion replacements. | asymmetric robustness composite | Main Fig. 8 |

The compressed paper will use eight main figure blocks.  The remaining validation
and sensitivity figures stay fully redrawn and move to Supplementary Information,
so evidence is preserved without forcing every check into the main narrative.
