# Packed-bed pore-path selection DEM

Code, processed data and verification records for the manuscript:

**Serial pore-path selection separates fine-particle breakthrough from
packed-bed structural response**

This repository contains the lightweight, paper-specific material used to
analyse fine-particle transport through gas-swept packed beds with DEM. The
study separates static pore accessibility, finite-time entry and breakthrough,
and loading-driven changes in connected void space.

## Contents

- `scripts/`: analysis, verification and figure-generation scripts.
- `configs/`: simulation and analysis configurations.
- `processed_data/`: manuscript-level CSV, JSON and Markdown results.
- `raw_data/initial_beds/`: the three accepted packed-bed initial states.
- `manifests/`: the unique-run manifest.
- `verification/`: numerical checks, evidence summaries and provenance records.

Remote job-control scripts, solver executables, internal reviewer records and
machine-specific credentials are intentionally excluded. The manuscript,
supplementary information, compiled PDFs and publication figures are also not
distributed through this code-and-data repository.

## Reproduction boundary

The repository provides the processed data and paper-specific code needed to
inspect the reported calculations and regenerate the analysed quantities. Full
DEM trajectory and restart archives are not stored on GitHub because of their
size. They are available from the corresponding author on reasonable request.

The LIGGGHTS-INL executable is third-party software and is not redistributed.
Its tested runtime information and executable hashes are recorded under
`verification/numerical_and_source_checks/`.

## Environment

Python 3.10 or newer is recommended. The analysis scripts primarily use NumPy,
Pandas, SciPy, Matplotlib and PyYAML. Final figures were generated with R; the
tested R package requirements are listed in
`configs/r_runtime_requirements.json`.

To inspect available command-line options for a script, run, for example:

```bash
python scripts/check_paper1_submission_gate.py --help
```

## Citation

Please cite the associated manuscript. Machine-readable citation metadata is
provided in `CITATION.cff`.

## Contact

Jian Wang: `wjfttt@mail.ustc.edu.cn`
