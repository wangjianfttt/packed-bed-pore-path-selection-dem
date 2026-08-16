# Open-outlet rescue evidence audit

## Evidence status

- Complete 5 x 5 baseline cases: 25/25.
- Breakthrough definition: cumulative unique type-2 particle centres crossing x = 45 mm.
- The downstream 5 mm region is an observation buffer ending at an open removal boundary; it is not part of the packed bed.
- BTC is normalized by the intended 3000 injected fine particles.

## Mechanistic descriptor comparison

- Force-ratio-only LOOCV RMSE: 0.000754719.
- Best tested descriptor: `force_plus_geometry` with LOOCV RMSE 0.000169935.
- Force-ratio-only held-out-size-level RMSE: 0.000873272.
- Force-ratio-only held-out-velocity-level RMSE: 0.00115989.
- Independent-bed transfer RMSE for the best model: 0.000124226.
- The comparison tests whether Fd/W alone is sufficient; it does not treat force balance as new physics.

## Stochasticity and finite-window checks

- Release-seed summary rows: 1.
- Independent-packing summary rows: 3.
- Observation-window summary rows: 3.
- Small replicate counts are reported as mean, standard deviation, and full range; no population-level uncertainty is claimed.

## Interpretation boundary

The coarse pore-loading ratio in the transport audit is only a geometric volume proxy. A statement about macroscopic clogging still requires voxel-connectivity or pressure-drop evidence and must not be inferred from this proxy alone.
