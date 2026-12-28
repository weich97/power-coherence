# Non-learning baseline definitions

The synthetic comparison evaluates BF, BF-DR, DAMAS-PGD, CLEAN-SC and four
fitting comparators implemented for this study. The latter are not standard
reproductions of sparse Bayesian learning or MACS. The current manuscript
defines their objectives and updates in Appendix D.1.

- **Sparse-CF:** nonnegative diagonal-covariance least squares on off-diagonal
  microphone entries, with L1 penalty 0.05 and 80 accelerated proximal updates.
- **Reweighted-CF:** the same loss with four warm-started, 40-update weighted
  solves. Between solves, set u_i=1/(x_i/m+0.02) and w_i=u_i/mean(u), using the
  positive-entry median m, floored at 1e-12 (or 1 if none is positive).
  The first solve has unit weights.
- **LowRank-CF:** a random complex rank-four factor, optimized for 40 Adam
  updates at 0.06 against the full-CSM best-scaled relative residual.
- **Gridless-CF:** six uncorrelated monopoles with continuous scan-plane
  positions and positive powers, fitted for 60 Adam updates at 0.06 to an
  off-diagonal residual. Initialization uses the top six Sparse-CF entries.
  Gaussian rasterization is used only to evaluate source maps.

The reweighting principle follows Candes, Wakin and Boyd,
*Enhancing Sparsity by Reweighted L1 Minimization* (2008),
[doi:10.1007/s00041-008-9045-x](https://doi.org/10.1007/s00041-008-9045-x).
Median scaling, unit-mean weights and finite nonnegative inner solves define
the adaptation here. No Bayesian evidence optimization is performed.

Yardibi et al., *A covariance fitting approach for correlated acoustic source
mapping* (2010), [doi:10.1121/1.3365260](https://doi.org/10.1121/1.3365260),
is related work on MACS, not an implementation citation for these comparators.

## Historical identifiers and metric correction

Frozen protocol/result keys and the function name
sparse_bayesian_covariance_fit retain the historical SBL-CF identifier.
These immutable records describe Reweighted-CF, not a Bayesian algorithm.
Presentation code maps the old key to the corrected name.

Original Gridless-CF records stored the off-diagonal fitting residual under
csm_rel_error. The current figure and tables instead use full-matrix
evaluation of the same fitted sources:
min over a >= 0 of ||C - a C_hat||_F / ||C||_F.
The correction is additive. Original results remain unchanged.

From code/ai_damas_project_v2, the correction entry points are:

    python scripts/correct_gridless_csm_evaluation.py run --seed N
    python scripts/correct_gridless_csm_evaluation.py aggregate
    python scripts/verify_gridless_csm_correction.py

Use only the eight seeds already bound in the correction protocol. Existing
outputs are never overwritten. The replay refuses changed observation
hashes, changed original fitting settings or discrepant historical metrics.
The verification command reconstructs steering matrices independently with
NumPy from the retained continuous positions and powers, without refitting.
Re-running original uncorrected aggregators does not produce corrected tables.
Current presentation entry points are release/build_iclr_core_evidence.py
and release/build_corrected_baseline_tables.py.
