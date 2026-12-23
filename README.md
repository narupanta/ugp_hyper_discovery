# Unsupervised GP regression for the discovery of hyperelastic models

Discover an interpretable hyperelastic strain-energy function, **with uncertainty**, from full-field displacements and
reaction forces. No stress measurements are needed.

1. **U-GP (unsupervised Gaussian process).** A GP prior on the strain energy is conditioned on force equilibrium and on
   the measured reactions. The result is an energy with a posterior distribution.
2. **Distillation.** The GP posterior is distilled into a parameter distribution over a library of classical terms
   (generalised Mooney–Rivlin, Ogden, fibre terms). Insensitive terms are pruned by Sobol analysis.

![Discovered models for three synthetic materials](docs/figures/discovery_median_models.png)

*Synthetic benchmarks, median run of each study. (a) Posteriors of the true terms, relative to the true value. (b) Terms
that remain although they are not in the true model. (c) Sobol indices. (d) Energy on held-out load steps.*

**Contents:** [How it works](#how-it-works) · [Installation](#installation) · [Quick start](#quick-start) ·
[Results](#results) · [Recipes](#recipes) · [Using your own data](#using-your-own-data) ·
[Repository layout](#repository-layout) · [Limitations](#limitations) · [Acknowledgements](#acknowledgements)

## How it works

```mermaid
flowchart LR
    A["Displacements +<br/>reaction forces"] --> B["U-GP fit<br/>pipeline/fit_gp.py"]
    B --> C["Export GP posterior<br/>pipeline/export_gp.py"]
    C --> D["Distil + prune<br/>pipeline/distill.py"]
    D --> E["FEM validation<br/>and plots"]
```

**Energy model.** The energy is a function of invariants, split into deviatoric and volumetric parts, with optional
fibre terms:

$$\Psi = \Psi_{\mathrm{dev}}(\bar I_1, \bar I_2) + \Psi_{\mathrm{vol}}(J) + \Psi_{\mathrm{aniso}}(\bar I_4, \bar I_6)$$

Each part is a Hilbert-space GP (HSGP), so $\Psi$ is linear in a finite set of weights $\theta$. The prior is conditioned
exactly on zero energy and zero stress in the reference state. An exact GP is available for small problems.

**Likelihood.** Because the energy is linear in $\theta$, so are the nodal forces, and the posterior is Gaussian in closed
form. For each training load step $t$:

| Degrees of freedom | Pseudo-observation | Noise |
|---|---|---|
| Free | internal force = 0 | $\sigma_{\mathrm{free},t} = s\,\lvert R_t\rvert$ |
| Loaded boundary | internal force = measured reaction $R_t$ | load-cell noise |

The scale $s$ is chosen by cross-validation on held-out reactions: the evidence cannot set it, since the free residuals
have zero targets. The kernel hyperparameters are set by maximising the evidence.

**Distillation.** A normalizing flow over the library parameters is trained to match function samples of the GP posterior
in Wasserstein distance, pruned by total-order Sobol indices, and trained again. This uses
[UQInModelDiscovery](https://github.com/narupanta/UQInModelDiscovery), included as a submodule.

## Installation

```bash
git clone --recurse-submodules https://github.com/narupanta/ugp_hyper_discovery.git
cd ugp_hyper_discovery
docker compose up -d --build
docker exec -it ugp_disc_hyperelastic bash      # opens in /home/mmdiscovery/shared
```

Already cloned without submodules? Run `git submodule update --init`.

The default image runs on the CPU. For NVIDIA GPUs, build with `docker build --build-arg USE_CUDA=cuda .`; the GPU section
in `docker-compose.yaml` is commented out. The image targets `linux/amd64`. The `scripts/*_slurm.sh` files contain
site-specific partitions, paths and mail settings: edit them before use.

## Quick start

Run everything inside the container, from the repository root.

**Full pipeline on synthetic data** (generate data → fit → distil → validate):

```bash
bash scripts/run_study.sh --mode normal \
    --recipe configs/recipes_v2/isihara_ps_incomp_biax_hsgp_residual_cv.yaml --seeds "1"
```

Add `--downstream 0` to stop after the GP fit. The FEM validation is the slow, memory-hungry part; run one job at a time
on a small machine.

**Coverage study** (do the parameter intervals contain the truth? 10 noise seeds × 5 flow initialisations by default):

```bash
bash scripts/run_study.sh --mode coverage \
    --cov_recipe configs/recipes_v2/isihara_ps_incomp_biax_hsgp_residual_cv.yaml
```

**Summary figure** of a finished run:

```bash
python3 plots/plot_discovery_summary.py --distilled_dir results/<experiment>/<seed>/distilled
```

Results are written to `results/<timestamp>_hsgp_<model>_<noise and load settings>_<geometry>/`:

```text
config.yaml          the recipe used for this run
<seed>/extracted/    GP posterior (hsgp_posterior.npz), metrics, plots
<seed>/distilled/    parameter samples, sensitivities, plots
<seed>/fem_validation/
```

## Results

EC<sub>95</sub> is the share of points inside the model's 95% interval; the target is 95%.

### Synthetic benchmarks

Biaxially stretched block, incompressible plane stress, 10 training load steps; noise settings `disp_noise: 1e-4` and
`load_noise: 0.01`. Strain-energy accuracy on held-out load steps, mean ± std over 50 distilled models (10 noise seeds ×
5 initialisations) and 10 GP fits per material:

| Material | Model | Relative error (%) | R² | EC<sub>95</sub> (%) |
|---|---|---|---|---|
| Neo-Hookean | U-GP | 0.28 ± 0.10 | 0.9996 ± 0.0007 | 99.1 ± 2.8 |
| | Distilled | 0.32 ± 0.20 | 0.9996 ± 0.0004 | 99.9 ± 0.2 |
| Isihara | U-GP | 0.41 ± 0.12 | 0.9989 ± 0.0009 | 91.0 ± 12.3 |
| | Distilled | 0.55 ± 0.24 | 0.9991 ± 0.0008 | 97.4 ± 2.1 |
| Anisotropic (two fibre families) | U-GP | 2.19 ± 1.78 | 0.9848 ± 0.0191 | 85.5 ± 11.9 |
| | Distilled | 2.63 ± 1.89 | 0.9914 ± 0.0123 | 93.8 ± 6.3 |

Term recovery, pooled over runs and candidate terms:

| Material | True terms: 95% interval contains the true value | Absent terms: filtered out |
|---|---|---|
| Neo-Hookean | 50 / 50 (100%) | 200 / 250 (80%) |
| Isihara | 132 / 150 (88%) | 95 / 150 (63%) |
| Anisotropic | 162 / 200 (81%) | 250 / 300 (83%) |

The weak spot is the small higher-order term $C_{30}$. It is filtered out in only 14% of the Neo-Hookean runs and 20% of
the Isihara runs, although its value stays small: the upper bounds average 0.005 and 0.011.

![Discovery summary for the Isihara material](docs/figures/discovery_summary_isihara.png)

*Isihara, median run: parameter posteriors, energy parity, and energy along six standard deformation modes. Shaded
orange: states outside the GP's training data.*

### Experimental rubber data

DIC tests of Flaschel et al., trained on two specimens, TTf (a plate with holes) and UT (uniaxial tension). The others
(TTa–TTe and PS, pure shear) are not training data. Results below are for **one run** with an Ogden library, which keeps
four Ogden terms, and 2% reaction noise.

![Nominal stress in UT and PS](docs/figures/exp_ut_ps_stress.png)

*Nominal stress (MPa) along ideal UT and PS paths. "GP" in this figure and the next is the U-GP.*

| Test | Model | R² | Mean relative error (%) | EC<sub>95</sub> (%) |
|---|---|---|---|---|
| UT (training) | U-GP | 0.9807 | 3.8 | 50 |
| | Distilled | 0.9816 | 3.7 | 100 |
| PS | U-GP | 0.9880 | 4.1 | 79 |
| | Distilled | 0.9865 | 5.6 | 85 |

![Reaction forces of all specimens](docs/figures/exp_reaction_forces.png)

Reaction-force error $\mathcal{L}^2 = 100 \sum (F^{\mathrm{model}} - F^{\mathrm{exp}})^2 / \sum (F^{\mathrm{exp}})^2$ (%),
computed from the measured displacement fields. EUCLID is evaluated the same way, with its published coefficients:

| Model | TTa | TTb | TTc | TTd | TTe | TTf* | UT* | PS |
|---|---|---|---|---|---|---|---|---|
| U-GP | 0.322 | 1.046 | 0.953 | 0.079 | **0.112** | **0.012** | 0.009 | 0.156 |
| Distilled | 0.359 | 0.941 | 0.945 | **0.036** | 0.336 | 0.092 | **0.008** | 0.113 |
| EUCLID | **0.114** | **0.438** | **0.482** | 0.183 | 0.167 | 0.025 | 0.146 | **0.076** |

\* Training specimen. No model wins everywhere: EUCLID is best on TTa–TTc and PS, the U-GP or the distilled model on TTd,
TTe, TTf and UT.

![Displacement prediction on TTf](docs/figures/exp_displacement.png)

*FEM with the distilled model on TTf, with the measured DIC displacements prescribed at the two ends. R² = 0.9976 and
2.98% mean relative error at the final step, against 0.9976 and 3.01% for EUCLID. TTf is a training specimen.*

<details>
<summary>Calibration of the UT / PS stress predictions</summary>

![Calibration curves](docs/figures/exp_calibration.png)

The U-GP intervals are too narrow (below the diagonal). The distilled model is closer to the diagonal on both tests; its
UT intervals are too wide.

</details>

> [!NOTE]
> The experimental results are a single seed. The 2% reaction noise was set by hand, and this run was picked after
> comparing several, so PS is not a blind test. The committed recipes are starting points and differ from the runs
> above; see [Recipes](#recipes).

## Recipes

A recipe is one YAML file in `configs/recipes_v2/` that sets the material or data set, load steps, noise, GP and library.
Some useful keys:

| Key | Meaning |
|---|---|
| `train_load_steps_indices`, `val_load_steps_indices` | training and held-out load steps |
| `hsgp_force_noise_rel` | free-residual scale $s$; `0` = cross-validate |
| `hsgp_cv_folds`, `hsgp_cv_tol` | folds; plateau rule (nats) |
| `reaction_noise_rel`, `hsgp_reaction_noise_cv` | relative load-cell noise; candidate values to cross-validate with $s$ |
| `hsgp_num_basis_dev`, `hsgp_box_factor` | HSGP resolution and box size |
| `distilled_material_model` | `gmr_dev`, `ogden_dev`, `gmr_ogden_dev`, … |
| `gmr_order` | highest order of the GMR terms (default 3) |
| `dev_params_disabled` | GMR terms to leave out, by index |
| `sobol_threshold` | pruning threshold |

Any `--hsgp_*` option of `pipeline/fit_gp.py` can override a recipe when calling `scripts/run_hsgp_pipeline.sh`; the
docstring of `fit_gp.py` lists them all.

Main settings of the reported runs that differ from the committed recipe:

| Result | Closest recipe | Settings used |
|---|---|---|
| Neo-Hookean | `nh2_hsgp_residual_cv` | $C_{10}=1.5$, incompressible plane stress, `target_load_true_top: 1.0`, `load_noise: 0.01` |
| Isihara | `isihara_ps_incomp_biax_hsgp_residual_cv` | `disp_noise: 1e-4`, 16 basis functions, box factor 8, `gmr_dev`, 128 random states |
| Anisotropic | `aniso2f_hsgp_residual_cv` | `load_noise: 0.01`, 16 basis functions, `hsgp_cv_tol: 0`, $C_{30}$ and $C_{03}$ enabled |
| Experimental | `ttf_ut_hsgp_residual_cv` | `ogden_dev`, `reaction_noise_rel: 0.02`, 16 basis functions, `hsgp_sigma_cap: 10`, `ogden_fixed_alpha_stage: 0`, random states |

## Using your own data

The experimental data is not part of this repository. Place the raw DIC folders in `dataset/experiment/` and convert them:

```bash
python3 -m dataset.convert_ttc_to_pipeline_npz \
    --exp_dir dataset/experiment/TTf/TTf/dataset_600_steps \
    --steps 300 600 1000 1300 1600 1900 2200 2500 2800 3000 3300 3600 3900 4200 4500 4800 5100 5400 5700 6000 \
    --assumption incompressible_plane_stress \
    --out_name ttf_20_steps_ps_incomp.npz --mesh_out mesh/ttf_dic_mesh.npz
```

Then set `dataset_path` (or a list of `experiments`) in a recipe, with `material_model_name: experimental` and
`has_ground_truth: false`. Reactions in these data sets are force **per unit thickness** (N/mm); the specimens are 2.5 mm
thick. `.agents/skills/add_dataset_parser/SKILL.md` describes how to add another format.

## Repository layout

| Folder | Contents |
|---|---|
| `core/` | GP, inference, mechanics, material and candidate libraries |
| `pipeline/` | the steps: `fit_gp.py`, `export_gp.py`, `distill.py` |
| `scripts/` | entry points; start with `run_study.sh` |
| `configs/recipes_v2/` | recipes |
| `validation/` | FEM validation, coverage study |
| `plots/` | figures and tables |
| `dataset/`, `mesh/` | data generation and conversion, meshes |
| `UQInModelDiscovery/` | distillation (submodule) |

To add a material, subclass `BaseMaterialModel` in `core/material_models.py`, implement only `psi(F)` and register it with
`@register_material("name")`. Stresses come from automatic differentiation. Use 64-bit JAX throughout.

Figures are saved as PDF; some plotting scripts also write PNG, and `SAVE_PNG=1` turns it on for the rest.

## Limitations

- **U-GP intervals on the experimental data are too narrow**, and the GP is unreliable outside its training states.
- **Spurious terms:** small higher-order terms often survive pruning.
- **Physics:** objectivity, isotropy (or the given fibre symmetry) and the stress-free reference are built in.
  Polyconvexity, non-negativity and growth conditions are not enforced.

## Acknowledgements

- Distillation: [UQInModelDiscovery](https://github.com/narupanta/UQInModelDiscovery), Anton et al.,
  *Uncertainty quantification in model discovery by distilling interpretable material constitutive models from Gaussian
  process posteriors*, [arXiv:2510.22345](https://doi.org/10.48550/arXiv.2510.22345) (GPL-3.0).
- Experimental data and EUCLID reference models: Flaschel et al.
