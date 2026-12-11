![Three-dimensional emergence of a coherent multiarched magnetic system, with synchronized photospheric radial field](figures/multiarched_emergence.gif)

*Conceptual animation inspired by the article: a single bent magnetic system rises through a curved photosphere, with two low left-hand arches and a closely aligned high/low pair on the right. The red/blue radial-field patches are computed from the same moving geometry; the inset shows their evolution from above. This is an illustrative, normalized-field model, not an observed magnetogram or an MHD simulation. [Animation method and source](figures/README.md#emergence-animation).*

# Subsurface Magnetic Connectivity in Super Active Region 13664

Research code for studying the sequential emergence and subsurface connectivity of multiple bipolar pairs in NOAA AR 13664 using Solar Dynamics Observatory (SDO) observations. The workflow combines HMI vector magnetograms, helicity and winding diagnostics, coronal nonlinear force-free field (NLFFF) extrapolation, and Solenoidal Kinematic-Stack Reconstruction (SoKS). Together with the synchronized flux evolution of separated subregions, the analysis supports a coherent multiarched magnetic system, including an anti-Hale bipolar pair.

Associated article: **Rui Zhuo, Jiansen He, Chuanpeng Hou, and Liping Yang, “Subsurface Magnetic Connectivity of Multiple Bipolar Pairs in Super Active Region 13664: Evidence for a Coherent Multiarched Flux System,” The Astrophysical Journal Letters, 1013, L5 (2026).** [Read the PDF](paper/Zhuo_et_al_2026_ApJL_1013_L5.pdf) · [DOI](https://doi.org/10.3847/2041-8213/aec135)

## Scientific workflow

1. **Prepare observations.** Obtain SDO/HMI SHARP vector magnetograms for ARs 13664/13668, place them on a common spatial grid, and examine the sequential emergence of the identified bipolar pairs.
2. **Measure surface evolution.** Track unsigned magnetic flux in selected subregions and compare emergence episodes. Use DAVE4VM velocities and ARTop to investigate accumulated magnetic helicity and winding.
3. **Reconstruct the corona.** Use the photospheric vector field as the boundary for NLFFF extrapolation and inspect the coronal connectivity.
4. **Construct the subsurface stack.** Assign later magnetograms to depths according to `z = -v_em (t - t0)`, with positive z directed outward. The component convention is `Bx = Bphi`, `By = -Btheta`, and `Bz = Br`.
5. **Apply the solenoidal projection.** Solve `Laplacian(psi) = div(B_raw)` and calculate `B_clean = B_raw - grad(psi)`. The mixed boundary solver imposes a homogeneous Neumann condition at the photosphere and homogeneous Dirichlet conditions on the other five faces; finite differences retain signed coordinate spacings.
6. **Inspect connectivity and field modification.** Select field-line seeds, juxtapose the independently reconstructed coronal and subsurface fields, and quantify component, strength, and direction changes on the common interior grid.

SoKS is a kinematic reconstruction conditioned on the emergence-speed assumption. It does not explicitly reconstruct horizontal advection, expansion, deformation, or intrinsic evolution; the observations support the proposed connectivity but do not determine it uniquely. The figures below are published reference results, not outputs of a newly executed full observation pipeline.

## Repository layout

```text
.
├── *.py, *.ipynb, cal_series_hf.pro   # Research analysis and visualization
├── poisson-master/                  # Grid operators and Poisson solvers
├── NLFFF_opti/                      # Coronal extrapolation toolkit
├── ARTop-main/                      # Helicity/winding pipeline and C++ sources
├── hmi-clean-ls/                     # HMI Doppler preprocessing toolkit
├── tests/                           # Analytic coordinate/operator checks
├── paper/                           # Published article PDF
├── figures/                         # Five figures extracted from the article
├── references/paper.bib              # Article citation
├── CITATION.cff                     # GitHub citation metadata
└── requirements.txt                # Python analysis dependencies
```

The repository contains source code and selected publication assets. Raw observations, large reconstructed volumes, compiled libraries, notebook outputs, and bulk movie/frame exports are kept outside the source distribution. Third-party source directories retain their own attribution and license files.

## Requirements

Use **Python 3.10 or later** with NumPy, SciPy, pandas, Matplotlib, Astropy, SunPy, DRMS, PyVista/VTK, Plotly, Pillow, and Requests. Notebook use additionally requires Jupyter and ipympl; PyVista HTML export uses Trame, and MP4 generation uses OpenCV. Install the listed dependencies in an isolated environment:

```bash
python -m pip install -r requirements.txt
python tests/test_signed_coordinates.py
```

The dependency file is a compatibility-oriented starting point, not a lockfile for every optional toolkit. The analytic tests cover ascending and descending z coordinates, a known linear divergence, a solenoidal field, Poisson projection, and boundary preservation; they do not reproduce the paper's observational results.

ARTop additionally needs a C++ compiler with OpenMP and BLAS/LAPACK; consult [its build instructions](ARTop-main/README.md). IDL procedures require IDL and the solar-analysis routines they call, including SolarSoft `read_sdo` and the relevant helicity-flux procedures. Optional packages and platform requirements are documented in [NLFFF_opti](NLFFF_opti/README.md) and [hmi-clean-ls](hmi-clean-ls/README.md).

## Data and configuration

SDO/HMI observations are publicly available from [JSOC](http://jsoc.stanford.edu/). The study uses SHARP patch **11149** covering ARs 13664/13668, including `hmi.sharp_cea_720s` products at 12-minute cadence. Download the matching `Br`, `Bt`, and `Bp` segments for vector-field analysis, plus Dopplergrams or other products required by the selected auxiliary script. The article describes the event selection and timing; the stacking notebook uses 2024 May 5 00:00 to May 8 16:36, with an example emergence speed of 0.5 km/s.

These are editable research scripts, not a single command-line pipeline. Set paths, observation times, spatial cuts, sparse factors, and plotting choices in each script's settings or the notebook's initial configuration cells before running. Existing `E:/Research/...` paths identify the author's local datasets and must be replaced on another machine. The downloader requires a fresh JSOC export directory; export URLs are temporary.

- `reconstruction_files.py` defines the result root and shared filenames; `combined_field_common.py` defines the subsurface CSV, NLFFF FITS, grid shapes, spatial calibration, normalization, and seed tables.
- The stacking notebook illustrates the computation and has CSV export lines that must be enabled after choosing output paths. The mixed solver reads a cropped raw CSV with `xx, yy, zz, Bx_cut, By_cut, Bz_cut`, in C-order on the configured `(nx, ny, nz)` grid. Its example shape is `(257, 171, 149)`; verify it against the actual spatial cut.
- `poisson-master/solve_divergence_mixed_bc.py` writes `potential_vel.0p5.sparse.3.csv`, `field_clean_vel.0p5.sparse.3.csv`, and solver metrics in its configured final output directory. Clean-field columns are `xx, yy, zz, Bx, By, Bz`; potential columns are `xx_cut, yy_cut, zz_cut, psi`. Set `OVERWRITE_OUTPUT` deliberately when rerunning.
- Coordinates are in km, field components in G, and divergence in G/km. Arrays use `(x, y, z)` axis order; underground z decreases with increasing stack index. Boundary positions without a one-sided difference are represented by NaNs and are excluded from common-interior diagnostics.
- Generate candidate seeds with `plot_seed_point_candidates.py`, edit the selected seed CSV, and run `plot_selected_field.py`. The upper and lower domains are independently reconstructed and displayed together; the plot does not constitute a single equilibrium solution across the photosphere.
- Set the `NASA_API_KEY` environment variable for optional NASA DONKI event queries; the default `DEMO_KEY` has limited capacity.
- Some exploratory scripts use older filenames or independent Doppler/CHASE datasets. Check their input schemas before running them; they are not prerequisites for the core SoKS workflow.

## Code guide

| Code | Function |
| --- | --- |
| [render_emergence_animation.py](render_emergence_animation.py) | Renders a curved photospheric cutaway and a coherent multiarched system rising through it. It computes the signed radial-field map from the same moving filament geometry and assembles the frames into the README GIF. |
| [calc_buoyancy_instability.ipynb](calc_buoyancy_instability.ipynb) | Explores magnetic buoyancy diagnostics from reconstructed field volumes. It provides an auxiliary notebook for inspecting instability-related quantities rather than a required SoKS stage. |
| [calc_field_twisting.py](calc_field_twisting.py) | Loads planar field components and evaluates their rotational structure. It smooths maps and compares magnetic or velocity-field twisting through two-dimensional curl diagnostics. |
| [cal_series_hf.pro](cal_series_hf.pro) | Computes helicity and energy-flux time series from SHARP Br, Bt, and Bp sequences in IDL. It requires the external solar-analysis routines called in the procedure and a configured HARP input directory. |
| [check_reconstructed_field.py](check_reconstructed_field.py) | Reads a saved reconstruction and inspects field slices. It helps examine the spatial structure and consistency of the stacked volume. |
| [combined_field_common.py](combined_field_common.py) | Loads the subsurface CSV and coronal NLFFF FITS volumes with their spatial and field-strength calibrations. It shares seed-table paths and scene styling between candidate and selected-field plots. |
| [correction_metrics.py](correction_metrics.py) | Compares raw and cleaned field quantities over the common interior volume and field-strength selections. It writes component, strength, inclination, and wrapped-azimuth error summaries for the configured solutions. |
| [disambiguation.py](disambiguation.py) | Retrieves HMI vector-field products and resolves the azimuth ambiguity using the selected method. It transforms CCD-frame vectors into heliographic components for subsequent analysis. |
| [divergence_cleaning_slice.py](divergence_cleaning_slice.py) | Builds horizontal-slice comparisons of raw and cleaned fields. It reports component, strength, direction, and divergence statistics using signed coordinate spacings. |
| [divergence_cleaning_vertical.py](divergence_cleaning_vertical.py) | Computes full-volume field-modification metrics and vertical-slice comparisons. It produces component and orientation panels with configurable plane selection, color scaling, and output settings. |
| [download_SHARP_fits.py](download_SHARP_fits.py) | Downloads SHARP FITS segments from a configured JSOC export directory. Set a current export URL and the requested date, time, and segment selections before running it. |
| [draw_sketch_braid_emerge.py](draw_sketch_braid_emerge.py) | Draws illustrative flux-emergence and braiding geometries. It uses shared three-dimensional drawing primitives to distinguish the physical configurations. |
| [draw_sketch_winding_helicity.py](draw_sketch_winding_helicity.py) | Creates schematic magnetic structures illustrating winding and helicity. It supports the conceptual interpretation of the surface topology diagnostics. |
| [field_projection_matplotlib.py](field_projection_matplotlib.py) | Projects the original three-dimensional streamline centerlines onto boundary maps. It exports Matplotlib top and front views without recomputing the traced field lines. |
| [get_HMI_vector_field.py](get_HMI_vector_field.py) | Fetches a selected HMI vector-field record and applies azimuth disambiguation. It saves the transformed spherical components for local inspection and downstream use. |
| [image2gif.py](image2gif.py) | Combines an ordered image sequence into an animated GIF. Configure the source directory, frame duration, and output filename for the chosen result series. |
| [image2mp4.py](image2mp4.py) | Encodes an image sequence into an MP4 movie with OpenCV. Configure the frame directory and video parameters before exporting an evolution animation. |
| [plot_colorbar.py](plot_colorbar.py) | Exports standalone Br and field-strength colorbars. It shares the field visualization color conventions for assembling publication panels. |
| [plot_combined_field.py](plot_combined_field.py) | Provides a short entry point to the selected coronal/subsurface field visualization. It delegates to plot_selected_field.py and uses that script’s configuration. |
| [plot_divergence_cleaning.py](plot_divergence_cleaning.py) | Configures the cleaning diagnostics and supplies grid-loading and signed-divergence helpers. It runs the vertical comparison workflow and can produce metrics without rendering figures. |
| [plot_Doppler_clean.py](plot_Doppler_clean.py) | Matches processed Doppler maps to observation times. It plots the cleaned maps for comparison with the original observations. |
| [plot_Doppler_distribution.py](plot_Doppler_distribution.py) | Examines distributions of Doppler measurements from matched files. It supports checks of the velocity correction and the resulting statistical distribution. |
| [plot_field_current.py](plot_field_current.py) | Calculates magnetic curl and related current diagnostics on a saved field volume. It visualizes the derived structure and checks the divergence of the curl. |
| [plot_flux_correlation.py](plot_flux_correlation.py) | Reads subregional magnetic-flux time series and compares their variations. It plots correlations and fitted regression relationships for the selected intervals. |
| [plot_helicity_winding.py](plot_helicity_winding.py) | Loads helicity and winding series and plots their temporal accumulation. It can add flare and CME context from the event information used by the script. |
| [plot_HIS_map.ipynb](plot_HIS_map.ipynb) | Inspects CHASE/HIS maps and their alignment with HMI observations. This auxiliary notebook requires separate HIS data and is not needed for the main SoKS reconstruction. |
| [plot_HMI_Dopplergram.py](plot_HMI_Dopplergram.py) | Displays a selected HMI Dopplergram using SunPy. It provides a quick inspection of the line-of-sight velocity map. |
| [plot_HMI_field.py](plot_HMI_field.py) | Loads and displays HMI magnetic-field information with solar-coordinate metadata. It provides maps for inspecting the vector-field components and their spatial context. |
| [plot_HMI_magnetogram.py](plot_HMI_magnetogram.py) | Displays a full-disk HMI magnetogram. It supplies an overview of the active-region location and photospheric magnetic context. |
| [plot_magnetic_flux.ipynb](plot_magnetic_flux.ipynb) | Builds a time sequence of SHARP radial-field maps and measures magnetic flux in selected regions. It plots unsigned-flux evolution and includes an optional CSV export for subsequent correlation analysis. |
| [plot_NLFFF_field.py](plot_NLFFF_field.py) | Loads a coronal NLFFF field and visualizes its three-dimensional structure. It uses the shared boundary-plane and streamline plotting functions. |
| [plot_reconstructed_field.py](plot_reconstructed_field.py) | Visualizes a saved subsurface field volume. Its input switch selects the raw stack or cleaned field and requires a matching grid shape and filename. |
| [plot_seed_point_candidates.py](plot_seed_point_candidates.py) | Generates deterministic candidate field-line seeds and an editable seed table. It exports individual previews to support the selection of representative structures. |
| [plot_selected_field.py](plot_selected_field.py) | Reads the selected seed table and traces the enabled field lines in the coronal and subsurface domains. It exports interactive views and two-dimensional projections with multiple color modes. |
| [plot_SHARP_field.py](plot_SHARP_field.py) | Reads SHARP magnetic-field maps and plots selected components. It supports inspection of the tracked active-region patch across observation times. |
| [plot_solar_surface.py](plot_solar_surface.py) | Builds a magnetic-map texture and places it on a solar sphere. It supplies the global context view used alongside regional field reconstructions. |
| [plot_vel_field.py](plot_vel_field.py) | Loads derived velocity components and plots their maps and distributions. It supports comparison of horizontal and vertical motions in the active region. |
| [pydave4vm.ipynb](pydave4vm.ipynb) | Explains a Python implementation of DAVE4VM in notebook form. It walks through the matrix construction and velocity-estimation steps for vector magnetograms. |
| [pydave4vm.py](pydave4vm.py) | Estimates photospheric velocities from a sequence of vector magnetograms using DAVE4VM. It constructs the local derivative and least-squares quantities and saves the resulting velocity fields. |
| [pydave4vm_chicrala.py](pydave4vm_chicrala.py) | Retains an alternative Python DAVE4VM analysis implementation. It combines velocity estimation with exploratory data handling and plotting in a single script. |
| [read_HMI_sharp_data.py](read_HMI_sharp_data.py) | Reads SHARP FITS products with their observational metadata. It provides a compact entry point for inspecting the input magnetic maps. |
| [reconstruction_files.py](reconstruction_files.py) | Defines the shared reconstruction result directories and descriptive filenames. It encodes emergence velocity and sparse factor consistently for the solver and plotting scripts. |
| [reconstruct_3D_field.ipynb](reconstruct_3D_field.ipynb) | Builds the three-dimensional kinematic stack from time-ordered vector magnetograms. It evaluates divergence, applies a supplied Poisson potential, and inspects the raw and cleaned fields with optional CSV exports. |
| [rename_Doppler_clean_file.py](rename_Doppler_clean_file.py) | Renames processed Doppler files using their observation timestamps. Check its source directory and naming pattern before applying this file-management helper. |
| [test_utils.py](test_utils.py) | Generates synthetic data to demonstrate the histogram plotting helper. It is a visualization example rather than a validation of the observed solar event. |
| [utils_field_analyse.py](utils_field_analyse.py) | Provides scalar/vector plotting helpers and finite-difference gradient, divergence, and curl operators. Coordinate derivatives retain signed spacings for both upward and downward ordered grids. |
| [utils_field_visualize.py](utils_field_visualize.py) | Provides shared three-dimensional field visualization, streamline seeding, and boundary-plane routines. It also handles editable seed tables and interactive HTML export. |
| [utils_sketch_draw.py](utils_sketch_draw.py) | Defines geometric drawing primitives for schematic magnetic structures. Its axes, helices, tori, and planes are reused by the conceptual illustration scripts. |
| [poisson-master/solve_divergence_mixed_bc.py](poisson-master/solve_divergence_mixed_bc.py) | Solves the Poisson projection with a photospheric Neumann condition and Dirichlet conditions on the other faces. It writes the potential, cleaned field, and residual/boundary metrics using signed coordinate spacings. |
| [poisson-master/solve_poisson.py](poisson-master/solve_poisson.py) | Runs a Dirichlet Poisson reconstruction on a cropped saved volume. It recomputes the divergence from the loaded field components and coordinates before solving and plotting the projection. |
| [poisson-master/grids.py](poisson-master/grids.py) | Defines the Cartesian domain and grid abstractions for the multigrid solver. It handles grid coordinates, boundaries, and transfers between grid levels. |
| [poisson-master/poisson.py](poisson-master/poisson.py) | Implements simple and multigrid Poisson solvers. These routines supply the numerical backend for the Dirichlet reconstruction example. |
| [poisson-master/example.py](poisson-master/example.py) | Demonstrates Poisson solutions on the supported grids. It provides a small numerical example independent of the observational data. |
| [poisson-master/test_grids.py](poisson-master/test_grids.py) | Tests the upstream grid abstractions. It exercises grid operations separately from the solar-analysis scripts. |
| [poisson-master/test_solvers.py](poisson-master/test_solvers.py) | Tests the upstream Poisson solver implementations. It supplies numerical solver checks independent of the event reconstruction. |
| [NLFFF_opti/linearfff.py](NLFFF_opti/linearfff.py) | Implements linear force-free field extrapolation. It supplies a coronal field model from the configured photospheric boundary. |
| [NLFFF_opti/nonlinearfff.py](NLFFF_opti/nonlinearfff.py) | Implements optimization-based nonlinear force-free field extrapolation. It is the coronal reconstruction backend used with the toolkit examples. |
| [NLFFF_opti/linearfff_example.py](NLFFF_opti/linearfff_example.py) | Demonstrates the linear force-free extrapolation workflow. It loads boundary data and exports the computed field using the toolkit configuration. |
| [NLFFF_opti/nonlinearfff_example.py](NLFFF_opti/nonlinearfff_example.py) | Demonstrates the nonlinear force-free extrapolation workflow. Its boundary files, grid, and output settings must match the selected observation. |
| [NLFFF_opti/constrbxyz.pro](NLFFF_opti/constrbxyz.pro) | Prepares magnetic boundary components in IDL. It supports conversion to the Cartesian inputs expected by the coronal extrapolation workflow. |
| [ARTop-main/run_ARTop.py](ARTop-main/run_ARTop.py) | Starts the ARTop observational topology workflow. It coordinates input preparation and the velocity/helicity/winding calculations configured in the upstream toolkit. |
| [ARTop-main/run_Top_restart.py](ARTop-main/run_Top_restart.py) | Restarts an ARTop calculation from configured intermediate products. It supports completing the topology analysis without repeating the full preparation stage. |
| [hmi-clean-ls/clean_data.py](hmi-clean-ls/clean_data.py) | Runs the bundled HMI Doppler cleaning workflow. Configure the observation inputs and consult its toolkit README for the correction model and dependencies. |
| [tests/test_signed_coordinates.py](tests/test_signed_coordinates.py) | Checks analytic fields on both ascending and descending vertical coordinates. It also verifies mixed-boundary Poisson projection and photospheric normal-field preservation. |

The bundled implementation modules are listed individually below; source headers retain contributor information.

| Code | Function |
| --- | --- |
| [ARTop-main/source/python/analysis.py](ARTop-main/source/python/analysis.py) | Reads ARTop headers, specifications, time series, and spatial maps. It provides integration, running-statistic, and plotting helpers for the topology products. |
| [ARTop-main/source/python/HEK_flare_times.py](ARTop-main/source/python/HEK_flare_times.py) | Queries flare times from the Heliophysics Event Knowledgebase. It supplies event annotations for the topology time series. |
| [ARTop-main/source/python/InitialSetup.py](ARTop-main/source/python/InitialSetup.py) | Reads the ARTop input specification and prepares the initial workflow configuration. It coordinates the setup required before the computational stages. |
| [ARTop-main/source/python/MagDown.py](ARTop-main/source/python/MagDown.py) | Downloads and prepares magnetic maps for ARTop. It handles component loading, file naming, and invalid-value cleanup. |
| [ARTop-main/source/python/noaa_sharp.py](ARTop-main/source/python/noaa_sharp.py) | Maps NOAA active-region identifiers to SHARP patch identifiers. It supports selection of the correct HMI patch for the topology calculation. |
| [ARTop-main/source/python/potentialbxby.py](ARTop-main/source/python/potentialbxby.py) | Computes horizontal potential-field components from the normal magnetic field. It prepares the potential reference used by the topology analysis. |
| [ARTop-main/source/python/Topology.py](ARTop-main/source/python/Topology.py) | Runs the main topology-processing stage from the ARTop configuration. It connects the prepared observations to the compiled winding calculation. |
| [ARTop-main/source/python/Top_restart.py](ARTop-main/source/python/Top_restart.py) | Resumes topology processing using existing intermediate files. It reads the saved specifications to continue the configured calculation. |
| [ARTop-main/source/cpp/biotSavartGauge.cpp](ARTop-main/source/cpp/biotSavartGauge.cpp) | Implements Biot–Savart gauge calculations for magnetic topology diagnostics. Its interface is declared in the accompanying header. |
| [ARTop-main/source/cpp/biotSavartGauge.h](ARTop-main/source/cpp/biotSavartGauge.h) | Declares the Biot–Savart gauge calculation interfaces. It is included by the corresponding ARTop C++ implementation. |
| [ARTop-main/source/cpp/calculateDeltas.cpp](ARTop-main/source/cpp/calculateDeltas.cpp) | Implements spatial-difference calculations used by the ARTop numerical routines. It supplies derivative-related support for the compiled analysis. |
| [ARTop-main/source/cpp/dave4VM.cpp](ARTop-main/source/cpp/dave4VM.cpp) | Implements DAVE4VM velocity calculations in C++. It forms the computational backend for the ARTop velocity executable. |
| [ARTop-main/source/cpp/dave4VM.h](ARTop-main/source/cpp/dave4VM.h) | Declares the compiled DAVE4VM interfaces. It connects the velocity driver to the implementation routines. |
| [ARTop-main/source/cpp/interpolation2Large.cpp](ARTop-main/source/cpp/interpolation2Large.cpp) | Implements interpolation routines for ARTop field data. These routines support evaluation of the spatial quantities used in the topology integrals. |
| [ARTop-main/source/cpp/interpolation2Large.h](ARTop-main/source/cpp/interpolation2Large.h) | Declares the ARTop interpolation interfaces. It is used with the corresponding interpolation implementation. |
| [ARTop-main/source/cpp/mainDave.cpp](ARTop-main/source/cpp/mainDave.cpp) | Provides the main program for the compiled ARTop velocity calculation. It connects file inputs and configuration to the DAVE4VM backend. |
| [ARTop-main/source/cpp/mainObservationalWindingPotentialFast.cpp](ARTop-main/source/cpp/mainObservationalWindingPotentialFast.cpp) | Provides the main observational winding calculation using a potential reference. It writes the compiled topology products used in subsequent accumulation analysis. |
| [ARTop-main/source/cpp/point.h](ARTop-main/source/cpp/point.h) | Declares a spatial point representation used by the C++ routines. It supplies basic geometric data structures for the topology calculations. |
| [ARTop-main/source/cpp/pointCheap.cpp](ARTop-main/source/cpp/pointCheap.cpp) | Implements the lightweight spatial point operations used by ARTop. These support the numerical geometry in the compiled pipeline. |
| [ARTop-main/source/cpp/pointCheap.h](ARTop-main/source/cpp/pointCheap.h) | Declares the lightweight spatial point interface. It is shared by the ARTop velocity and topology executables. |
| [hmi-clean-ls/src/globalvars.py](hmi-clean-ls/src/globalvars.py) | Stores shared configuration for the Doppler-cleaning package. It provides common settings used by the correction routines. |
| [hmi-clean-ls/src/hmi_clean.py](hmi-clean-ls/src/hmi_clean.py) | Implements the HMI Doppler cleaning model and processing routines. It is called by the toolkit’s data-cleaning entry point. |
| [hmi-clean-ls/src/__init__.py](hmi-clean-ls/src/__init__.py) | Initializes the Doppler-cleaning Python package. It defines the package boundary for importing the toolkit modules. |
| [hmi-clean-ls/setup.py](hmi-clean-ls/setup.py) | Defines installation metadata for the Doppler-cleaning toolkit. It supports installing that optional package in a Python environment. |


## Related publication and citation

[Public repository PDF](paper/Zhuo_et_al_2026_ApJL_1013_L5.pdf) · [Publisher PDF](https://iopscience.iop.org/article/10.3847/2041-8213/aec135/pdf) · [DOI](https://doi.org/10.3847/2041-8213/aec135) · [BibTeX file](references/paper.bib) · [GitHub citation metadata](CITATION.cff)

Please cite the associated article when using this work. It was published online on December 4, 2026, in the December 10 issue.

**MLA**

Zhuo, Rui, et al. “Subsurface Magnetic Connectivity of Multiple Bipolar Pairs in Super Active Region 13664: Evidence for a Coherent Multiarched Flux System.” *The Astrophysical Journal Letters*, vol. 1013, 2026, article L5. https://doi.org/10.3847/2041-8213/aec135.

**BibTeX**

```bibtex
@article{Zhuo2026Subsurface,
  author = {Zhuo, Rui and He, Jiansen and Hou, Chuanpeng and Yang, Liping},
  title = {Subsurface Magnetic Connectivity of Multiple Bipolar Pairs in Super Active Region 13664: Evidence for a Coherent Multiarched Flux System},
  journal = {The Astrophysical Journal Letters},
  year = {2026},
  volume = {1013},
  pages = {L5},
  doi = {10.3847/2041-8213/aec135},
  url = {https://doi.org/10.3847/2041-8213/aec135}
}
```

The article and its extracted figures are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated in the published PDF. Attribution: Rui Zhuo, Jiansen He, Chuanpeng Hou, and Liping Yang; title, journal citation, and DOI above. This publication license does not assign a software license to the project-specific code; bundled tools retain their own licenses.

## Acknowledgments

We thank the SDO/HMI team and JSOC for the publicly available observations; K. Alielden and D. MacTaggart for [ARTop](https://github.com/DavidMacT/ARTop); and Suo Liu for [NLFFF_opti](https://github.com/liusnaoc/NLFFF_opti/). The paper acknowledges useful discussions with Jun Lin, Feng Chen, Chuan Li, Shihao Rao, and Wenzhi Ruan. The Peking University work was supported by NSFC and NKRDC grants 2022YFF0503800, 42530105, 42241118, 2021YFA0718600, and 42150105; Rui Zhuo was supported by the China Scholarship Council and Chuanpeng Hou by the Alexander von Humboldt Foundation. Additional bundled tools retain their upstream credits in their respective directories.

## Key figures

The five figures below are cropped from pages 2–6 of the published article, with their original captions. See [figure provenance](figures/README.md) for attribution.

**Figure 1 — Sequential bipolar emergence.** Full-disk context and regional magnetograms identify successive bipolar pairs in ARs 13664/13668.

![Sequential bipolar emergence](figures/figure_01_emergence.png)

**Figure 2 — Winding, helicity, and emergence geometry.** Schematics distinguish the magnetic configurations and surface motions used to interpret the topology diagnostics.

![Magnetic winding and helicity schematics](figures/figure_02_schematic.png)

**Figure 3 — Accumulated helicity and winding.** The time series compare the emergence and braiding contributions during the active region's evolution.

![Accumulated magnetic helicity and winding](figures/figure_03_helicity_winding.png)

**Figure 4 — Coronal and subsurface connectivity.** NLFFF and SoKS reconstructions reveal the proposed multiarched system, shown in context and in top/front projections.

![Reconstructed magnetic connectivity](figures/figure_04_connectivity.png)

**Figure 5 — Subregional flux evolution.** The spatial partition and unsigned-flux curves show synchronized emergence episodes in separated subregions.

![Subregional unsigned magnetic flux evolution](figures/figure_05_flux_evolution.png)
