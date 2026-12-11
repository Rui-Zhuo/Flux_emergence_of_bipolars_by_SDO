# Figure provenance

Figures 1–5 are crops of rendered pages 2–6 of the unchanged published PDF in `paper/`. The plots and their original captions are retained; the surrounding article text is omitted. They represent the published results, not a rerun of the scripts in this repository.

Rui Zhuo, Jiansen He, Chuanpeng Hou, and Liping Yang. “Subsurface Magnetic Connectivity of Multiple Bipolar Pairs in Super Active Region 13664: Evidence for a Coherent Multiarched Flux System.” *The Astrophysical Journal Letters* 1013, L5 (2026). [DOI](https://doi.org/10.3847/2041-8213/aec135).

The article states that its original content is available under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). These crops retain the article attribution through this notice and the repository citation.

## Emergence animation

`multiarched_emergence.gif` is an original conceptual illustration inspired by the multiarched connectivity interpretation in Figure 4 of Zhuo et al. (2026), DOI [10.3847/2041-8213/aec135](https://doi.org/10.3847/2041-8213/aec135). It is not an extraction of measured field lines, an observed magnetogram, or a dynamical simulation. The four arches have two low left-hand arches and a vertically separated high/low pair on the right, with the three low arches at similar heights. The bent horizontal axis illustrates differing bipolar orientations; the geometry is not fitted to the article's reconstruction.

The photosphere is a spherical surface patch above a transparent upper-convection-zone cutaway. A connected magnetic bundle rises vertically through it. Two low arches form a common trunk that feeds closely aligned high and low right-hand branches. Nearby strands depict the finite width of that system; their color identifies the subsurface and emerged portions. The surface field and the inset use the same normal component, with blue inward and red outward, at a fixed normalization throughout the sequence.

The radial field is evaluated from a Gaussian-smoothed line integral, `B(r) = integral exp(-|r-c|^2 / (2 sigma^2)) dc`, for each of two paths closed deep below the visible domain, with equal weights for the high and low branches; `Br = B dot n` uses the spherical surface normal. The weighted sum of the two continuous closed-curve fields is solenoidal, and the shared trunk carries the sum of the branch fluxes. The branching depicts families of field lines rather than a single field line splitting; the code approximates its integral by midpoint quadrature. Rendered strands illustrate the axis bundle, rather than numerical field-line integration of this smoothed field. All lengths and strengths are illustrative. The final frame pauses, then crossfades to the beginning; the reset does not depict downward motion.

Reproduce with `python render_emergence_animation.py` after installing the repository requirements. Editable settings are at the top of the script. The GIF contains 64 emergence frames plus 10 reset frames, with a static final-state PNG provided alongside it.
