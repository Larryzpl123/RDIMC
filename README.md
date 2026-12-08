# RDIMC: Rotational Dynamics in Motor Cortex

An interactive 3D demo of jPCA, showing how motor cortex population activity rotates during reaching, built for a Linear Algebra class project. It fits dx/dt = Mx to neural population activity twice, once with any M and once with M skew-symmetric (a pure rotation), and compares the two.

Live demo: https://larryzpl123.github.io/RDIMC/

Slides from the class presentation (December 8, 2026): [RDIMC-slides.pdf](RDIMC-slides.pdf)

Controls: drag to orbit; W/S or the scroll wheel zoom; A/D and Q/E move; R resets the view; ← → switch monkey, model or session.

## Tabs

### Synthetic
![Synthetic tab](media/synthetic.gif)

A 3D linear model dx/dt = Mx. The sliders set M's eigenvalues (a complex pair a ± iω and a real eigenvalue b), and every particle follows e^{Mt}.

### Real data
![Real data tab](media/real-data.gif)

Monkey N (108 conditions) or monkey J (108 conditions), projected onto the plane where the fitted skew-symmetric M rotates fastest. The side panel shows the eigenvalues of both fits; a slider changes the number of PCs from 2 to 12.

### Combined
![Combined tab](media/combined.gif)

The rotation of the fitted skew-symmetric M in its fastest plane, drawn as a particle flow over the data. Ghost tubes start where each condition starts and rotate at that plane's speed; where they part from the real tubes is what a pure rotation cannot explain.

### Basis change
![Basis change tab](media/basis-change.gif)

The same 6-D trajectories seen through axes that turn smoothly from PC1–PC3 to jPC1–jPC3, W(s) = expm(s · log Q) with Q orthogonal.

### Over time
![Over time tab](media/over-time.gif)

jPCA refitted in every 200 ms window, stepped by 20 ms, with each window's eigenvalues and R².

### Null tests
![Null tests tab](media/null-tests.gif)

Real data next to condition-shuffled data and a tensor maximum entropy surrogate (Elsayed & Cunningham, 2017), all analysed the same way and drawn at the same scale, with the null distributions of 1000 surrogates each.

### Monkey army
![Monkey army tab](media/monkey-army.gif)

Every maze-task session in DANDI 000070 (4 from monkey J, 4 from monkey N) through the same pipeline, each with 500 shuffles and 500 TME surrogates.

### BCI
![BCI tab](media/bci.gif)

A comparison case from motor-imagery BCI (BCI Competition IV 2a, 9 people, two sessions). CSP turns each trial into a 2 × 2 covariance matrix; three views show the covariances as ellipses, nearest-center classification, and how the class centers move from day 1 to day 2. An independent, simplified analysis for this demo.

## Data

- Monkey N: the example data in the jPCA code pack of Churchland et al. (2012), Nature 487:51–56.
- Monkey J: MC_Maze, DANDI 000128 (https://doi.org/10.48324/dandi.000128/0.220113.0400).
- Monkey army: Neural population dynamics during reaching, DANDI 000070 (https://doi.org/10.48324/dandi.000070/0.261122.2046).
- BCI: BCI Competition IV data set 2a (Brunner et al., 2008; Tangermann et al., 2012).

`jpca.py` rebuilds `real.json` (the Real data tab) from the monkey N and monkey J files. To cite this repository, see `CITATION.cff`.
