# Marketing mix models with a known answer

Notebook behind a three-part blog series. Invented data, so the true return of every channel is known.

- `notebooks/mmm_known_answer.ipynb`: data and checks (part 1), Bayesian or not (part 2), calibration (part 3). Part 4, with PyMC-Marketing and Meridian, is still to do.
- `build_notebook.py`: rebuilds and runs the notebook and the figures.

Sections 1 to 3 use a small linear model in NumPy, without adstock or saturation.

Requirements: numpy, pandas, matplotlib, jupyter (nbformat, nbclient).
