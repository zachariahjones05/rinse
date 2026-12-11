# rinse

**Rapid Importance Nested Sampler for Exploration** is a MultiNest-style
multi-ellipsoidal nested sampler ([papers to cite](citing.md)), optimised for low overhead. It keeps every draw
it makes and uses them all as one importance sample. When tuned to the problem,
the evidence comes out about ten times more accurate than vanilla nested sampling
for the same number of likelihood calls. As with other region-based samplers, the
number of live points and the expansion factor `f` may need tuning. Everything is
compiled with [numba](https://numba.pydata.org) and cached on disk.

```{toctree}
:maxdepth: 2
:caption: User guide

installation
quickstart
```

```{toctree}
:maxdepth: 2
:caption: Examples

examples/index
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
citing
contributing
```
