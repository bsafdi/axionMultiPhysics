# Example B-H laws

Each file is the `bh` object of a soft-magnetic material (`"materials": {"steel": {"kind": "soft_magnetic", "bh": <file>}}`). All curves
are generic laws with illustrative parameters; every file states where its form comes from in `source`. No file is
the data of a particular product, and none is meant as a measured curve.

| file | law |
|---|---|
| `froehlich_kennelly_steel.json` | Froehlich-Kennelly steel, Js 2.0 T, initial relative permeability 1e4 |
| `langevin_anhysteretic.json` | Langevin anhysteretic curve of a ferrite-like material |
| `brillouin_spin_system.json` | Brillouin function of a spin 3/2 system |
| `tanh_soft_iron.json` | tanh soft iron, Js 1.8 T, initial relative permeability 5000 |
| `brauer_steel.json` | Brauer's reluctivity law (cut, `law.continued`) |
| `marrocco_steel.json` | Marrocco's reluctivity law (cut, `law.continued`) |
| `smooth_knee_iron.json` | C1 piecewise-linear saturation model |
| `expression_brauer_nu.json` | an expression law: Brauer's reluctivity written as nu(B), range 2.2 T |
| `temperature_family.json` | Langevin curves at 4.2, 77 and 293 K, evaluated at 50 K |
| `effective_first_harmonic.json` | effective first-harmonic curve of the tanh soft iron (sinusoidal H) |

Check one with `axmp material design.json steel` after placing it in a design, or read the curve of a measured table
with `axionmultiphysics.bh.read_curve`. Literature tables belong here only with numbers that can be traced to the
cited publication.
