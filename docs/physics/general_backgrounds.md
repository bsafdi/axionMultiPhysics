# General background fields and the pickup flux (beta)

A `background` is the static field of sources that are not part of the finite-element model. Besides the uniform
field and the (r, z) grid about the z axis through the origin, it can be a uniform field or a grid about any axis, a
filamentary circular loop, a point dipole, a 3D grid of the vector potential (`grid_A`), or a sum of these. The
grammar is in [design_format.md](../design_format.md), "General background kinds". This page states what the engines
compute with them, the form of the pickup flux and what it rests on, and the measured accuracy.

## One potential, one field

Every kind is evaluated in 3D as a field B and a potential A with B = curl A:

- **uniform**: A = B x (x - c)/2 about the line through `center` c along B (the potential of a magnet axisymmetric
  about that line);
- **grid** (placed): the (r, z) table's bicubic Hermite flux function psi(rho, z') in the frame of its axis,
  B = B_rho rho^ + B_z e3, A = (psi / rho) phi^;
- **loop**: the closed form of a filamentary circle (Smythe 7.10, Jackson 5.37) written with the
  arithmetic-geometric mean so that nothing cancels: psi = mu0 I/(4 pi) be K S, B_rho and B_z with the same K and
  S = sum 2^n c_n^2 (the textbook (K, E) combinations lose every digit of B_rho at rho = 1e-9 a). On the wire the
  distance is clamped at 1e-12 radii;
- **dipole**: Jackson 5.55 and 5.56;
- **grid_A**: B is the curl of a C1 tricubic Hermite interpolant of the nodal A, the slopes at each node from the
  five-point Lagrange polynomial (the window shifted at the ends). B is then divergence-free in every cell and
  continuous across cell faces, so the superconductors' offsets -Pi(A_bg) and B agree by construction. B is never
  read from a second array. For a smooth potential the error of B falls as h^3 and that of A as h^4 (measured: RMS
  1.1e-5, 1.2e-6, 1.4e-7 of |B| for a loop's potential at h = 1/8, 1/16, 1/32 of a unit box); a cubic potential per
  variable is reproduced to round-off. **The accuracy is set by A, gauge part included**: the field the engines use is
  the curl of the interpolant, so a part of A that the grid does not resolve, even a pure gradient, makes a real field
  error (measured: a C^2 gradient as large as A itself gave 12 % of the field at h = 37.5 mm, falling as h^2). Give A in
  a smooth gauge (the free-space potential is), and compare `evaluate_background` on a second resolution. The
  interpolant's own curl, which a vacuum field does not have, is of order h^2.

A, B, the gradient of B and (analytic kinds) the scalar potential chi (H = -grad chi; the loop's solid angle by
Paxton's form with Carlson's integrals, with either branch of its cut) are what the engines and the indicators use.
The gradient of the loop is a fourth-order difference of its closed form (step 1e-3 of the distance to the wire).

## The pickup flux with a background

The reported Psi is the reciprocity coupling of the effective current kappa B to the readout,
Psi I_p = int_{R^3} A_pick . B_tot dV = int_{R^3} A_tot . B_pick dV. Three statements follow from it.

1. **Psi is a functional of the background field over all space, not of the field in the domain.** The potential
   it needs is A_C(x) = (1/4 pi) int B(x') x (x - x')/|x - x'|^3 dV', the free-space potential of all the currents
   that make the background, and the field in the domain does not determine it there. Two solenoids with parallel
   axes through different points give the same uniform field in their overlap and potentials that differ by a
   constant; a pickup in them sees different fluxes. Adding a constant c to A_bg changes Psi by mu0 m . c, with m
   the total moment of the pickup problem (the readout current and the screening currents it induces).
2. **The potential in the document stands for the field outside the domain.** Every analytic kind and every
   axisymmetric grid stores the free-space potential of its source. A `grid_A` must say so: `"gauge": "free_space"`
   is the statement that A is mu0/(4 pi) int J/|x - x'| of all the currents and magnetization that make the field,
   with no boundary and zero at infinity. On the domain sphere A must equal that potential as a vector, its normal
   component included (the exterior term reads A . n there): a gradient grad chi with chi = 0 on S but d chi/dr != 0
   changes Psi, so making chi vanish on the sphere is not a harmless gauge fixing; a gradient supported inside the
   sphere is. A potential from a solver with a finite outer boundary is not this,
   whatever its gauge, and the code cannot check it. For a `uniform` field, `center` is a point on the axis of the
   magnet that makes it; a magnet that is uniform along a transverse direction (a dipole-type magnet) has another
   potential and should be given as a `grid_A` with its linear potential.
3. **A shielded readout does not depend on the outside.** When the pickup field does not leave the domain (a closed
   superconducting surface around the readout), m = 0, the exterior term vanishes and Psi depends on the background
   inside the enclosure only.

**The form.** With S the domain sphere (centre c, radius R1, the inner surface of the mapped shell):
Psi I_p = int_domain (A_lab + A_bg) . B_pick + E, with E = oint_S psi_p (A_bg . n) dS and psi_p the exterior scalar
potential of the pickup field. In real regular solid harmonics R_lm about c,
E = sum_{l >= 1, m} M_lm N_lm / ((l + 1) R1^(2l + 1) n_lm), M_lm = oint_S R_lm B_pick . n,
N_lm = R1^(l+2) int Y_lm (A_bg . n) dOmega, n_lm = int Y_lm^2 dOmega. E is zero when A_bg is azimuthal about an axis
through c: that is the form the code used before for every background, and it is still the form whenever the
background's axis passes through the sphere's centre (within 1e-9 R1). For a uniform field whose magnet's axis misses
c, the domain integral holds two thirds of the axis-shift part of the flux and E the last third.

**The numerics.** The harmonics come from their three-term recurrence; n_lm and N_lm are taken by two product rules on
the exact sphere (60 x 120 and 76 x 152 points: Gauss-Legendre in cos theta, equal steps in phi), never by an analytic
norm. M_lm is the surface moment over the faces between the shell and the elements inside it, from the inner side,
which equals the volume moment int grad R_lm . B_pick over those elements exactly (the curl of an edge-element field
is divergence-free in each element with a continuous normal component). The degree starts at 12 and rises by 4 up
to 24 while the tail |E_L - E_(L-2)| exceeds 1e-6 of Psi. E is added before the automatic orientation of the readout.

**What is reported** (`checks.Psi_exterior`, only when E is computed, all oriented as the reported Psi):
`value_SI_H_T_m2` (E per readout ampere), `fraction` (E / Psi), `pickup_moment_A_m2_per_A`
(m = (3/(2 mu0)) int_ball B_pick dV per readout ampere: dPsi = mu0 m . dA for a uniform change dA of the potential,
zero for a shielded readout), `by_degree` (the part of degree l = 1, 2, ..., L), `L`, `tail`, `quadrature` (the two
rules' difference, of Psi) and `form`. `checks.Psi_reported_form` names the exterior term. The warning
`background.psi_exterior_truncated` fires when the tail or the quadrature difference exceeds 1e-5 of Psi; its hint
depends on the nearest source: outside S the series falls as (pickup size / source distance)^l and the domain radius
does not help; inside S as (a d / R1^2)^l, and a larger domain does.

**What E assumes about the world outside the domain.** (a) The magnet and its cryostat are transparent at the signal
frequency: E takes B_pick as a vacuum multipole field outside S; windings, formers, walls and shields outside the
domain exclude or attenuate it, and E can exceed the total. (b) Quasi-static conditions over the whole magnet, not
just the domain. (c) For `uniform`, a magnet axisymmetric about the stated axis. These are not checked; `fraction`
says how much of Psi rests on them.

**When Psi is offered.** A design with a pickup is refused with `background.psi_not_established` when a term that
enters the flux lacks an established free-space potential on S (`details.reason`): a `grid_A` not declared
`free_space`, a `uniform` field off the default path without `center`, a placed grid or `grid_A` that does not contain
the sphere (closed-form containment), a wire or dipole within 0.1 R1 of S, or a `grid_A` whose divergence on S,
eta = R1 rms(div A)/rms|A| over the 48 x 96 points of a product rule, exceeds 0.05 (a warning,
`background.div_check`, above 1e-3). The divergence check is a necessary condition only: it does not see the
harmonic gradients, which are exactly the changes of A that change Psi. A term with `"psi": false` is exempt and
stays out of the flux; it still acts on the static problem. A B-only grid converted by `A_from_B_grid` is in the
Poincare gauge about the helper's centre, not the free-space potential: it carries `"psi": false`.

**2D.** The axisymmetric pickup field is azimuthal and confined to the pickup structure, so every M_lm vanishes and
the domain integral is the whole flux: the axisymmetric engine's form is unchanged for the axisymmetric kinds.

## Engines

- 3D static: every kind, through the same evaluation (the body offsets, the Newton coefficients, the circuit
  linkages, fields, forces, the interaction potential, mechanics loads). A legacy background runs the statements it
  ran before.
- Axisymmetric: backgrounds axisymmetric about the z axis only (`background.not_axisymmetric` otherwise).
- Full wave (both engines): the uniform field and the (r, z) grid about the z axis only; the exterior continuation of
  the full-wave coupling exists for those.
- A loop may lie in the meshed air, but not within two element diameters of a non-air element
  (`background.source_in_material`); `background.source_near_material` warns where an element does not resolve its
  field ("Sources near material" below). A point dipole must lie outside the domain sphere
  (`background.dipole_in_domain`): inside it, the fixed quadrature of the air element that holds it misses its 1/r^2
  potential by a few % of the pickup flux (measured -3.2 % to +1.0 % over six positions, and refining the air did not
  help), against 6.5e-4 for a loop's wire in the air. With a pickup, a dipole (and a loop's wire) must also pass at
  least 0.1 R1 from the domain sphere, where the exterior term is resolved (`background.psi_not_established`,
  `source_on_domain_sphere`).
- The grid-edge checks use the grid term's own cut (its frame for a placed grid, the six faces of a `grid_A`). Off
  the default path the curl-free indicator fits a uniform current density in any direction (three moments), reported
  as a vector.

### Sources near material

The indicator is h |grad B| / |B| of the background, the largest over the quadrature points of each non-air element
(h its diameter; for a superconductor only its surface elements, which are all the background reaches), and in 2D over
points along each edge of a superconducting sheet or thin magnetic layer (h the diameter of the elements next to it).
The largest per region or curve is reported with the threshold that applies to it
(`static.poloidal.background_source_resolution`, `static.background.source_resolution`), and
`background.source_near_material` warns above it. **It is an indicator, not a bound**: at one value the error
scatters by a factor of ten, and the level it marks depends on the engine and the element order. The thresholds are
set where the measured force error approaches 1 % at order 2: 1.5 in the axisymmetric engine, 1.0 in the 3D engine,
1.5 for superconductors (surfaces and sheets) in both. Near a wire |grad B| / |B| is about sqrt(2)/r, so the refusal
at two element diameters keeps a loop below about 0.7 (0.55 measured in 2D, 0.80 in 3D); near a dipole it is about
3.7/r to 4.2/r, which reaches 1.8 before the refusal.

Measured against the multipole series (force along the axis; for mu_r 10 also the interaction potential Pi_c): a
sphere of radius 0.05 m (mu_r 10, or superconducting) below a point dipole 0.002 m outside the domain sphere (0.3 m),
its surface 0.012 to 0.12 m from it, or on the axis of a coaxial loop (radius 0.05 m) whose wire passes 0.006 to
0.08 m from it; element sizes on the sphere 2 to 10 mm (3D: 3 to 12 mm, 8 MPI ranks, the air's `mesh.size` 0.03 m
unless stated).

| engine, order | body, source | h \|grad B\| / \|B\| | force | Pi_c |
|---|---|---|---|---|
| 2D, 2 | mu_r 10, dipole | 0.37 to 0.96 | 8e-5 to 3.5e-3 | 1.4e-4 to 5.9e-4 |
| | | 1.16 to 1.54 | 7e-5 to 4.1e-3 | 3.7e-4 to 7.7e-4 |
| | | 1.78, 1.80 | 8.8e-3, 4.0e-3 | 2.0e-3, 8.1e-4 |
| | superconductor, dipole | 0.40 to 1.80 | 4e-5 to 1.3e-3 | |
| | mu_r 10, loop | 0.25 to 0.55 | 1.3e-4 to 3.8e-3 | 8.6e-5 to 3.0e-4 |
| | superconductor, loop | 0.08 to 0.55 | 1.3e-5 to 1.6e-3 | |
| 2D, 1 | mu_r 10 and superconductor, dipole | 0.14 to 1.77 | 0.02 % to 3.4 % (0.08 % to 1.3 % 0.12 m from it) | 1.3 % to 5.5 % |
| 2D, 3 | mu_r 10 and superconductor, dipole | 0.14 to 1.79 | 2e-7 to 2.9e-4 | 4e-7 to 2.5e-5 |
| 3D, 2 | mu_r 10, dipole, 0.022 m or farther (volume form) | 0.25 to 1.0 | 4.1e-4 to 7.2e-3 | 4.7e-4 to 3.5e-3 |
| | | 1.0 to 1.74 | 1.5e-3 to 8.5e-3 | 1.4e-3 to 4.2e-3 |
| | mu_r 10, dipole, 0.02 m or closer (surface form, warned) | 1.18 to 1.68 | 2.3 % to 4.5 % | 0.7 % to 1.3 % |
| | mu_r 10, dipole, air `mesh.size` 0.05 and 0.08 m, 0.03 and 0.04 m from it (surface form, warned) | 0.99, 0.76 | 1.9 %, 3.8 % | 0.8 %, 1.6 % |
| | the same at 0.04 m with a vacuum region in the gap (volume form) | 0.74 | 0.77 % | 0.6 % |
| | superconductor, dipole | 0.75 to 1.76 | 3e-5 to 1.5e-3 | |
| | mu_r 10, loop | 0.35 to 0.80 | 2.7e-5 to 7.8e-3 | 5.8e-4 to 8.5e-4 |
| 3D, 1 | mu_r 10 and superconductor, dipole | 0.25 to 1.53 | 0.3 % to 8.0 % (mu_r 10 0.12 m from it: 2.6 % and 3.4 %) | 2.8 % to 11 % |

Order 1 is a percent-level method throughout, near a source or not: the threshold says nothing about it. At order 3
the error stays below 3e-4 of the force where the warning fires. The indicator measures the body's elements; the
force's volume form also needs the air of its layer to resolve the source. Next to a dipole just outside the domain,
layer elements that reach from the body to the domain sphere (diameter more than twice their distance to the dipole)
made the volume form wrong by 3 % to 23 % with no finding, also below the 3D threshold (indicator 0.76 to 0.99, air
`mesh.size` 0.05 to 0.08 m), and by 6 % to 9 % at 0.02 m or closer on the default air. Those elements are now
obstacles of the layer: such a body reports the surface form with a warning that names the dipole's neighbourhood and
how to refine the gap (a vacuum region in the gap brings the volume form back: 0.77 %; [forces.md](forces.md),
"Limits"). This removes the bridging failure only: coarse air around a body still costs percents of the force with
no finding (`mesh.size` 0.08 m: 1.4 % to 2.9 %; 0.03 m: 0.2 %), wherever the dipole is. The 3D threshold rests on the resolved cases: the volume form approaches 1 % from 1.0 up (8.5e-3 at 1.18).
In 3D a loop's wire next to a magnetic body makes elements next to the body obstacles of the layer, and the force falls
back to the surface form (4.1e-3 to 7.8e-3 above; the volume form elsewhere 2.7e-5 to 9.4e-4). The superconductor's
own interior elements are excluded: with 2 mm surface elements its value is 0.08 to 0.40, where the same sphere meshed
at 20 mm throughout gives 0.44 to 0.55.
Measurement scripts: `tests/test_background_general_*.py` reproduce single points; the series behind the table were
run with the reference module's `force_on_sphere_coaxial_loop`, `applied_coefficients_dipole` and
`interaction_potential_linear_sphere`.

## Measured accuracy

From the tests `cpp/tests/test_background_sources.cpp`, `tests/test_background_general_axi.py` and
`tests/test_background_general_3d.py` (3D at order 2, 4 ranks), against references independent of the engine
(`tests/reference/background_sources_reference.py`: Biot-Savart quadratures, the solid angle by quadrature, the
tricubic interpolant written from its specification, the exterior series with library spherical harmonics, the
multipole solution of a sphere):

| check | result |
|---|---|
| loop, dipole, uniform, placed grid, grid_A, sums against the references (B, A, chi on both branches, gradient, frames) | 702 checks pass: the loop to 1e-10 relative (1e-13 near the axis, the conditioning 1e-15 a/delta near the wire), chi to 1e-14 I |
| a sphere (mu_r 10 and superconducting) in an axial loop's and dipole's field, against the multipole series | 2D 0.9e-3 to 3.7e-3 of max\|B\|, 3D 3.8e-3 to 5.8e-3, 3D against 2D 4.5e-3 to 5.2e-3 |
| Psi of a coaxial port pickup in a coaxial loop, 3D against 2D | 1.0e-5 |
| a rotated and shifted design and magnet against the unmoved one (uniform, grid, loop; exterior term 0.35 to 0.36 of Psi) | Psi to 1.8e-4 to 2.1e-4 |
| a tilted, off-axis loop against the same loop meshed as a winding (exterior term 0.374 of Psi, degrees >= 2: 0.12) | Psi to 1.2e-3 (2.5e-5 at half the element sizes) |
| the same at three domain radii (0.28, 0.31, 0.90 m; exterior term 0.374, 0.374, 0.041 of Psi) | Psi to 1.2e-3, 1.2e-3, 1.7e-4 of the meshed winding's |
| a uniform field whose magnet's axis misses the pickup ring by 0.15 m | exterior fraction 0.33337 (1/3 exactly in theory), Psi to 3.1e-4 of the same physics on the default path, the reported moment 0.954 pi b^2 (the ring's finite section) |
| a domain sphere centred off the axis (0.05, 0.15, 0.04) m | Psi 0.99979 of the centred design's (0.6669 without the exterior term) |
| a grid_A of a loop's potential against the loop | 4.1e-4, 1.6e-5, 2.1e-6 of max\|B\| at h = R1/4, R1/8, R1/16; the engine's field is the specified interpolant to 5e-16 |
| a term with "psi": false | Psi unchanged to 1e-6 |
| A + c and A + grad of a harmonic quadratic | fields unchanged to 1.3e-10 (constant) and 4.8e-4 (quadratic: the superconductor's offset of a non-constant gradient on curved order-2 elements, 1.5e-4 at half the sizes); the change of Psi equals mu0 m . c with the reported moment |

The fields beside a superconductor two elements across differ between meshes by up to 5 to 7 % of the largest field
(median 1 %): sample fields near superconductors on a refined mesh.

## Limitations

- The `free_space` declaration of a `grid_A` cannot be checked.
- A wire inside the meshed air makes A_bg logarithmically singular in air elements: harmless to the solve, a
  quadrature error in the domain integral of Psi (measured 6.5e-4 of Psi) and a spike in field maps. A point dipole
  there is refused (above).
- Each loop costs about a microsecond per evaluation; a sum of many loops in a nonlinear 3D solve evaluates them at
  every quadrature point of the magnetic elements at every Newton step. For a thick coil on the axis an (r, z) grid is
  cheaper.
- The symmetry planes of `mesh.symmetry` are not checked against a background off the default path (they are
  available with full wave only, which refuses such backgrounds).
