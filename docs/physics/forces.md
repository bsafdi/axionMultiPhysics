# Magnetic forces on bodies

What each engine reports under `forces`, how, and how accurately. The design-format reference lists the keys
([design_format.md](../design_format.md), "Results"); this page gives the formulas and the numerics.

| body | axisymmetric engine (`forces`) | 3D engine (`forces`) |
|---|---|---|
| winding | `<winding>.Fz_N`: ∫ J × B dV; `Fz_excluding_self_N` removes the numerical self-force | `windings.<name>.F_N`: ∫ J × B dV |
| superconductor | `superconductor:<body>.Fz_N`: volume form below | `superconductors.<body>.F_N` and `torque_Nm`: volume form below |
| `soft_magnetic` (B-H law) or magnetizable `linear` body | `iron:<region>`, `magnetic:<region>`: volume form below for an isolated body; in contact with another body, the surface traction plus the virtual gap (below) | `magnetic_materials.<region>`: the same (an isolated body: the one-element layer, below) |
| cluster of touching bodies | `clusters`: the total by the volume form around the cluster, and the residual of the bodies' split | `clusters`: the same |

Every body's force and the sum (`closure`, `sum_F_N`) are reported; for an isolated device (no background, or a
uniform one) the sum vanishes up to discretization (Newton's third law). With a background, or a persistent circuit,
the interaction potential Π_c is the force potential (below): minus its derivative under a rigid displacement is the
force at fixed currents, fixed linkages and fixed fluxoids.

## The Maxwell stress tensor and its two integrals

In a region of vacuum without currents the static field is divergence- and curl-free, so the Maxwell stress tensor
T = (B Bᵀ − |B|²/2 I)/μ0 is divergence-free there (div T = J × B = 0). The force on everything that a closed surface
S in such a region encloses is

    F = ∮_S T n dA                         (n the outward normal)                       (1)

On the surface of an ideal (Meissner) superconductor B · n = 0, and T n is the magnetic pressure −|B|²/(2μ0) n.

**Surface form.** Taking S on the body itself, with B evaluated in the vacuum element next to each face, gives the
pressure integral F = −∮ |B|²/(2μ0) n dA. It is what `distributions` reports per face (the distributed load that the
mechanics solve applies; its `Fz_N` is this integral), and in 3D it is reported as `F_surface_N`. As a value of
the net force it converges slowly, for three reasons:

1. It samples the trace of the discrete field on the surface. For elements of order p the field (a derivative of the
   potential) has an error of order h^p in the volume but its trace converges at best at that rate and often more
   slowly; the force inherits it.
2. The field is singular at the body's convex edges and corners, and, on a mesh of straight elements, at every edge
   between two flat facets of a curved surface (a convex corner of interior angle slightly below π). Every face next
   to such an edge samples the singular field.
3. The net force is a small difference of large pressures. On a superconducting sphere next to an iron sphere in a
   uniform 1 T field, the net axial force is 7 % of the integral of the pressure's magnitude, so a 1 % error in the
   pressure is a 14 % error in the force. Under refinement such errors do not decrease monotonically: in 3D at order 1
   the surface form of that case moved from −8.7 % to −18.7 % of the converged value when the surface mesh was
   halved, where the volume form below moved from −16.6 % to −5.3 % (−1.2 % at order 2), together with the iron's
   force, which carries the same error of the order-1 field in the gap.

**Volume form.** Let g be any Lipschitz function that is 1 on the body and 0 on every other source of stress
(windings, magnetic material, other superconductors, thin magnetic layers, the outer boundary of the domain and the
3D open-boundary shell). Integrating div(T g) = T · ∇g over the region where ∇g ≠ 0, which is vacuum, turns (1) into

    F = −∫ T ∇g dV                                                                         (2)

(axisymmetric: F_z = −∫ (T_zr ∂g/∂r + T_zz ∂g/∂z) 2πr dr dz, with T_zr = B_z B_r/μ0 and T_zz = (B_z² − |B|²/2)/μ0,
|B|² including B_φ²). The torque about the origin is −∫ x × (T ∇g) dV, since T is symmetric. The identity holds for
the exact field **whatever g is**, so the discrete force differs from the exact one only through the field's error
e = B_h − B:

    F_h − F = −(1/μ0) ∫ [ (B · ∇g) e + (e · ∇g) B − (B · e) ∇g ] dV + O(|e|²)              (3)

The first term is a linear functional of the field error with a smooth kernel (when g and B are smooth in the layer).
By the duality argument of goal-oriented error analysis (the extraction technique of Babuška and Miller), the
functional's error is bounded by the product of the field's energy error and the error of the dual problem driven by
that kernel: O(h^p) × O(h^p) = O(h^2p) for smooth fields, the rate of the energy, not of the trace. Formulas of this
kind (Coulomb's virtual work, the "eggshell" method) are the standard way of computing forces from finite elements
for this reason (Coulomb 1983; Henrotte, Deliége and Hameyer 2004), and the comparison of volume and boundary forms
of shape derivatives by Hiptmair, Paganini and Sargheini (2015) measures the same doubling of the rate. The field at
the body's own faces and edges is never sampled.

## The cutoff function

The engines build g from two distances: d_b(x) to the body's surface and d_o(x) to the surfaces of the obstacles,

    g(x) = s(d_b / δ(x)),   δ(x) = min(δ_max, d_o(x)/2),   s(t) = 1 − t³ (10 − 15 t + 6 t²) on [0, 1]

(s = 1 below 0 and 0 above 1; its first and second derivatives vanish at both ends). δ_max is a tenth of the diagonal
of the body's bounding box in 3D, in both engines: the axisymmetric engine takes the box of the body of revolution
(x and y from −r_max to r_max), so the same body gets the same layer (a sphere of radius R: 0.35 R). The box of the
meridian section alone would give an off-axis ring a layer of a tenth of its cross-section, an element or so thick,
and the slow convergence of a one-element layer: on a ring of 4 cm square section in a non-uniform background, −3825,
−4353 and −3981 N at order 2 (10 and 5 mm) and order 3 (5 mm), against −4105, −4075, −4065 and −4060 N (order 3, 2.5
mm) with the ring's own size. The layer is therefore a fixed geometric size
under mesh refinement, thins out halfway to the nearest obstacle and vanishes on it.

g is interpolated in the H1 space of the field's order on the same (possibly curved) mesh: its value is set to
exactly 1 at every DOF of the body (every DOF of a sheet's faces) and exactly 0 at every DOF of an obstacle element,
of an obstacle curve and of the outer boundary; between, it is s(d_b/δ) at the DOF's physical position. The
interpolant is continuous, 1 on the body and 0 on the obstacles, so (2) is exact for it. The distances are measured to
the faces' straight pieces (each curved face of a second-order mesh is cut into 4 pieces in the meridian plane, or 4
triangles in 3D), which keeps the geometric error of d_b small without changing the identity. The volume integral
runs over the elements on which g is not constant, with the quadrature of the post-processing (order 2p + 4 in the
meridian plane, 2p + 2 on tetrahedra: on a straight tetrahedron the integrand is a polynomial of degree 3p − 3, or
3p − 1 with a background linear in the coordinates, which 2p + 2 integrates exactly up to p = 3).

**Bodies.** A body is a connected set of superconducting regions (regions that share a face): the 3D engine has
always grouped them, and the axisymmetric engine does so for the force, naming the body after its alphabetically first
region (as the 3D engine does) and listing them in `regions`. A force on one region of such a group alone is not defined without the stress between
them.

**Fallback.** When a body touches another source of stress (a DOF is both on the body and on an obstacle) no vacuum
layer separates them and (2) does not apply. The engine then reports the surface form, with `method` saying so and a
warning naming what the body touches. Its accuracy is not known in general: it samples the field at the body's
surface and edges and need not converge under refinement.

On a face shared with magnetic material the surface form uses the stress of a vanishing vacuum gap. There B · n = 0 and
H_t is continuous, so the gap's field is μ0 H_t and the stress is μ0 |H_t|²/2 = μ0 (ν |B|)²/2, with ν the material's
(secant) reluctivity there. It is not |B|²/(2μ0) of the material's own field, which is μ_r² larger: a superconducting
can standing on a μ_r = 1000 slab in 0.2 T (pressure scale 500 N) gave +2250, +2814 and +3306 N at 4, 2 and 1 mm with
that, and gives −395, −459 and −463 N with μ0 |H_t|²/2. Even so, the result is not the force through a gap that
closes. With the gap resolved by the mesh, the volume form gives +103 N (8 mm gap), +88 N (2 mm) and +87 N (0.5 mm).
The field inside such a gap is small (0.1 to 1 mT, as H_t continuity implies), but at the gap's mouth, along the edge of
the contact, it is not, and its stress there stays finite as the gap closes; a face-wise traction on the contact
cannot carry it. The bodies' split of the force is therefore an estimate; their total is not (the cluster's volume
form, "Clusters of touching bodies" below).

## Magnetic bodies

Each region of magnetic material (`soft_magnetic`, or a `linear` material with μ_r ≠ 1) is one body. An **isolated** body (one
that touches no other source of stress: no other magnetic material, winding, superconductor, thin magnetic layer,
grid edge or the outer boundary) gets the volume form above, with g = 1 on the body's DOFs and the layer in the vacuum
around it; T is the total field's vacuum stress there (a background included). The surface integral of the Maxwell
traction of the vacuum field just outside is kept as `Fz_surface_N` (3D `F_surface_N`). A body that touches another
source of stress keeps the surface form, and `touches` names what it touches besides its magnetic neighbours (also
when it has contacts); the axisymmetric engine adds the coded finding `forces.surface_form` of kind info (in
`findings`, not in `warnings`), the 3D engine a warning.

**Layer.** The axisymmetric engine uses the smooth layer of the superconductors. The 3D engine uses the layer of one
element: the vacuum elements that share a vertex with the body, g the P1 function that is 1 on the body's vertices
and 0 on the others. The identity (2) holds for it as for any g; on the tested meshes it is the more accurate of the
two (the knee sphere at 0.3 T, a surface size of a/2 scaled by 0.9 to 1.1: −0.085 % to +0.15 % against +0.46 % to
+1.69 % with the smooth layer, which is under an element thick there). The 3D engine falls back to the smooth layer
when an element of that one-element layer is not vacuum (a winding, a superconductor, the edge of a grid, the shell)
or not a tetrahedron. Both report `layer_min_elements`, the thinnest local thickness of the layer in element heights
(1 for the one-element layer). Where an obstacle squeezes the smooth layer, g's cutoff is under-resolved, and the
coded finding `forces.layer_squeezed` reports the thinnest part: a warning below one element height when the body or
the squeezing obstacle is a superconductor, info below two otherwise. The levels follow the measured closure errors
(a superconducting disc over iron against the winding's force: 17 % at 0.41 to 0.46 elements, 4 to 16 % at 0.74 to
0.97, at most 1.1 % from 1.6 up; at 0.05 mm the iron's volume form gave 11 N where the truth is about −33 N), while
iron against iron or next to a winding cost 1e-4 to 1.2 % even below one element.

## Bodies in contact: the virtual gap

The force between two bodies that touch depends on the variation that defines it. Opening a vacuum gap between them
gives the stress of the gap's field; a deformation that decays inside the neighbouring body deforms its material and
gives a traction smaller by a factor of μ_r for a linear material. The force between touching bodies is defined here
as the **gap-opening force**, the holding force of the contact. For an infinitesimal gap the field in the gap follows
from the contact alone: B·n is continuous and so is H_t, so the gap's field is

B_g = B_n n + μ0 H_t,

and the traction on the body is the vacuum stress of that field, t = [(B_g·n) B_g − |B_g|² n/2]/μ0 (normal part
B_n²/(2μ0) − μ0 H_t²/2). The force on a body in contact is the surface integral of the vacuum traction on its faces
whose other side is not magnetic plus this traction on its contact faces: the two form one closed surface around the
body. The neighbour receives the opposite traction at each point. In the potential formulations B_n is continuous
(the engines take the mean of the two sides) while H_t is only weakly continuous; the engines take it from the side
of lower secant permeability (the mean of the two at equal permeability, so that a bonded contact of one material
balances exactly) and report the difference from the other side's value (`Ht_jump_relative`) and the contact's part
of the force evaluated with each side's H_t alone (`Fz_Ht_body_N`, `Fz_Ht_neighbour_N`; 3D `F_Ht_body_N`,
`F_Ht_neighbour_N`). The error bar is the range spanned by the reported part and these two, not the spread of the two
alone: with one nonlinear law on both sides the less permeable side at a point is the one with the larger |H|, so the
reported part is larger in magnitude than either one-sided part (a plunger in a sleeve, one law, mesh 0.25 mm: the
plunger's 67.1 N reported, 75.7 and 73.7 N one-sided, 70.6 N from resolved gaps; saturated -898.7, -887.6, -889.7
against -893.1 N), and the reference lay inside that range in all the cases measured. The rule itself is the measured
best: with dissimilar materials (the plunger and the sleeve, knee law against μ_r 20 both ways, 5e4 and 2e5 A-turns)
the less permeable side was the closest of the three candidates (it, the other side, the mean) in all four cases, by
factors of 3 to 50. A face shared with a superconductor has B_n = 0 in the gap:
t = −(μ0|H_t|²/2) n with H_t from the magnetic side (its tangential part: the normal part of the discrete H, a
discretization error, is dropped, so the superconductor's face and the magnetic body's face carry equal and opposite
loads). A deformation velocity that is one on the contact's vertices and decays inside the neighbour would give the
material-side value (the traction of the material's stress H Bᵀ − (H·B/2) I), so no layer is used at a contact; the
accuracy is that of the surface form. With a tangential field on the contact it converges slowly ("Accuracy,
measured": a plunger in a sleeve), so the range above and the cluster's residual (below) are the error estimates to
quote.

**Resolved gaps.** A resolved gap of width g changes the field in two ways. Through a magnetic circuit of length L
(a pot core and its armature, a C-core) the force falls as F0/(1 + g/g_c)² with g_c ~ L/(n_g μ_r), so a sweep over
meshed gaps approaches contact only for g ≪ g_c, which at high permeability is below any meshable gap. And where the
gap meets the outside (its mouth) the field is singular, so the force approaches its contact value as g^α. The
exponent is empirical and depends on the regime: 0.77 for a sphere cut across a uniform field, whose halves meet the
outside at a smooth equator; 0.39 and 0.65 for an armature on a pot core at μ_r = 30 and saturated, with sharp edges
at the contact line; 0.77 to 0.84 with the flux across a flat contact, 0.6 to 1.1 with a tangential field in
saturating iron (knee and table laws), 0.3 to 0.4 for μ_r = 20 with a tangential field. Neither a polynomial in g nor
the circuit form extrapolates that (a quadratic through 0.5 to 4 mm misses the split sphere's closed form by 1.3 to
2 %); Aitken's extrapolation over halving gaps (0.5, 0.25, 0.125 mm) reaches it to 0.2-0.3 % there, and it and the
linear extrapolation through the two smallest gaps differ by 0.2 to 0.7 % over the cases measured, which bounds what
a gap sweep certifies. No single extrapolation is the method.

## Clusters of touching bodies

Bodies that touch one another, superconducting and magnetic in any mix (windings are not bodies here), form a
cluster (`forces.clusters`, 3D `static.forces.clusters`: `bodies`, `regions`). A cluster touches no other source of
stress, so the volume form (2) with g = 1 on all its bodies gives its total force exactly in the sense of (3): `Fz_N`
(3D `F_N` and `torque_Nm`), with `layer_thickness_m` and `layer_min_elements`. Each body's own force stays the surface
form with the contact tractions; these are opposite on the two sides of each contact, so the bodies' forces add up to
the surface form around the cluster, `bodies_Fz_sum_N` (3D `bodies_F_sum_N`). The residual (`residual_Fz_N`, 3D
`residual_F_N`) is that sum less the total; relative to the cluster's largest force (`residual_relative`) it is a
lower bound on the error of the split (opposite errors of two bodies cancel in it). Above 1 %, and for every cluster
with a superconductor, the coded warning `forces.contact_split` says so. A force concentrated along a contact line,
which no face traction carries, is the usual cause: a superconducting disc (r 30 mm, 10 mm thick) flush on a knee-law
cylinder of the same radius in a solenoid (5e4 A-turns) has per-body forces −82 and +352 N at a 0.5 mm mesh (moving
by tens of newtons per halving), against +297 and −30 N from resolved gaps, while the cluster's total closes with the
winding's −262.7 N to 2e-5 and the residual is only 8 N (2.2 %). Quote the cluster's total, and for the forces between the bodies resolve a small
vacuum gap. A cluster that touches a winding, a thin layer, a grid's edge or the outer boundary has no total
(`touches`).

## The interaction potential

With a background, or a persistent circuit, the static engines report the force potential Π_c (design_format.md,
"Energies and forces with magnetic materials"):

Π_c = ∫ [ w(B_tot) − |B_bg|²/(2μ0) − B_bg · B_u/μ0 ] dV − ∫ J · (A_u + A_bg) dV − Σ_k I_k Φ_k.

Its derivation: the reaction field u minimizes the functional of the solve, whose value at the solution, with the
terms that do not depend on u added back (w(B_bg) and (ν − ν0)|B_bg|²/2 in magnetic material, |B_bg|²/(2μ0) in a
superconductor's elements, −∫ J · A_bg of the driven windings), is Π_c. By the envelope theorem its derivative with
respect to a rigid motion of a body is the partial derivative at the frozen solution, which is minus the force at
fixed currents (driven windings), fixed linkages (persistent circuits, whose currents are the multipliers of the
constraints) and fixed fluxoids (superconductors). Without the superconductors' own elements the derivative would give
a third of the force on a superconducting sphere in a gradient: Π_c includes them, and reports them as
`superconductors_J`.

Without a background the force is +∂W'/∂x at fixed currents (driven windings) and −∂W/∂x at fixed linkages and
fixed fluxoids, so the co-energy is the wrong potential for a persistent circuit (measured: +∂W'/∂z = +1942 N where
the force is −2097 N; −∂W/∂z is right), and with driven and persistent sources together neither is a potential. With
a persistent circuit the engines therefore report Π_c without a background too (the same formula with B_bg = 0: W
less Σ I Λ over the driven windings), one potential for every case.

## Magnetic loads for the mechanics

The total force and torque on a body are unique, and so is the total stress t: it is divergence-free, and its
traction is continuous with the vacuum Maxwell stress. Inside a magnetic body the field carries the part

τ = sym(H Bᵀ) − π I

of it, and the elastic law acts on t − τ. π = μ0|H|²/2 by default (the dipole, or Kelvin, form: moments conserved per
unit mass), or π = H·B − w with `mechanics.magnetic_stress_form: "minkowski"` (it differs by the pressure ∫ μ0 M·dH).
Both reduce to the vacuum Maxwell stress as M goes to zero. The mechanics (both engines) therefore loads every
structural magnetic region with

1. the Maxwell traction on each of its faces whose other side is another region: the vacuum traction of that side's
   field, the virtual-gap traction on a face shared with another magnetic region (equal and opposite on the two sides
   of a bonded contact, where it cancels), −(μ0|H_t|²/2) n on a face shared with a superconductor; and
2. the volume load −∫ τ : ε(v) dV, which has no resultant and no moment.

No gradient of H is formed. A surface traction alone is not offered: it would strain a weakly magnetic body by the
free-space Maxwell stress (a sphere of susceptibility 1e-3 in 5 T by 7.5e-5, where its mechanical stress is 10 Pa),
whereas with τ the strain of a sphere of μ_r = 1.001 in 1 T is of order χ² (9.6e-13 in closed form). The reported
stress is the total t; `sample_mech` gives τ as `tau_rr`, `tau_zz`, `tau_hoop`, `tau_rz` (axisymmetric). For a body
whose force is the volume form, the difference between that force (and in 3D its torque) and the traction's
resultants is added as a body force (uniform, plus in 3D the field of a rigid rotation about the body's centroid),
so that the applied net load is the reported force. The same holds for an isolated superconducting body (its
pressure's resultant corrected to its volume form) and for a bonded cluster of touching bodies (the resultant of all
its surface loads corrected to the cluster's total, when all its regions are structural); the bodies' split inside
the cluster is left to the surface loads. `mechanics.checks.magnetic_net_load` lists per group the surface loads'
resultant, the force and the correction, and the coded finding `mechanics.net_load_correction` gives the ratio of
the correction to the load scale (the integral of the loads' magnitude): info from 1e-3 to 1e-2, a warning above. For
an isolated body it measures the surface load's discretization error and falls under refinement (a saturated core
with sharp corners: 8.9e-3, 3.7e-3, 1.7e-3 at the design's mesh, half and a quarter of it); for touching bodies with a
superconductor it is mostly the contact line's force that the surface split misses, and falls slowly. When only some
bodies of a cluster are structural the total cannot be applied to a part of it: those bodies carry their part of the
surface split uncorrected (a superconducting disc flush on iron, the disc alone structural: −81.7 N applied where the
closing-gap force is about +297 N), and the coded warning `mechanics.cluster_partly_structural` says so. A superconductor's face bonded to magnetic material carries
μ0|H_t|²/2 (the tangential H of the material), the same contact stress as its force and as the magnetic body's
face, so the two balance. A region that is magnetic and carries a
winding's current is refused (`mechanics.magnetic_current_region`): div τ already contains the force on the current.
The loads take the law at the static field; where it is not finite there (a static solve that ended with
`law_not_finite`), no load and no stress is defined: the elasticity is not solved, `mechanics` is null and the coded
warning `mechanics.load_not_finite` says so.

## What is reported

- Axisymmetric engine: `forces["superconductor:<body>"]` holds `Fz_N` (the reported force: the volume form, or the
  surface form as the fallback) and `method` (`"volume (eggshell) Maxwell stress"` or `"surface Maxwell stress"`).
  The closure sums `Fz_N`. The surface form is `forces.distributions.<body>.Fz_N`, the integral of the body's
  distributed surface traction.
- 3D engine: `forces.superconductors.<body>` holds `F_N` and `torque_Nm` (the reported values), `F_surface_N` (the
  surface form), `method` and, for the volume form, `layer_thickness_m` (δ_max) and `layer_min_elements`.
- Magnetic bodies: axisymmetric `forces["iron:<region>"]` / `forces["magnetic:<region>"]` with `Fz_N`, `method`,
  and for the volume form `Fz_surface_N`, `layer_thickness_m` and `layer_min_elements`; 3D
  `forces.magnetic_materials.<region>` with `F_N`, `torque_Nm`, `F_surface_N`, `method` and `layer_min_elements`
  (`layer_thickness_m` for the smooth layer). A body in contact has `contact`: per neighbour its part of the force
  (`Fz_N`, 3D `F_N`), the same with each side's H_t (`Fz_Ht_body_N`, `Fz_Ht_neighbour_N`; 3D `F_Ht_body_N`,
  `F_Ht_neighbour_N`), the contact's `length_m` (meridional) or `area_m2`, and `Ht_jump_relative`. `touches` names
  what a body touches besides its magnetic neighbours. The closure sums the reported forces.
- Clusters: `forces.clusters` (3D `static.forces.clusters`), per cluster `bodies`, `regions`, the bodies' sum, and
  for a cluster that touches nothing else the total `Fz_N` (3D `F_N`, `torque_Nm`), `method`, `layer_thickness_m`,
  `layer_min_elements`, `residual_Fz_N` (3D `residual_F_N`) and `residual_relative`.

## Accuracy, measured

Relative errors of the reported force (volume form) and of the surface form on the same solves
(`tests/test_superconductor_force.py`; references in `tests/_sc_force_reference.py`).

A superconducting sphere (R = 0.1 m) in B = (B0 + G z) e_z − (G r/2) e_r, F_z = −(2πR³/μ0) B0 G exactly:

| engine, order | mesh (surface size) | volume form | surface form |
|---|---|---|---|
| axisymmetric, 1 | nested refinement from 10 mm: observed order | 1.93, 1.96 | 0.78, 0.88 |
| axisymmetric, 2 | the same | 3.99, 4.03 | 1.95, 1.99 |
| axisymmetric, 2 | 20, 10, 5, 2.5 mm | 3.8e-4, 5.1e-5, 2.5e-6, 1.5e-6 | −2.9e-2, −1.1e-2, −2.8e-3, −7.7e-4 |
| axisymmetric, 3 | 20, 10, 5 mm | 1.1e-5, −1.7e-7, −7.2e-8 | −1.8e-3, −4.6e-4, −5.7e-5 |
| 3D, 1 | 40, 20 mm | −2.4e-2, −2.6e-3 | −0.33, −0.15 |
| 3D, 2 | 40 mm | +4e-4 | −5.5e-2 |
| 3D, 2, a sphere of R = 0.08 m centred or off the axis (B0 = 0.5 T, G = 4 T/m) | 40 mm | −0.7 % to −1.2 % (one component −4 %) | −8.8 % |
| 3D, 2, the same | 20 mm | within 0.2 % per component | |

The observed orders under nested refinement (which keeps the geometry fixed, so the successive differences measure
the discretization alone) are the theory's: about 2p for the volume form, p for the surface form. At order 1 the
geometry is the fixed faceted one, whose corners of angle π − θ between facets limit the rate to 2π/(π + θ): 1.94
for θ = 0.1 rad, as measured (1.93, 1.96). On remeshed series the axisymmetric order-2 and order-3 errors stall at
1e-6 and 1e-7, the size of the linear solves' and the curved geometry's own errors. In 3D at order 2 the +4e-4 of
the first table is one favourable mesh: the same surface size on a smaller sphere, centred or off the axis, gives
−0.7 % to −1.2 % (one component −4 %), and halving it gives 0.2 %. Order 2 at a surface size of about R/2 is a
percent method, not a 1e-4 one.

Other cases:

- The sphere 4.4 mm from a coaxial winding (the layer thins from 35 mm to 2.2 mm towards it), axisymmetric order 2,
  5 mm: −5.7e-5 against the exact series, closure with the winding's J × B 5.1e-5 (surface form −7.2e-3); order 3:
  −3e-6. 3D, order 2: a winding 7 cm away −0.95 % (surface form −7.2 %), one 2.1 cm away −0.72 % (surface form −8.1 %).
- Two superconducting spheres 2 cm apart in a uniform field: their forces cancel to 1.3e-5 (order 2, 5 mm) and 4.9e-8
  (order 3); the surface forms to 5.7e-3.
- A superconducting disc (a sheet) above a winding: the volume form closes with the winding to 1e-6, where the surface
  form, which samples the singular field at the sheet's edges, is 3 to 12 % off and does not settle.
- A superconducting tube (8 m long, 5 mm wall) shifted 1 m along the axis of a solenoid: closure with the winding
  7e-7 to 2e-5 at bulk element sizes 0.5, 0.25 and 0.125 m; the surface form is 50 to 72 % off (the axial force acts
  on the tube's 5 mm ends, at its singular corners). Centred (zero force by symmetry): 0.002 N for the volume form,
  −60 N for the surface form, against a radial load of 1.1e5 N.
- The CORE template (zero axial force on the cavity by symmetry): −8.7 N with the surface form, +0.04 N with the
  volume form; the closure of all forces goes from 2.5e-5 to 3.6e-7 of the largest force.
- A superconducting sphere (R = 0.06 m) 4 cm from a μ_r = 1000 sphere in a uniform 1 T field: the axisymmetric
  engine converges to +3584.48 N (five digits at order 2 and 3; the surface form at order 2 was 0.17 % low on the
  meshes used before). 3D, surface size 3 cm: order 1 −24 %, order 1 at 1.5 cm −8.6 %, order 2 −1.5 % (surface form
  −20 %, −21 %, −4.2 %). At order 1 the magnetic sphere's force has the same error (−24 %, −8 %): it is the error of
  the order-1 field in the 4 cm gap, which the two forces now share, and they close to 0.4 to 0.9 %.

Magnetic bodies (`tests/test_forces_energy_axi.py`, `tests/test_forces_energy_3d.py`; references in
`benchmarks/force_energy_reference.py`): a sphere (a = 0.1 m) of a saturating knee law, a tabulated law or μ_r = 10 in
B_z = B0 + G z (G = 0.5 T/m), F_z = G m exactly for a constant gradient:

| engine, order 2 | mesh (surface size) | volume form | surface form |
|---|---|---|---|
| axisymmetric | 10, 5 mm | ≤ 1.6e-5, ≤ 5.4e-6 | ≤ 5.7e-3, ≤ 2.5e-3 |
| 3D (one-element layer) | 50 mm (a/2) | +0.0097 % (knee 0.3 T), +0.058 % (knee 1 T), +0.042 % (μ_r 10) | −9.9 % to +1.1 % |
| 3D, the same, surface size × 0.9 to 1.1 | 45 to 55 mm | −0.085 % to +0.15 % (transverse 0.08 % to 0.25 % of the force) | −1.5 % to +5.3 % |
| 3D (one-element layer) | 25 mm (a/4) | −0.085 % to −0.044 % | −2.8 % to +1.3 % |

The smooth layer of the axisymmetric engine (0.1 of the body's diagonal) is under an element thick in 3D at a/2, and
there it gave +0.46 % to +1.69 % on the same sweep, the reason the 3D engine keeps the one-element layer. The virtual
work −G ∂Π_c/∂B0 on one mesh agrees with G m to 2.4e-5 (axisymmetric) and 6.6e-5 to 2.0e-3 (3D, a/4); Π_c itself to
3.0e-5 and 6e-4 to 2e-3.

Contacts: a sphere cut across a uniform field (0.3 and 1 T), the gap-opening force −π a² μ0 M²/4: 0.21 % (axisymmetric,
5 mm), its contact part 2.7e-5; the sphere cut by a 45-degree cone (H tangential to the contact): 0.23 to 0.25 %, the
contact part 1.8e-5 (the vacuum formula with the material's field gave the wrong sign). Resolved gaps of 0.5, 0.25 and
0.125 mm extrapolated by Aitken's method reach the closed form to 0.25 % and 0.14 %. 3D (order 2): across 2.7 % of the
force (0.6 % of the parts' sum, the curved half's surface form); along the field at 1 T, 5.3 % at a/4 and 1.45 % at a/8
(rate 1.9: the curved half's surface form; the contact part is 0.3 % and 0.06 %). An armature on a pot core (sharp
edges at the contact line): 70.2 N at μ_r = 30, inside the bracket of a resolved-gap sweep (the smallest gap's
57.9 N and Aitken's 75.4 N); saturated 3194 N, above the smallest gap's 2997 N and 1.0 % above Aitken's 3161 N, the
sweep's estimate of its upper bound: the surface form along the contact line's sharp edges is a percent-level
estimate.

Contacts with a tangential field converge slowly. A plunger (r 15 mm) in a sleeve, in contact over a cylindrical face
50 mm long, in a solenoid, against resolved radial gaps of 0.05 to 1.6 mm (each body's volume form): at a mesh size
of 1, 0.5 and 0.25 mm at the contact the saturated plunger (knee law, 2e5 A-turns) gave −915.5, −902.7 and −898.7 N
against the gaps' limit −893.1 N, the knee law at 5e4 A-turns 57.4, 65.2 and 67.1 N against 70.6 N, μ_r 20 299.4,
301.4 and 291.8 N against 277 to 282 N; the sleeve's force is not monotonic (±4 to 5 %), and the contact part moves by
3 to 4 % per halving (`Ht_jump_relative` 0.06 to 0.01). The sign and the limit are right, the rate is h^0.6 to h^1.3.
The split sphere and the cone (smooth contact lines) are the favourable cases.

Two magnetic materials in contact (the cone cut, the polar piece of the knee law, the rest μ_r 10, uniform 1 T): the
polar piece's 7714 N (its own H_t: saturated, it is the less permeable side) against resolved gaps of 0.5, 0.25 and
0.125 mm extrapolated to 7771 N (linear) and 7806 N (Aitken); with the rest's H_t it would be 7802 N, and with the
mean 7758 N. All three lie within 1.2 % of extrapolations that themselves differ by 0.45 %, so this case does not
discriminate between the candidates (the plunger and sleeve family above does); the extrapolations lie in the range
of the reported and the two one-sided values, widened by their own 35 N spread. At 0.3 T the two sides' H_t differ by
0.1 % of the contact part.

Clusters (axisymmetric, order 2): a superconducting sphere (r 0.05 m) bonded inside a knee-law shell (to 0.08 m) in
B0 + G z, without a contact line: the bodies' forces add up to the cluster's volume form to 1.0e-4 to 4.4e-4 of the
largest (B0 1 and 3 T, 5 and 2.5 mm). In 3D (surface size 0.02 m) the cluster's total agrees with the axisymmetric one
to 2e-4, while the bodies' surface forms leave 1 % in z and a spurious 216 N across (17 % of the largest force, 6e-4 of
the load scale: the surface form is a small difference of large pressures). The superconducting disc on the iron
cylinder (flush and inset, 5e4 A-turns, 0.5 mm): the cluster's total closes with the winding's force to 2e-5 and 5e-5,
and lies 1.6 % and 0.2 % from the resolved-gap per-body sums; the residual is 2.2 % (flush) and 12 % (inset) of the
largest force. Flush, the bodies' errors are opposite (−82 and +352 N against +297 and −30 N), so the residual
understates the split's error: it is a lower bound, not an error bar, and a cluster with a superconductor is warned
about whatever its residual.

## Limits

- The volume form needs a layer of vacuum around the body. A background field is allowed (it is a vacuum field in
  the layer); a background grid whose interpolant is not exactly curl-free leaves a residual of the size of its
  interpolation error.
- Off the default path (the general background kinds) the background's own stress T(B_bg) is left out of the
  integrand (the smooth layer, and the 3D one-element layer of a magnetic body), which becomes T(B_r + B_bg) − T(B_bg)
  (B_r the reaction): its integral over the layer is zero for a background that is a vacuum field in the body and the
  layer, but near a point dipole just outside the domain it grows as 1/r^6, and its quadrature on the air elements
  there swamped the force. Measured in 3D (order 2, a mu_r 10 sphere of radius 0.05 m below a dipole 0.002 m outside
  the domain sphere, 4 mm elements on the sphere, 0.03 m from the dipole): with the term the smooth layer gave -1400 %
  (-394 % with 3 mm elements 0.025 m away; at order 1 -1070 %), the one-element layer -0.47 % (its elements, next to
  the body, are far enough from the dipole); without it -0.48 % and -0.48 % (3 mm: +0.29 % and -0.72 %). In 2D the
  term changes the force by at most 3e-4 of it. With the obstacles of the next item the elements where the term was
  large are no longer in the layer, and on these designs it then changes the force by less than 1e-4 of it; it stays
  out of the integrand because it is zero in theory. The default path (a uniform field, a grid about the z axis)
  keeps the full stress.
- Next to a point dipole the cross term B_r . B_bg still changes by orders of magnitude across an air element that
  reaches near the dipole, which the layer's quadrature does not integrate. An element with a vertex (2D: a node)
  nearer to a dipole than half its own diameter is therefore an obstacle of the layer, "the neighbourhood of a
  background dipole": the one-element layer then gives way to the smooth layer, which thins near it, and a body whose
  layer it touches keeps the surface form, with a warning that says how to get the volume form back (refine the air
  between the body and the domain sphere: `mesh.size`, or a vacuum region with its own `mesh_size` in the gap; or move
  the body). Measured in 3D (order 2, a mu_r 10 sphere of radius 0.05 m, 4 mm elements, below a dipole 0.002 m outside
  the domain sphere; h/d the largest diameter over distance to the dipole of the layer's elements, varied by the air's
  size and by a vacuum region in the gap): before the rule the volume form was within 0.85 % up to h/d 2.04 with the moment along the line to the body (1.0 % at
  h/d 1.68 with the moment across it), -1.6 % to
  -2.2 % at 2.6 to 2.8, and -3.1 % to -22.6 % (transverse up to 10 %) from h/d 10.5, where layer elements bridge from
  the sphere to the domain sphere next to the dipole, with no finding, also at indicator values 0.76 to 0.99 (air
  `mesh.size` 0.05 and 0.08 m). With it those cases report the surface form with the warning (-1.9 % to -3.8 %), and
  refining the gap brings the volume form back (-0.19 % with `mesh.size` 0.015 m at 0.02 m from the dipole, -0.77 %
  with a vacuum region in the gap at 0.04 m). Cases whose layer elements stay below h/d 1.7 keep the volume form. The rule removes the bridging
  failure; it is not an accuracy statement for coarse air: with `mesh.size` 0.08 m around the same sphere the volume
  form is off by 1.4 % to 2.9 % with no finding (Pi_c by 0.8 % to 1.5 %, so the field itself is under-resolved;
  still 1.6 % with the dipole 0.32 m away), and with 0.03 m by 0.2 %. Resolve the air around a body whose force
  matters.
- A grid background is zero outside its box, so its edge is a current sheet and a sheet of div B. The elements the
  edge crosses are obstacles: the layer thins towards them and g is 0 on them (the gradient sphere in boxes ending
  0.025 and 0.01 m from it: 3.3e-5 and 1.2e-5 at order 2, 5 mm, as without an edge; before the edge was an obstacle,
  -4.6 % and -44 %). When the edge crosses the elements next to the body (it cuts the body, or the mesh does not
  resolve the gap between them) the body keeps the surface form, with a warning naming the edge.
- A background loop's wire is a current where the identity needs div T = 0: the elements within one of their own
  diameters of it are obstacles in the same way (a point dipole needs no such rule: it lies outside the domain
  sphere, `background.dipole_in_domain`, so never inside a layer). Before, a wire inside the layer put
  part of the force on the wire into the body's (a superconducting sphere of radius 0.05 m, 2D, order 2, surface
  elements 2 mm, a coaxial loop 0.018 to 0.006 m from it, the layer 0.0173 m: +3.8 %, +112 %, -40 %, -165 %, -195 %);
  after, 1.6e-5 to 1.1e-4 (2D) and 6.4e-5, 6.8e-5 (3D, tilted loop 0.025 and 0.015 m away). The cost is a layer
  thinned near the source: a mu_r 10 sphere on a coarse mesh (0.02 m) with the wire 0.025 m away, 3.8e-3 against
  7.3e-4 before (1.4e-4 with 5 mm elements on the sphere).
- A magnetic body in contact with another magnetic body, or touching a winding, a superconductor or a thin layer,
  keeps the surface form (with the virtual gap at contacts): a few-percent method at the meshes where the volume form
  is at 1e-4 or better, slowest at sharp edges where the contact meets the vacuum (the contact line) and on contacts
  with a tangential field. The split of a cluster's force among touching bodies is an estimate (its residual says how
  good); the cluster's total is the volume form.
- Where the field is singular (a sharp edge of the body, an obstacle's corner inside the layer) the rate is limited by
  the singularity, as for every other quantity of the solution.
- The rate 2p needs g smooth. g's gradient jumps where the nearest point of the body's surface jumps (the medial
  axis of the vacuum: a bore narrower than 2δ, a concave body) and where δ switches from δ_max to d_o/2; there the
  rate lies between p and 2p. The identity itself holds for any g.
- The mechanics solve applies the surface traction (`distributions`) as the magnetic load of a superconductor, and
  corrects its net load (or that of the bonded cluster it belongs to) to the reported force by a body force ("Magnetic
  loads for the mechanics"); `mechanics.checks.magnetic_pressure_net_load` lists, per superconducting body, the
  applied surface load next to the reported force. Stresses set by the local pressure keep the surface form's local
  error.

## References

- J. L. Coulomb, "A methodology for the determination of global electromechanical quantities from a finite element
  analysis and its application to the evaluation of magnetic forces, torques and stiffness", IEEE Trans. Magn. 19,
  2514 (1983).
- F. Henrotte, G. Deliége, K. Hameyer, "The eggshell approach for the computation of electromagnetic forces in 2D
  and 3D", COMPEL 23, 996 (2004).
- I. Babuška, A. Miller, "The post-processing approach in the finite element method, part 1: calculation of
  displacements, stresses and other higher derivatives of the displacements", Int. J. Numer. Methods Eng. 20, 1085
  (1984).
- R. Hiptmair, A. Paganini, S. Sargheini, "Comparison of approximate shape gradients", BIT Numer. Math. 55, 459
  (2015).
