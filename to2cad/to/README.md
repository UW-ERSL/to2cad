# TO reconstruction (topology-optimized parts)

## Inputs, sizes and units (every route)

Every route reads the STL files only: a case folder (one `*_design.stl` and at most one envelope STL) or a design
STL with `--envelope`. `inputs.py` (shared by `run_plates`, `swtruss`, `swframe`, `swsweep`, `swbars`, `sweepref`)
returns the TO (its largest piece) and the original: an envelope STL that is a box becomes that box (corners
without float noise), any other envelope its exact model (`to2cad.cli`, once, in `out_<envelope>/`), and without
an envelope the TO's bounding box grown by 0.005 x its diagonal. The holes of an exact envelope are the hubs of the
frame and hub routes; a box has none, and members then end on its faces. Every route takes the same options:

    python -m to2cad.<route module> CASE|DESIGN.stl [--envelope ENV.stl] [--name NAME] [--tol 1] [--sw-units mm|in|m]

**Sizes:** every length a decision uses is a fraction of the bounding-box diagonal. The constants stay written in
the mm of the part they were set on (`size.REF_CANTILEVER` 128.06 mm: plates, height fields, planar trusses;
`size.REF_KNUCKLE` 156.92 mm: 3D frames; `size.REF_CRANKARM` 162.40 mm: hubs and web, swept members, slot bars),
and `size.set_size(L)` scales them by L / REF. On those parts the results are unchanged. Grids of round values (corner
radii, joint coordinates) scale by the power of ten nearest to L / REF, so rounded values stay round numbers.

**Units:** they decide nothing. One STL unit is taken as m when the diagonal d (in STL units) is below 1, in for
1 <= d <= 20, mm above 20 (`core.unit_rule`); `--sw-units` overrides it. The meshes are scaled to mm with that
unit, so STEP files and CadQuery scripts are in mm, and the SolidWorks script shows that unit (`DOC_UNITS` and `MM`
at its top, `swgen.with_units`; decimals: mm 2, in 3, m 5; dimensions rounded in the unit shown). The exact
pipeline uses the same rule for its SolidWorks scripts (see the main README).

**Target tolerance (`target.py`):** the detail levels 1-5 are gone. The TO's element size is estimated as
e_est = the longest side of the bounding box / 100 (a TO mesh of about 100 elements across its longest side), and
the target is T = `--tol` x e_est (default 1). T sets only what bounds the error by construction: the fewest
classes of radii, widths and depths that move no value by more than (CLASS + ROUND) x T, the rounding (significant
digits and the joint grid), and in the plate route the line fit tolerance (PATH x T) and the largest profile error
(T). Settings that fit a skeleton (frame, truss, bars, swept members) and topology settings (spur length, smallest
void, most sides per void, height-field plates) stay fixed at the former default level: near a junction the
skeleton leaves the members' axes by about a radius, so a skeleton tolerance below that adds false joints and raises
the error (rod frame, T = 1 mm: tolerance 1.24 mm gave p95 5.5 mm and 21 joints; 3 mm gave 0.88 mm and the 9 true
joints). Nothing is retried: every route writes NAME_report.txt with e_est, T, the two-way surface distance to the TO
mesh (p95 and max, each judged against T: a spike or a lost fillet covers too little surface to move the p95), the
volume error and the independent parameters of the SolidWorks script, and the user decides.

**Height fields as pockets (`hfpockets.py`, 2026-12-12):** a height field as a casting designer would model it:
the footprint plate (the mid-plane section, fitted as in the plate route) through the depth, one drafted pocket per
thin region from each face down to a tilted plane floor, and a floor fillet. In SolidWorks: a plane through three
points of a 3D sketch for each floor, a Cut-Extrude with draft up to it from the top face, the same from the bottom
face up to the mirrored plane (a Mirror of a cut up to a surface keeps the upper plane as its end), and the floor
fillet as re-entrant-edge fillets. Confirmed in SolidWorks 2025 on cantilever 2. A drafted cut's outline is opened
by the draft offset (SolidWorks makes no drafted cut whose offset changes shape); a tapered pocket end that the
opening removes gets a shallower cut, its outline opened by 1/3 or 2/3 of the offset, down to a level plane.

    python -m to2cad.to.hfpockets CASE [--name NAME] [--tol 1] [--plot] [--no-sw]

Features that change the part by less than T are left out and listed in the report: an outline fillet or floor
fillet whose sag r (1/cos(turn/2) - 1) is within T (a sharp corner instead), and a tapered-end cut whose mean and
largest change are within T, or that does not bring the part closer to the TO there.

At --tol 1 (T 1.2 mm; p95 / max to the TO, volume; 0058): cantilever 2: 2 cuts per face, draft 25 deg, no
fillet, 1.00 / 2.84 mm, -2.3 %; cantilever 4: 7 cuts, draft 35 deg, 0.73 / 4.73 mm, +0.0 %; cantilever 6: 2
cuts, draft 20 deg, 1.01 / 3.13 mm, -3.4 %. Footprint plates have 49 / 58 / 103 independent dimensions
(stand-in); SolidWorks prints the total with the pocket sketches. Not covered: struts thicker than the web inside a
pocket (cantilever 5 and 8: cut away), depth axes other than z. The route table still sends height fields to the
step model (run_plates --mode heightfield).

**Height fields as lofted pockets (`hflofts.py`, 2026-12-13):** the same footprint plate; the pockets come from the
thickness map's merge tree. A depression (t < H - T) is followed down in steps of T until it divides into basins
(a flat shelf at that level) or ends (its own floor plane, robust, possibly tilted). Each node is a loft cut through
closed splines: its outline where its wall starts (the top face or its parent's shelf), its outline at its bottom,
and intermediate level contours where the straight wall between two sections misses the TO's contour by more than T.
Each curve is its own fit (the fewest evenly spaced points within 0.5 T); the wall draft is the
TO's (no global angle); each section lies inside the one above it within T; at most MAX_MIDS (3) intermediate
sections. Sections stay inside the part (the TO's outline and the fitted footprint plate), up to EDGE_OUT x T past
its edge and not into narrow notches: curves run further out bridged a notch and left fins (case 2, 0060). If a
loft through all its sections fails in SolidWorks, the script tries the top and bottom sections only (their own
reference volume). Depressions reaching an open edge run on
outside the part. The reference model subtracts meshes (manifold3d): OCC's cuts with spline lofts are unreliable;
`--step` writes a STEP file from OCC cuts when they agree with the mesh model.

    python -m to2cad.to.hflofts CASE [--name NAME] [--tol 1] [--plot] [--no-sw] [--step]

Build-up (0063): the candidates are the tree's pockets that cover at least SHARE_MIN = 1 % of the TO's surface
(both faces; 0066: p95 leaves out the worst 5 %, so a smaller feature can hardly move it), a child once its parent
is in, and, for each, its
intermediate sections in the order the rule picks them. From the footprint plate alone, each step adds the candidate
that lowers the error most (ranked on the thickness map), until the part meets T at p95 (the surface distance to the
TO); then it adds a candidate while it lowers the max by more than T. The report lists every step with its pockets,
fit points, p95 and max: the tradeoff between model complexity and the target. The default target is --tol 1, as in
the other routes (0064; --tol 2 was tried in 0063). In SolidWorks each loft has the
same number of points in every section, and a pocket with intermediate sections is cut one band (two neighbouring
sections) at a time: through three or more sections SolidWorks fits one smooth surface, which crossed itself.
When the footprint plate is cut straight through the depth only, SolidWorks builds the upper half (the plate from the mid-plane to the top face), cuts the pockets from the top face and mirrors the body about the mid-plane, merged: the bottom face is the top face's mirror image by construction, and no loft is solved from the bottom (0070; a Mirror of the loft cut features made no feature in case 6, while the same calls worked on a block, patches/mirror_probe). Along the part's edge a section runs 0.75 T outside it, more than the curves' fit tolerance (0.5 T), so a curve does not cross back into the edge (0073; at 0.17 T case 6's first band left chips of the notch edge, which stopped the Mirror). Before the Mirror, any remaining chips the loft cuts leave between a pocket wall and a notch (separate bodies in SolidWorks, each under T^3; the reference drops them too) are deleted with a Delete/Keep Body feature (0071: case 6 had four bodies, which stopped the Mirror). The sections of one loft must not differ much (0078): where one section wraps a feature its neighbour passes over, SolidWorks has no mapping between them and the loft folds (case 2: the floor wrapped the tip of a through-opening in a tongue; case 5: the top had a hairpin along the part's edge). So every section takes in whole the footprint openings it touches (empty at every depth) and loses gaps and tongues narrower than 2 T, and the floor takes the top's inward offset wherever it comes within 2 T of it. With this, cantilever 2, 4, 5, 6 built in SolidWorks with loft cuts only, 0 faults, mirrored; p95 / max against the TO 0.68 / 2.27, 0.69 / 4.12, 1.12 / 3.56, 1.08 / 2.35 mm. Features given up this way are not yet measured or added back as separate cuts. If the loft cuts are incomplete or the half does not mirror (kept within 0.5 % of twice its volume), the cuts are deleted and the pockets rebuilt as loft bodies (loft bosses, not merged) subtracted by one Combine, then mirrored; the log names the construction used and any pocket band SolidWorks could not loft (0077; on cantilever 2, 4, 5, 6, 8 every part mirrored, case 2 by the fallback; case 5 lacks two bands, which SolidWorks lofts neither as cuts nor as bodies). A loft cut joins the sections point by point, a loft body pairs them its own way, so the two differ by a few per cent. If the body Mirror fails, the script reports it and leaves the upper half. Otherwise the pocket cuts are mirrored as features, and failing that the bottom face is cut pocket by pocket. The API stand-in builds the full plate (lofts skipped).

In SolidWorks 2025 (findings 4, probes in patches\loft2_probe): a throwaway spline is drawn first and hidden (the
first spline of a part is put at z 0); level sections are closed splines in 3D sketches; a tilted floor is a closed
spline in a 2D sketch on a plane through three of its points (a 3D-sketch spline on a tilted plane makes no loft);
InsertCutBlend with the sections at mark 1, top down; each cut must remove within 8 % of the reference volume (the
two programs pair the curves' points differently). Fit points must be evenly spaced: through points bunched at
sharp bends (0059) SolidWorks made no loft for 3 of 5 case 4 pockets. Confirmed on cantilever 4 (0060: 5 pockets
with 0 to 3 intermediate sections, both faces, all 10 cuts within -0.2 to +4.2 % of the reference).

At --tol 1 (p95 / max to the TO, volume; 0061): cantilever 2: 6 pockets, 0.49 / 2.06 mm, -0.0 %; cantilever 4: 5
pockets, 0.50 / 4.73 mm, +0.0 %; cantilever 6: 5 pockets, 0.58 / 2.40 mm, +1.6 % (hfpockets 0058: 1.00 / 2.84,
0.73 / 4.73, 1.01 / 3.13 mm). The spline fit points are not dimensioned (the stand-in counts the footprint plate only). Not
covered: struts inside pockets (cantilever 5, 6, 8), fillets (a finish).

Every case study in one run (analyze, route, the route's reconstruction, a summary table in
out/real-to/summary.txt and summary.csv; one NAME_run.log per case):

    python -m to2cad.to.run_cases [data/real-to] [--tol 1] [--only cantilever1 stool1] [--skip-analyze]

Run of 2026-12-12 (18 cases, --tol 1, cloud workspace): 12 reconstructed (plates: cantilever 1 and 3, circular
plate; height field: cantilever 2, 4, 5, 6, 8; truss: cantilever 7; frame: knuckle 3, stool 1, torsion cylinder), 6
with no route (cantilever 9, gegrabcad, knuckle 1: solid mass, class 7; knuckle 2: hybrid 7 + 3 + 6; stool 2 and 3:
plates, class 3). The 8 plate and height-field cases meet T at p95 (0.47 to 0.92 mm) and miss it at the maximum
(1.53 to 6.1 mm); the 4 frame and truss cases miss both (p95 1.67 to 5.47 mm); torsion cylinder: volume -18.9 %.

Results at --tol 1 (2026-12-12; p95 / max distance to the TO mesh, independent parameters):

| case | route | T (mm) | p95 | max | volume | parameters |
|---|---|---|---|---|---|---|
| cantilever 1 | plates | 1.2 | 0.47 (met) | 1.53 (not met) | -1.9 % | 53 |
| cantilever 2 | height field | 1.2 | 0.92 (met) | 4.13 (not met) | -1.1 % | 201 |
| cantilever 7 | planar truss | 1.2 | 1.67 (not met) | 2.90 (not met) | -3.4 % | 32 |
| knuckle 3 | 3D frame | 1.25 | 2.98 (not met) | 5.08 (not met) | +0.7 % | 22 |
| stool 1 | 3D frame | 1.0 | 5.47 (not met) | 6.26 (not met) | -3.8 % | 10 |
| rod frame, 100 across | 3D frame | 1.0 | 0.88 (met) | 1.96 (not met) | -0.5 % | 3 |

Cantilever 1 over the target (plates): tol 0.5 / 1 / 2 / 4 gave 52 / 40 / 38 / 39 segments, 3 / 2 / 2 / 1 corner
radii, p95 0.48 / 0.47 / 0.50 / 0.85 mm, 66 / 53 / 51 / 51 parameters. The rod frame gave the same 9 joints, 12
members and one radius class for tol 0.25 to 4 (p95 0.81 to 1.14 mm): below about 2 e_est its error is the TO
surface's and the model form's, not the settings'.

Checks (2026-12-12): with the constants relative, cantilever Cases 1 and 2 and the knuckle Case 3 frame came out as
before (the parts the constants were set on); then two changes made the fits independent of floating-point accidents
of the scale, and changed them slightly: a void outline starts at its lowest-x point (`lf2.denoise`; shapely's start
point moved with the scale and the greedy side fit followed it: Case 1 now 44 segments, max error 2.12 mm, was 40,
2.21 mm), and a TO voxel equally near two members counts half to each (`frame3d.size_members`; 3 % of the voxels
are such ties: knuckle volume +2.4 %, was +2.6 %). Scaled copies (`--sw-units m`): cantilever Case 1 x10 gives
the same model x10 (segments, errors, radii 2.5/10 mm for 0.25/1 mm, volume -1.5 %); x0.1 differs in one void (42
segments: the section plane at z = 10 passes through 130 mesh vertices, and the slice of the scaled mesh moves by
4 um); stool Case 1 x10 gives the same frame x10 (joints to 5e-15, radii, volume -3.9 %). Open: the stand-in check of
the stool x10 frame fails on the bounding box (34 mm on a 1732 mm part; volume and centre of mass agree).

SolidWorks scripts for topology-optimized (TO) parts, given the original part and the TO result as STL
(case 2). The part is built as plates of the original: each plate is the original between two levels along
an axis, minus cuts (voids and outline notches) fitted to the TO section with straight sides and tangent
fillets. Corner radii come from a few global values, linked in SolidWorks through the Equation Manager.

Modules (run from this folder; they import each other by name and need the to2cad package installed):

| file | role |
|---|---|
| run_plates.py | driver |
| plates.py | plate detection (prism test, voxel run lengths), sections |
| tofit.py | cuts of one plate section; fit settings from the target (set_target) |
| lf2.py | side and fillet fitting primitives |
| radii.py | global corner radii |
| codegen3d.py | CadQuery reference model (checks) |
| swplates.py | SolidWorks script and its check on the API stand-in |

Usage, from this folder:

    python -m to2cad.to.run_plates data/real-to/cantilever/case3 --name cantilever3_d4 --sw --plot

Options: `--tol` (see above), `--radii N` (most global corner radii; 0 = one per corner; default: the fewest, up
to 6, that keep each profile within T),
`--fillet R` (radius on re-entrant edges where plates meet, default 1 mm on the cantilever's size), `--fit-only`.

Outputs in the current folder: NAME_solidworks.py, NAME.py and NAME.step (reference), NAME_standin.log,
NAME_sections.png.

Limits: plates are flat and axis-aligned; material at plate junctions (thickened nodes) is not modelled;
a TO section that does not reach the original outline is not handled; TO-only input (case 1) is not handled.

## 3D frames (hubs on several axes)

When the TO joins hubs on different axes with members running in 3D (the Knuckle: a clevis whose two eyes are on
the x axis and whose boss is on the y axis), neither plates nor the single-axis swept members apply. The part is
then built as a 3D frame:

| file | role |
|---|---|
| hubs3d.py | hubs on any axis: full 360 deg holes (fillets excluded), coaxial holes split, outermost TO ring |
| frame3d.py | 3D skeleton -> joints, straight tapered round members, sphere nodes; mirror symmetry; CadQuery model |
| swframe.py | SolidWorks script (3D skeleton sketch, lofts, revolved nodes, hubs and holes) and its stand-in check |
| sw_probe_frame.py | probe of the SolidWorks calls swframe adds (3D sketch, point-to-plane dimensions, ...) |
| sw_probe_bars.py | probe of the bar calls (3D spline, planes normal to it, lofts along it, fillet by CreateDefinition) |

Usage (the envelope's exact model is built once, in out_<envelope>/):

    python -m to2cad.solidworks.swframe data/real-to/knuckle/case3 --name knuckle3 --plot

Outputs: NAME_solidworks.py, NAME.step and NAME.stl (CadQuery model), NAME_standin.log, NAME_frame.png.
`--tol` sets the radius classes, the significant digits and the joint grid; the Douglas-Peucker tolerance
(PATH_R x the member radius) and the spur length (SPUR x the junction radius) are fixed.

Method (frame3d.fit): voxels of the TO; mirror planes through the original's box centre where the TO is
symmetric (>= 95 % overlap), imposed exactly; the medial curves of the TO outside the hubs as a graph (spurs
pruned, close joints merged); a chain whose inscribed tube comes within reach of a hub ends inside that hub, at a
point deep enough that the member's end section lies inside the hub; chains cut into straight members; joints on
the original's faces pushed inward until their node fits; member radii from the TO's distance transform,
scaled to the volume of the TO voxels nearest each member (area-equivalent), in classes.

SolidWorks model: mirror planes; one 3D sketch "Frame skeleton" with every joint dimensioned to three planes
(a mirror plane along a symmetric axis), so mirror images share one global variable per coordinate; hubs and
holes as extrusions on offset planes (coaxial hubs share their centre variables); nodes revolved on planes through
their skeleton points (they follow the joints); members as lofts between circles on planes normal to their
skeleton lines. Run `sw_probe_frame.py` once on a new SolidWorks version and check its log first.

Overlap (frame3d.JUNCTION = 'overlap', the default): no spheres. Each straight tapered member runs past its free
joints by r cot(a/2), a the smallest angle to another member there (at least 0.1 r, at most r and 0.4 x its
length), so neighbouring members overlap and the outside of a bend is filled; one fillet of radius R_FILLET (half
the smallest member radius) on every edge where members and hubs meet. SolidWorks: the section points stand on
the extensions of the skeleton lines; each member is a straight Loft (the calls of the sphere model, which built
in SolidWorks 2025). Joints are 3D sketch points edited by their X, Y, Z parameters (JOINT_DIMS = False in the
script; True restores the x, y dimensions and the ZLevel planes for z). Reference volumes: each feature adds its
exact volume (OCC's integration) minus its overlap with the earlier features whose boxes meet it, by a fine mesh
intersection (frame3d.steps_mesh); OCC's union of these frames was wrong by several mm^3 on some members (a Monte
Carlo check agreed with the mesh). The stand-in computes its volumes the same way for frame models.

Bars (frame3d.JUNCTION = 'bars'; 'spheres' gives the member and node model above): each chain of
members between junctions or hubs is one bar, a Loft along a 3D spline through its joints (CreateSpline2 with
natural ends, in the skeleton sketch). Its sections are circles on planes normal to the spline at the two ends
and at the interior joints where the radius departs from the linear change along the bar by more than a
tolerance (CLASS x T); between sections the radius changes linearly with the arc length, as SolidWorks
lofts it (`sw_probe_bars.py`: 0.03 % for two sections, 0.12 % for three). No spheres: the bars end at the
junction points, and one fillet of radius R_FILLET (half the smallest section radius) covers every edge where
bars and hubs meet. The reference volumes after each feature come from mesh Booleans (manifold3d) of the CadQuery
features with a first-order correction for the tessellation error, since OCC's Booleans fail where several
swept bars end at one point; the STEP file is then a compound of the features. In SolidWorks 2025 the loft of a
sharply bent bar (Knuckle level 3, Bar 4: end planes 96 deg apart) failed for every variant probed
(sw_probe_bar4*.py: with and without centerline, guide curve, Merge off, new circles, aligned connectors), so
bars are not the default.

Limits: members are round (a flat TO wall becomes a round member of equal area); a hollow hub in the TO (the
Knuckle's boss) is modelled solid; the hubs must come from full holes of the original; TO-only input is not
handled. The stand-in check of the bar model runs with a volume check after every feature, since OCC's fuse
fails on some bars there; the fillet is not checked by the stand-in.


## Planar trusses on the faces (`truss2d.py`, `swtruss.py`)

For a mirror-symmetric TO whose members all lie in faces of the domain (cantilever Case 7: a truss on each z face,
and on the bottom face y = 0 a plate, a bar and a fork whose arms run inclined to the xy plane out to both faces).
Each face structure is planar: a sketch on its own plane, extruded to its depth (no 3D lofts). The 3D medial axis of
the TO confirms the planes: its points lie at z = 0-4 and 16-20 (face trusses) and y = 1.0-2.0 (the base).

Fit (`truss2d.fit`): mirror axis; face layers on the other faces (the section area at a depth from the face is
LAYER x larger in a first piece than beyond it, and the band holds material near the mid-plane: the top chords at
y = 40 are not a layer); each layer fitted as a planar truss in its own plane (`_planar`), its depth by volume; the
face trusses fitted from the material outside the layers, their outline starting at each layer's depth (they stand
on it). `_planar`: projection, pinholes filled, 2D skeleton graph (spurs ending on the outline kept: supports),
Douglas-Peucker members, split where the width steps (a plate running into a bar), joints merged in clusters
(narrower half-width), member lines fitted to their skeleton pixels, joints at the least-squares intersection in
the directions the lines fix (nearly parallel lines keep the skeleton position), width classes, chords flush with
the outline.

Models (`swtruss.py`): per structure, joints, width classes and a depth; one corner radius R. Bars between joints,
chords flush with the outline, mitred joints (bevels for nearly straight continuations, chord ends mitred with the
member carrying on past them), concave corners rounded with R where the fillet fits. The CadQuery script holds the
parameters and the geometry code (edit and run again). SolidWorks: sketch "Truss" on the Front Plane (extruded "t"
on both faces, the second face reusing the sketch) and sketch "Base" on the Top Plane (extruded "tb"); joints
dimensioned from the origin, member edges at "w"/2 from construction centerlines, chord edges at "w" from the
outline, the trusses' bottom edge at "tb"; global variables t, tb, R, w1.., b1...

    python -m to2cad.solidworks.swtruss data/real-to/cantilever/case7 --name cantilever7

Cantilever 7 with the former detail levels (before the target tolerance; stand-in: every feature agrees at every
level, no relation or dimension fails):

| detail | t / tb (mm) | width scale | volume vs TO | independent parameters |
|---|---|---|---|---|
| 1 | 4.875 / 2.64 | 0.80 | -4.2 % | 26 |
| 2 | 4.875 / 2.39 | 0.63 | -3.7 % | 30 |
| 3 | 4.875 / 2.39 | 0.60 | -3.7 % | 30 |
| 4 | 4.875 / 2.40 | 0.63 | -3.5 % | 31 |
| 5 | 4.875 / 2.33 | 0.63 | -3.6 % | 49 |

The face trusses' depth t is the TO's (H - b, the web/truss break), and their member widths are scaled by one factor
so that the volume is the TO's: bars as deep as the TO's members (wide shallow bars of equal volume left an 18 mm gap
between the faces where the TO's members fill to z = 4.9 and 15.1).
Detail 4: voxel overlap 79 % of the TO in the model, 79 % of the model in the TO (TO material missed 1370 mm^3,
largest region 286; extra 1470 mm^3); the root plate runs on past its skeleton's end as far as the TO does near both
faces (x = 55.5), under the face trusses; member centre lines against the
3D medial axis: face trusses median 0.29 mm (90 % within 0.74 mm), base bar and arms median 0.98 mm, at most
2.3 mm where the arms bend after the fork (straight at detail 4; detail 5 bends them). Not modelled: the small
post at the tip between the faces (about 400 mm^3, below the web threshold). Not yet run in SolidWorks; watch the
Top Plane sketch (the stand-in was run with sketches on the plane selected, as the bike hook's SolidWorks 2025 run
showed), the shared sketch for the second face, line-to-line distance dimensions and the equations. The bevel
edges carry no relation, so the sketches may be under-defined there.

## Pattern detection and segmentation (`analyze.py`)

Reads only the two STL files of a case folder (the envelope `*_envelope.stl`, the design domain, and the design
`*_design.stl`, the TO result; the old names `*_domain.stl` and `*_finalIsoBinary.stl` are read too) and writes
`out/real-to/<study>/<case>/analysis.json`, `analysis.txt` and `labels.npz` (voxel segment labels). Steps: frame from the
domain's face normals; voxels; clean-up (TO outside the domain, voids, islands); symmetry (mirrors, C_n);
extrude / height-field / two-layer tests along each frame axis; retained regions (TO = domain); local shape
(rod / plate / blob) at medial points; segments with thickness, plane or line fit, face contact; part class
(1, 2a, 2b, 3-7, or a hybrid). Needs numpy, scipy, scikit-image only.

    python -m to2cad.to.analyze data/real-to/cantilever/case1
    python -m to2cad.to.analyze --all data/real-to

## Routing (`route.py`) and the validation gate (`validate.py`)

`route.py` reads `analysis.json` and picks the method for a case: `plates` (extrude, class 1), `heightfield`
(classes 2a, 2b), `truss` (the planar-truss test passes), `frame` (rods in the part class; a candidate only), or
`none`. The planar-truss test checks what
`truss2d.fit` assumes: the domain is axis aligned (frame deviation below 1 deg), it fills at least 95 % of its box,
the TO has an axis-aligned mirror plane (score at least 0.9), and at least 80 % of the TO's medial material (3D
skeleton, weighted by the square of the local radius) lies within 1.5 local radii plus one voxel of a box face
plane. Lengths are relative to analyze's voxel pitch (diagonal / 300). Writes `out/real-to/<study>/<case>/route.json` with the
command to run (the case folder and the common options) and `sw_units_guess`, the unit rule's choice.

    python -m to2cad.to.route --all data/real-to

`validate.py` checks a model (STEP or STL) against its TO on one voxel grid (TO diagonal / 250): one solid (several
solids in the file must fuse into one); volume within 10 %; voxel overlap at least 70 % of the TO and of the model;
the largest TO region more than one voxel from the model, and the largest model region more than one voxel from
the TO, each at most 5 % of the TO volume; the SolidWorks script's stand-in part agrees with the CadQuery model
(from `NAME_standin.log`). The TO is scaled to the model's units (factor among 1, 1000, 25.4 and inverses nearest
in diagonal). `swtruss.py` runs it at the end and exits with 1 on FAIL; its SolidWorks script ends with a line
`validation: PASS` or `FAIL: ...` (sketches fully defined, every link made, features and final volume as built).

    python -m to2cad.to.validate MODEL.step TO.stl --standin NAME_standin.log
    python -m to2cad.to.validate --all data/real-to          # every out/.../<case>/*.step; writes validation.json

On the case studies: the 18 cases route as plates 3, heightfield 5, truss 1 (cantilever Case 7), frame candidate 3
(knuckle Case 3, stool Case 1, torsion cylinder), none 6 (GE bracket, cantilever Case 9,
knuckle Cases 1 and 2, stool Cases 2 and 3). The face test separates Case 7 (89 %) from every other 3D case (65 %
or less); the 80 % limit is set from these cases only. The 10 models in the results folders: 9 PASS; the knuckle
Case 3 STEP FAILs (43 feature bodies whose fuse leaves 3 solids, +38 % volume), although its SolidWorks script
agrees with its own reference on the stand-in. Case 7 passes with the least margin (overlap 75 %, largest extra
region 4.7 %). Limits: the gate measures shape agreement with the TO, not structural performance; a missed member
under 5 % of the TO volume passes; the thresholds are not yet tested on new geometry.

## Classification (`classify.py`) and its regression (`testbed/`)

`classify.py CASE` (or `--all DIR`) writes `out/real-to/<study>/<case>/classification.json`: type 1-11 (1 extrude or the domain
minus a through cut, 2 stepped, 3 height field, 4 sandwich, 5 axisymmetric, 6 plates, 7 rod frame, 8 curved rods,
9 shells, 10 solid mass, 11 hybrid; lattices are out of scope), every test with its value, and the attributes
reported for any type: frame, topology (components, cavities, tunnels), circular (C_n) and linear (pitch, copies)
patterns. Global tests decide 1-5 (axisymmetry, column tests on a sheet, through cut), along the frame axes and
along the TO's own directions (eigenvectors of the area-weighted normal tensor of its faces inside the domain:
an inclined extrusion axis, a pattern's direction), each on a grid in its own frame; the direction a type was
found along is reported in input coordinates, and frame axes take precedence when both qualify. Otherwise medial-axis
segments: rod, plate, shell, mass, with thick members (an elongated mass segment) a plate when their section has
w / t >= 1.5. The method and every threshold are in the module docstring.

`testbed/exact_models.py` writes 21 fixed exact CadQuery models with `truth.json` (type, and patterns where present) to
data/parked/exact_models. They are parked: the seeded generators cover the same types, so they are no longer a to2cad
test set, but they remain the fixed set of the classifier regression and the noise studies. `to2cad/testbed/run_classify.py` classifies each in 8 variants (as given, 3 rotations, units m and in,
resolution 150 and 300); a model with a "direction" in truth.json must be found along it within 2 deg. Includes
extrusions tilted 10-45 deg in a box, a rotated row of ribs, and a mixed part (2 plates, 2 planar rod trusses,
a cylindrical roof shell). Current: 21 models x 8 variants pass. Case studies (labels from the user): cantilever 1-9,
circular plate, knuckle 1 and stools 1, 2 as labelled; knuckle 2 (domain minus a through cut with thinned arms,
cut IoU 0.74) reads as hybrid.

    python testbed/exact_models.py && python testbed/run_classify.py
    python -m to2cad.to.classify --all data/real-to

### Data layout and generated CAD models

All parts and test sets are under `data/` at the repository root:

    data/real-cad/<name>/            <name>_design.stl (the real part), <name>_envelope.stl (its bounding box, grown by
                                 1 % of the diagonal), part.json (name, units), results/ (to2cad outputs, logs)
    data/real-to/<study>/[<case>/]
                                 <study>_envelope.stl (TO design domain), <study>_design.stl (TO result), <study>.prj
                                 (its GEOMETRY line names the envelope), Pareto.log, results/
    data/synthetic-cad/              not in git; rebuilt by the seeded generators (defaults of their OUT argument)
        NN_GEN/NAME_SEED/                 one folder per generator, numbered as gen_random.SETS (01_extrude ...
                                          29_roundstep): 50 cases each (seeds 0-49), or 25 for the rarer forms and
                                          the ABC-like sets; gen_random, gen_fillets, gen_hybrid, gen_abclike
        noisy/                            run_noise.py cache
    data/parked/                     cases set aside from the test sets
        exact_models/NN_TYPE/NAME/        exact_models.py, 21 fixed models: the classifier regression and noise studies
        11_hybrid/                        the dome hybrid templates (gen_hybrid PARKED)

A generated case holds `<id>_envelope.stl`, `<id>_design.stl`, `<id>.step` (the design as an exact B-rep),
`<id>_cad.py` and `truth.json`. `<id>_cad.py` is a standalone CadQuery script that rebuilds the design (`part`) and
the envelope (`envelope`); run it to write the STEP. `testbed/cadtrace.py` writes it while the generator runs: it
records every CadQuery call (sketch, extrude, revolve, loft, sweep, union, cut) with its numeric parameters, keeps
the calls the outputs depend on (rejected draws and overlap checks drop out), then runs the script and compares
volume, area, exact bounding box and centre of mass with the generator's solids; `truth.json` records `cad_check:
exact` when all agree to 1e-6. It also reads `<id>.step` back and compares volume and sorted face areas (to 1e-6,
integrated to 1e-9) and validity: `step_check: exact` when they agree. OCC's STEP reader can rebuild a sphere or
torus face whose trimming wire crosses the face's seam on the wrong side of that wire (the solid read back has the
wrong volume or is invalid). The generators then rebuild the same draw with `exact_models.SPIN` 1 to 5, which turns
spheres, cylinders and rod profiles about their own axes and builds tori as two fused halves; the shape is the
same, the seams move, and the script records the turns (`spin` in `truth.json`). A turn OCC cannot fuse is
skipped. The script follows the generator's construction, not a designer's feature tree.
Old file names (`*_domain.stl`, `*_finalIsoBinary.stl`) and flat test sets are still read.

`testbed/verify_cad.py [ROOT]` checks the files of every case independently of the generators, in workers that import
only CadQuery, NumPy and trimesh: the script runs with fresh globals and gives one valid solid for `part` and for
`envelope`; `<id>.step` read back is valid, with the part's number of solids, and its volume and sorted face areas match the script's part to
1e-6 (a boolean comparison is not used: OCC booleans between two copies of the same curved faces often return an
input unchanged); and
`<id>_design.stl` and `<id>_envelope.stl` match the script's solids tessellated as they were exported (0.02 mm,
0.1 rad) to 0.01 mm. It writes `verify_results.jsonl` (resumable) and `verify_report.txt` in ROOT.

### Randomized test sets (`testbed/gen_random.py`, `gen_hybrid.py`, `run_random.py`)

`gen_random.py` draws 1000 exact models from seeded generators: 100 per basic type. The
boundary cases are drawn within their sets: about 10 % gears and 10 % near-round thin plates among the extrudes,
about 15 % revolved cups among the axisymmetric parts (`variant` in `truth.json`). Plates are placed at an edge of
the box or at least 8 thicknesses in (a strip of 1.5 to 4 thicknesses reads as mass); height fields are ruled lofts. `gen_hybrid.py` draws 1000
hybrids: 50 from each of 11 templates combining plates, struts, curved rods and ellipsoidal shells, with clear
members only (rods >= 8 diameters and >= 15 deg off every axis, each plate or shell kind >= 12 % of the volume,
each rod kind >= 4 %, holes clear of the feet), and 450 composed parts (`mix3`, `mix4`): a plate or extruded
block with features of 2 or 3 other kinds (struts, arches, a dome, a boss, a turned post, a lump, a wall), each
on its own quarter of the top face; its `truth.json` lists the members and their shares. A truth may `accept` a second type (a lumpy block
that passes the extrude test). `run_random.py DIR` classifies each model once in a seeded random rotation,
resumes after an interruption, and `--report` writes `random_report.txt`; parts with several bodies are left out.
The rotation is seeded by the case's flat-layout name (`rot_key`: 01_extrude_000, 11_plate_rods_000), so results
in the nested layout compare with earlier runs.

    python testbed/gen_random.py && python testbed/gen_hybrid.py
    python -m to2cad.testbed.run_random data/synthetic-cad

Results (classify.py at this commit, RES 200, one random rotation each):

| set | pass |
|---|---|
| gen_random.py, 1000 models | 945/999 (95 %) |
| gen_hybrid.py, 500 hybrids | 484/500 (97 %) |
| Fusion 360 Gallery r1.0.1, 300 designs, labels from their extrude history (one extrude: 1; parallel extrudes: 1, 2 or 5) | 283/285 (15 with several bodies left out) |
| exact regression, 21 models x 8 variants | 160/168 |

`06_plates` in the exact regression now reads as stepped (stacked prisms): every face of it, the brace included,
is parallel or normal to z, so two extrusions along z are fewer features than four plates. The generated plate
sets tilt their brace out of all three axes. Planar trusses: a proper rod (node-to-node length, its segment length
plus one thickness, >= 5 thicknesses) is a member at any share and is not folded into its neighbour as a fragment
under FOLD; the template keeps every rod piece between nodes >= 6 diameters (38 of 39 planar-truss hybrids pass,
12 before). Known gaps: planar trusses on plates (the truss is absorbed into
the plates; needs a structure layer), struts and arches of 5 to 10 % of the volume beside a plate, and curved
legs under a dome that disappear from the member list although the part is still hybrid.

### Exact input: feature-count routes (`routes.py`)

The same classifier serves TO parts and exact CAD parts. A type is correct when a CAD sequence of that type recreates
the part, exactly (to one voxel) for an exact part; when two types do, either is correct, and the one with fewer
features is reported. Input is exact when at least `EXACT_CF` = 0.5 of the TO's area lies on triangles with an
exactly coplanar neighbour (CAD tessellations of flat-faced parts: 0.8 to 1.0; TO isosurfaces: at most 0.37).

For exact input, unless the global tests give a height field or a sandwich, `routes.exact_routes` builds three
candidate sequences along each frame axis on the voxel grid and counts their features:

1. **Extrude:** one of the longest runs of identical layers is the sketch, extruded over the part's extent.
2. **Stepped:** every run of at least 2 identical layers is one extrusion of its own section.
3. **Revolve:** the rings the part fills to 25 % revolved (about an axis that passes the axisymmetric test).

Every region the model has and the part lacks is a cut, and every region the part has and the model lacks is a boss.
Each counts as one feature only when it is one prism along a frame axis clipped by the model, a revolved feature
about an axis along the route axis (a groove, a counterbore, a round boss), or, for a revolve, a cut along the radius
through it (a circular pattern of slots); a region of touching features may be up to 4 stacked prisms. Every fit must
be exact to one voxel: the voxels a feature misses may hold no region thicker than one voxel, so a feature cannot
absorb a member, a rib or a step. Bosses may total at most half the part. Revolve skins (lattice rasterization)
may total at most 0.6 of the part's surface voxels. A cut must be reachable by a tool: a prism cut open at an end
along its axis, a revolved or radial cut bordering the outside, a stack of prism cuts open at an end and narrowing
inward (a counterbore, not a hole into a wider cavity: a closed sandwich is not a block minus its core). Extrude and
stepped routes also need at most 3 % of the part's area on faces whose normal is neither parallel nor perpendicular
to a frame axis (`off_axis`): voxels cannot tell a round rod lying across a wall from a square bar, the mesh can.
The route with the fewest features is chosen (ties: extrude, revolve, stepped). Its type follows the slide
definitions by level planes (`level_planes`, on the mesh): faces exactly normal to the route axis (to 2.5 deg), at
least 2 voxels wide, on distinct planes; 2 make an extrude, 3 or more make it stepped (a step, pocket or boss along
the axis adds one; holes and bosses along other axes do not). A route of more than 3 features competes with the
segment stage, whose members count one feature each, when there are at least 3 members forming a structure (plates
in two or more orientations, proper rods, or a shell; mass is not a member), and the fewer wins. The 3-member floor
is a stopgap: a member's own cuts are not counted, so 2 members undercount a rack or a bent bar.
With no valid route, the TO decision stands. `run_random.py` counts a case as right when the
type found is the truth, or when it was decided by a route and the truth's type also has a valid route (the route
found has no more features); the report marks these as `[route: ...]`, and `run_classify.py` marks them `r`.
The height-field test (`analyze.constraint_tests`) requires a flat base (or mid-plane) normal to the axis: the
column ends within 2 voxels of their median. Along a TO direction the domain's faces are oblique, and a corner of
wall plates on them was anchored to the domain without having a base.

Real parts (`data/real-cad/`, 47; `out/reports/realparts_vs_stl2cad.txt`, beside to2cad's routes in `out/real-cad/<part>/`, which
`testbed/exact_routes.py` reads): rook revolve + 6 slots (7 features), Gear extrude + 2 cuts, Knuckle extrude +
1 boss + 2 holes, flange 5 steps, StepBlock extrude + 1 pocket. No valid route: slottedBlock, snapring (revolved
grooves too small to fit to 0.97), topcover (thin revolved cone boss); these keep the TO decision.

### Noise (`testbed/tonoise.py`, `run_noise.py`, `noise_sweep.py`)

`tonoise.to_like` turns an exact model into a TO-like STL: element densities on a grid that fills the domain's
box (element size = thinnest member / per_t), a Gaussian density filter normalized within the domain, density noise
smoothed over one element, marching cubes at an iso level, Taubin smoothing, optional islands and pinholes.
`run_noise.py` classifies 6 noise variants of every exact model (base: per_t 3, filter 0.8 element, iso 0.5, noise
0.1, debris; iso 0.4; iso 0.6; coarse: per_t 2, filter 1.0; wide: per_t 5, filter 1.5; rotated). Stepped (2) and
continuous (3) height fields count as one family: the filter turns each step into a ramp, and on slender members
the two overlap. `noise_sweep.py` varies one parameter at a time. Reports of earlier runs: `out/reports/`.

Result (2026-11-28): every variant except "coarse" passes on all 20 models; "coarse" fails on the rod frame, curved
rods, flanges and hybrid (members of 2 elements blur into mass) and on the ribs' copy count. Sweep, with the other
parameters at base: all models classify correctly for per_t >= 3, filter sigma <= 0.5 element, iso 0.3-0.5 and
density noise <= 0.1. The first failures: per_t 2.5 (square bars), sigma 1.0 (flanges) and 1.5 (stepped, rod frame,
curved rods, hybrid), iso 0.4 (stepped) and 0.6-0.7 (rods thin), noise 0.2 (ribs, stepped, flanges, plates, rod
frame). Changes the noise forced: extrude by the interior column fill (core full, outline eroded by 3 voxels),
axisymmetry contrast against the other axes, rod curvature as sagitta / length, joints left out of the shares,
hybrid by share or by proper rods, thick members by elongation and section (fitted on five shapes), robust TO
directions (faces near the domain boundary left out, axis re-estimated from the faces normal to it).

Mixed part (2026-11-28, `11_mixed`): type 11 in all 8 clean and 6 noise variants, but from the plates and the
shell: rods get 1-6 % against about 18 % in the model. The truss diagonals are found as short rod pieces, the top
chords merge with the roof edge into shell, and the nodes are joints. Plates come out as 3-9 segments, the shell as
1-3. Fixes made on the way: medial samples must be >= 0.6 of the deepest point within 2 voxels (60 % of a thin
rod's ridge points sat one voxel inside the surface), a rod's share is at most 2 x its own volume pi r^2 L, a rod
shorter than 2 diameters is a mass. Missing: a structure layer that groups coplanar rods and joints into a planar
truss, connected flat plates into a plate assembly, and curved plates into a shell.

### TO workflow on a generated case (`testbed/to_workflow.py`)

One exact model through every stage with its answer known: truth (the exact model's CadQuery script; its frame
read from the B-rep: cylinder axes, sphere nodes, joints where axes meet) -> TO-like STL (`tonoise.to_like` with
`iso='volume'`: the iso level that keeps the part's volume inside the domain, as a TO meets its volume constraint;
the density noise made mirror symmetric where the element densities are) -> classification -> `frame3d.fit` from
the two STL files only -> SolidWorks script and stand-in check -> comparison with the truth. Lengths are also given in
elements e, the resolution of the TO. Inputs of the reconstruction go to `data/synthetic-to/<NN_type>/<case>/`
(envelope, design, truth.json); outputs to `out/synthetic-to/...`: truth.stl, truth_frame.json, classification.json,
frame.json, `<case>.step/.stl`, `<case>_solidworks.py`, `<case>_standin.log`, compare.json, `<case>_report.txt`,
`<case>_stages.png` (one panel per stage).

    python -m to2cad.testbed.to_workflow [TRUTH_CAD_PY] [--tol 1] [--n-across 100 | --per-t 3] [--sigma 0.8] [--noise 0.1] [--seed 0]

Rod frame (`07_rodframe/rodframe`, 9 joints, 12 rods r 3, element 1.72 mm, sigma 0.8 e, noise 0.1, detail 3,
2026-12-11): type 7; 9/9 joints within 0.50 e (0.87 mm), 12/12 members, radii within 0.07 mm; model vs truth p95
0.56 e, max 1.28 e (TO mesh vs truth, the noise floor: 0.50 e, 1.10 e); volume -0.5 %; stand-in ok. Changes this
case forced in `frame3d`: TO-only input (no hubs: the domain's boundary keeps the support ends, the largest piece is
kept), joints moved to the least-squares point of their members' lines (before: the four bottom corners 2.4 e off,
inside the domain, and 4 of 12 members matched), a member across a mirror plane kept when its midpoint lies on the
high side by noise (two top members were lost), joint orbits by geometry (the top corners had three orbits).

With the target tolerance (2026-12-12): `--n-across` sets the TO's resolution as elements across the domain box's
longest side (default 100, the reconstruction's own assumption, so e = e_est), and the report adds the route's own
report against the TO mesh (`<case>_route_report.txt`) and e_est against the true e. Rod frame at 100 across, tol
1: 9/9 joints (max 1.04 mm), 12/12 members, one radius class 3.1 mm (truth 3.0), p95 0.88 mm against the TO
(target met), 0.96 e against the truth, 3 independent parameters, volume -0.5 % against the TO.
