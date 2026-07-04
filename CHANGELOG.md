# Changelog

## 2026-07-01 - Contact and articulation solver correctness

This release corrects the collision, manifold, friction, and coupled-drive
mistakes found while preparing Nano for a fixed-base articulated finger pushing
a dynamic cube on a static ground plane.

The reference model is the CPU PGS, also called sequential impulse, pipeline.
TGS-specific pose advancement and GPU or SIMD implementation details are
outside this release.

This changelog records incorrect behavior that was fixed. Missing capabilities,
such as a broadphase, contact offsets, multiple-articulation islands, and
self-collision response, are not presented as fixed mistakes.

### Pipeline context

The corrected data passes through the simulation in this order:

1. Candidate-pair selection decides which shape pairs reach collision
   detection.
2. Narrowphase collision detection converts an overlapping pair into raw
   contacts. Each contact needs a point on body A, a point on body B, a normal,
   and a per-point separation or penetration.
3. Manifold reduction selects a small, geometrically useful contact set for the
   solver.
4. Manifold and friction-patch persistence match current contacts with previous
   contacts and recover valid warm-start impulses and friction anchors.
5. Constraint preparation converts contact geometry, joint drives, and joint
   limits into PGS rows.
6. PGS repeatedly solves one row at a time and immediately exposes each velocity
   change to the following rows.
7. Solved impulses are written back for the next frame, and the final velocities
   are used to integrate poses once.

An error early in this pipeline contaminates every later stage. For example, a
wrong contact point changes the lever arm, which changes angular effective mass,
which changes the solved impulse, which changes both motion and the cached
impulse used next frame.

### Fixed mistakes

#### 1. Cross-product SAT axes could incorrectly select a contact face

- **Pipeline position:** Box-box narrowphase, before contact points are
  generated.
- **Input and output:** The input is two oriented boxes. The output is an
  overlap decision plus the geometric feature and normal used to generate
  contacts.
- **Previous error:** All fifteen separating-axis tests competed to become the
  minimum-overlap contact axis. The nine edge-cross-edge axes are necessary for
  rejecting separated boxes, but they are not face normals. A cross-product
  axis could therefore be selected and then treated as though it identified a
  reference face.
- **Behavior if unresolved:** Face clipping could use a normal that belongs to
  no box face. Contacts could appear on the wrong feature, normals could change
  abruptly under small rotations, and a valid overlap could produce unstable
  or empty contact geometry.
- **Resolution:** All fifteen axes still participate in overlap rejection. Only
  the six actual box-face axes can select the reference face and face-contact
  normal. Edge-cross-edge information is retained separately for the edge
  fallback.
- **New behavior:** Rejection remains complete, while face contacts are always
  generated from a real face. Edge information is used only when face clipping
  cannot produce a contact.

#### 2. Every contact point reused one global SAT penetration

- **Pipeline position:** Box-box contact generation.
- **Input and output:** The input is an intersecting box pair and its selected
  feature. The output is one or more contact rows, each with its own geometry
  and penetration depth.
- **Previous error:** The minimum overlap found by SAT was copied into every
  generated contact. SAT overlap describes a pair-level axis test; it is not the
  separation of every individual point in a contact patch.
- **Behavior if unresolved:** Shallow and deep points received the same
  penetration correction. The normal solver could apply too much impulse at one
  corner and too little at another, producing incorrect torque, rocking,
  excessive stiffness, and jitter.
- **Resolution:** Each contact now carries two corresponding surface witnesses.
  Its penetration is computed from the signed distance between those witnesses
  along the contact normal.
- **New behavior:** Every solver row receives the penetration belonging to its
  own geometric point pair. Penetration bias and normal impulse distribution
  therefore reflect the actual contact patch.

#### 3. A single world point was incorrectly used as both bodies' contact point

- **Pipeline position:** Contact generation through row preparation and impulse
  application.
- **Input and output:** Contact generation should output one witness on body A
  and one witness on body B. Row preparation consumes those witnesses to
  calculate point velocities, lever arms, and effective mass.
- **Previous error:** A contact stored only one world point. When a corner from
  body B was found inside body A, that point could still be treated as body A's
  point. The same location was then used for both bodies.
- **Behavior if unresolved:** One or both lever arms were wrong. Relative
  velocity, angular effective mass, and applied torque were evaluated at the
  wrong locations. The cube could rotate incorrectly, gain or lose energy, or
  respond differently when body ordering was reversed.
- **Resolution:** Face contacts are generated by clipping an incident face
  against a reference face. The incident point remains attached to its real
  body, and its projection onto the reference plane becomes the other body's
  witness. Ground contacts also provide a distinct ground witness.
- **New behavior:** Every stage uses body A's witness for body A and body B's
  witness for body B. Relative velocity, effective mass, impulse application,
  persistence, and friction all use consistent geometry.

#### 4. Edge-edge fallback contacts used a synthetic midpoint

- **Pipeline position:** Box-box narrowphase fallback when no face contact is
  produced.
- **Input and output:** The input is an overlapping configuration with an
  edge-cross-edge feature. The output should be a witness on each participating
  edge.
- **Previous error:** The fallback selected one support point from each box,
  averaged them, and used the midpoint as a shared contact point. The midpoint
  did not have to lie on either surface and did not preserve either body's
  lever arm.
- **Behavior if unresolved:** Edge contacts could create fictitious torques and
  incorrect penetration correction. Near edge-edge configurations could jitter,
  jump between unrelated points, or fail to transfer force consistently.
- **Resolution:** The selected cross-axis feature now identifies one support
  edge on each box. The closest points on those two finite edge segments become
  the two contact witnesses.
- **New behavior:** The fallback emits surface-consistent geometry with one
  point per body and a meaningful per-point separation.

#### 5. The four-contact limit applied only to cached points, not solver rows

- **Pipeline position:** Current-frame manifold construction, immediately before
  solver-row preparation.
- **Input and output:** The input is the raw contact set for one ordered body
  pair, plus any still-valid contacts recovered from the previous frame. The
  output is the bounded set solved this frame.
- **Previous error:** The persistent cache was limited to four points, but the
  current solver could still receive every generated contact. Recovering cached
  points could increase that set further.
- **Behavior if unresolved:** A box face could be supported by too many normal
  rows. This inflated work, made the result depend on tessellation or generation
  count, could overconstrain the contact, and could indirectly enlarge the
  friction budget derived from normal support.
- **Resolution:** Contacts are grouped by ordered body pair and geometrically
  reduced before cache matching. Reduction runs again after valid cached
  contacts are recovered.
- **New behavior:** Each convex body pair contributes at most four final solver
  contacts, regardless of how many raw or recovered points were available.

#### 6. Contact generation order permanently selected the cached manifold

- **Pipeline position:** Manifold reduction and cache insertion.
- **Input and output:** The input is an unordered geometric contact patch. The
  output should retain points that represent patch depth and area.
- **Previous error:** Contacts entered the cache before geometric reduction.
  Once four slots were occupied, the first generated points could dominate the
  cache even when they were shallow or clustered. Enumeration order, rather
  than geometry, selected the long-lived manifold.
- **Behavior if unresolved:** The solver could miss the deepest contact or keep
  several points near one corner. Support torque became weaker and less stable,
  and small changes in clipping order could cause visibly different motion.
- **Resolution:** Reduction now first keeps the deepest point, then chooses
  points that maximize tangent-plane distance, triangle area, and remaining
  spread. Only this reduced set participates in cache matching and insertion.
- **New behavior:** The cached and solved manifold covers the contact patch
  instead of reflecting incidental generation order.

#### 7. Persistent contact and friction normals were stored in world space

- **Pipeline position:** Cross-frame manifold and friction-patch persistence.
- **Input and output:** The cache stores previous contact geometry. On the next
  frame it must reconstruct a current world normal for matching, refresh,
  friction basis construction, and solver-row creation.
- **Previous error:** The normal was saved as a world-space vector and reused
  after the bodies rotated. The cached anchors moved with their bodies, but the
  cached normal did not.
- **Behavior if unresolved:** A valid old contact could be rejected because its
  stale normal disagreed with the new one, or an invalid contact could be kept.
  Recovered normal impulses and friction forces could act in an obsolete
  direction, causing jitter, energy injection, or incorrect sticking.
- **Resolution:** Persistent normals are stored relative to body B. Every cache
  comparison or recovered solver row transforms that local normal through body
  B's current orientation.
- **New behavior:** Cached normals rotate with the contact pair. Matching,
  refresh, normal warm starting, and friction use a current-frame direction.

#### 8. A cached contact matched when only one body's anchor was close

- **Pipeline position:** Cross-frame contact matching before warm start.
- **Input and output:** The input is a current pair of local anchors and a
  cached pair of local anchors. The output is either a valid cache match or a
  new contact with no inherited impulse.
- **Previous error:** Matching used the smaller of the body-A and body-B anchor
  distances. A contact was accepted when either anchor was close, even if the
  corresponding anchor on the other body had moved far away.
- **Behavior if unresolved:** An unrelated current contact could inherit a stale
  normal or friction impulse. That produced impulse popping, false sticking,
  jitter, and nonphysical energy when one body slid or rotated across the other.
- **Resolution:** Matching now uses the larger anchor distance. Both body-local
  anchors must independently remain inside the matching threshold.
- **New behavior:** Warm-start memory is reused only when the same material
  locations on both bodies still describe the contact.

#### 9. Valid friction anchors were rebuilt every frame

- **Pipeline position:** Friction-patch persistence before friction-row
  preparation.
- **Input and output:** The input is a persistent patch with up to two valid
  local anchor pairs plus the current contacts. The output should preserve the
  anchor geometry that defines the static-friction spring.
- **Previous error:** Every frame discarded the patch's anchor selection and
  selected a new deepest and farthest contact. Cached impulse was copied by
  proximity, but the anchor geometry itself was replaced.
- **Behavior if unresolved:** The static-friction spring repeatedly changed its
  rest points. A resting or grasped cube could creep because accumulated
  tangential error was continually reset. Anchor switching could also create
  discontinuous friction impulses.
- **Resolution:** Existing anchors are transformed and validated against the
  current body poses. Valid anchors are retained unchanged. A new anchor is
  created only when no valid anchor remains, or a well-separated second anchor
  is genuinely missing.
- **New behavior:** Static friction has persistent material-space attachment
  points and can oppose slow tangential drift across frames.

#### 10. A friction patch remained attached after static friction broke

- **Pipeline position:** Friction solve, writeback, and next-frame patch update.
- **Input and output:** The friction solver receives a proposed tangent impulse
  and the static-friction limit. It outputs a clamped impulse and must also tell
  persistence whether the old static anchor is still valid.
- **Previous error:** Exceeding the static limit switched the impulse to the
  dynamic-friction range, but no persistent break state was recorded. The same
  static anchors were reused on the following frame.
- **Behavior if unresolved:** After the cube began sliding, the old friction
  spring kept trying to pull it back toward its pre-slip position. This could
  cause snap-back, oscillation, excessive resistance, and artificial grasp
  stability.
- **Resolution:** Break state is reset at the start of each friction pass and
  combined across the two tangent rows only within that pass. Final writeback
  replaces the persistent patch result with the final pass result. At the next
  update, broken anchor geometry is discarded and rebuilt from current contacts.
- **New behavior:** Static anchors persist while sticking. They break only when
  the final friction pass exceeds the static limit, then restart from current
  geometry during sliding.

#### 11. Removing unsupported friction used tangent scalars as world coordinates

- **Pipeline position:** Friction-row solve when normal support becomes zero.
- **Input and output:** The input is an old accumulated scalar impulse along a
  particular world-space tangent. The output must be the world impulse that
  exactly removes the previously applied tangent impulse.
- **Previous error:** The two stored tangent scalars were returned as the world
  vector components `(x, y, 0)`. This is correct only when the tangent basis
  happens to align with the world X and Y axes.
- **Behavior if unresolved:** Loss of normal contact could leave a ghost
  friction impulse on the bodies while applying a second impulse in an unrelated
  direction. Rotated or vertical contacts were especially wrong.
- **Resolution:** Each tangent is solved as its own scalar row. When support
  disappears, that row returns the negative old scalar multiplied by its actual
  world tangent.
- **New behavior:** Removing friction exactly cancels the previously accumulated
  world-space impulse for any contact orientation.

#### 12. Both friction tangents were solved from the same stale velocity

- **Pipeline position:** Sequential-impulse friction solve.
- **Input and output:** Each tangent row consumes the bodies' current relative
  contact velocity and outputs an impulse delta that immediately changes that
  velocity.
- **Previous error:** Both tangent deltas were calculated from the velocity that
  existed before either tangent impulse was applied. Their impulses were then
  combined and applied once.
- **Behavior if unresolved:** The second tangent ignored the first tangent's
  angular and linear response. Because point effective mass can couple tangent
  directions, the result could overshoot, converge poorly, and vary strongly
  with iteration count.
- **Resolution:** Tangent 0 is solved and applied immediately. Tangent 1 then
  measures the updated relative velocity and is solved and applied.
- **New behavior:** Friction follows true PGS ordering: every row sees all
  velocity changes produced by preceding rows.

#### 13. Implicit joint drives were solved outside the contact PGS loop

- **Pipeline position:** Coupled constraint solving after unconstrained
  articulation and rigid-body velocities have been computed.
- **Input and output:** Contacts, friction, joint drives, and joint limits all
  consume current velocities and output impulse-driven velocity changes.
- **Previous error:** The main PGS loop revisited contact and limit rows, while
  implicit drives were handled by a separate solve path. The drive and contact
  systems therefore did not repeatedly exchange their latest velocity changes.
- **Behavior if unresolved:** A drive could act as though the finger were not
  touching the cube, while the contact solver could act on a velocity that did
  not include the latest motor response. The drive could overpower contact,
  contact could suppress intended motion, and grasp behavior could depend on
  which independent solve happened last.
- **Resolution:** Implicit-drive rows now live in the same solve state as
  contact, friction, and limit rows. Each PGS iteration solves external contact
  rows, then drive rows, then limit rows. The next iteration's contact rows see
  the drive result.
- **New behavior:** Motor effort and contact reaction converge together toward a
  mutually consistent velocity state.

#### 14. The velocity phase erased the implicit drive's position target

- **Pipeline position:** Transition from position iterations to velocity
  iterations inside the coupled PGS solve.
- **Input and output:** An implicit drive row receives stiffness, damping,
  timestep, effective response, initial position error, target velocity, and
  accumulated impulse. It outputs a new bounded total drive impulse.
- **Previous error:** Two drive descriptions were prepared. Position iterations
  used the real position error, but velocity iterations switched to a second
  description whose position error was zero. Because PGS updates a total
  accumulated impulse, the final velocity iteration could remove most of the
  impulse created to reach the position target.
- **Behavior if unresolved:** A joint with a nonzero target could acquire motion
  during position iterations and then lose nearly all of it immediately before
  pose integration. The finger could remain close to its starting pose despite
  an active target, making contact and pushing appear broken.
- **Resolution:** One implicit-drive description is prepared from the initial
  position error and reused for every PGS iteration in the frame. The
  position-to-velocity boundary still removes penetration and friction-anchor
  bias from contact rows, but it does not erase the joint drive's initial
  position bias.
- **New behavior:** The final constrained velocity continues to pursue the
  drive's position and velocity targets while respecting its impulse limit and
  the reactions from contact and joint limits.

### Reviewed behavior intentionally retained

1. Friction is solved during every Nano position iteration and every velocity
   iteration.
2. This differs from the common PhysX PGS default, which enables friction only
   during the final position iterations and all velocity iterations.
3. PhysX also supports friction on every iteration and recommends it for complex
   robotic manipulation. Nano therefore keeps the all-iteration schedule as a
   deliberate grasping choice, not as an unresolved mistake.
4. The tradeoff is additional solver work compared with PhysX's default
   final-three-position-iteration schedule.
