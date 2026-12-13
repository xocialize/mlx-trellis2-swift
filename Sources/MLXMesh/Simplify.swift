import Foundation
import MLX

extension Mesh {
    /// Reduce the mesh to roughly `targetNumFaces` faces via QEM-driven
    /// parallel edge collapse. Boundary edges are protected (never collapsed).
    ///
    /// Loop body, per iteration (`.strict`, v0.21):
    /// 1. Edge table, edge cost from the accumulated quadrics (area-weighted input planes, summed on collapse),
    ///    vertex-edge adjacency.
    /// 2. Mask out edges violating the interior link condition (endpoints must share exactly two neighbour
    ///    vertices; next to existing non-manifold edges they are penalised instead), keep only the cheapest
    ///    edges the target still needs, then pick an independent set of them (Luby, cost-weighted).
    /// 3. Apply collapses CPU-side: move `a` to `v*`, redirect `b → a`, invalidate now-degenerate faces and
    ///    same-winding duplicates, compact.
    /// `.unordered` is the pre-0.21 loop: quadrics rebuilt every round, every local minimum collapsed.
    ///
    /// Stops when face count ≤ target, no progress is made, or
    /// `maxIterations` is hit. The CPU-side coordination is intentional for
    /// v0.3.0 — the per-edge cost and Luby kernels are GPU; the topology
    /// surgery is small (proportional to IS size, not F). v0.3.1 will move
    /// the surgery to Metal as needed.
    public func simplify(targetNumFaces: Int, maxIterations: Int = 64, constraints: SimplifyConstraints = .strict) -> Mesh {
        simplifyRounds(targetNumFaces: targetNumFaces, iterations: 0 ..< maxIterations, constraints: constraints).mesh
    }

    /// The guards a simplification round applies. `.strict` is `simplify`'s: boundary edges locked,
    /// the link condition, the normal-flip guard. The ceiling pass relaxes them one at a time.
    public struct SimplifyConstraints: Sendable, Equatable {
        public var protectBoundary = true
        public var linkCondition = true
        public var normalFlipGuard = true
        /// Collapse in cost order (AB-T-0758): a round may only pick from the globally cheapest edges, no more of
        /// them than the target still needs. Without it (the pre-0.21 behaviour) every round collapses a
        /// near-maximal independent set of local cost minima whatever their cost, so a deep reduction spends its
        /// cuts on curves and folds as readily as on flat areas: a thin hat brim polygonised at 18.9k faces and
        /// stalled there, and the relaxed ceiling stages then shredded it.
        public var costOrdered = true
        /// If set, an edge failing the link condition next to existing non-manifold topology (an endpoint on a
        /// >2-face edge) isn't excluded but costs this many times its quadric error, so it competes with the clean
        /// edges on error (AB-T-0758). Elsewhere the condition still excludes. On fused thin walls the edges that fail the
        /// condition sit in tiny, cheap tangles; locking them made the strict pass spend its cuts on the open
        /// surface (a thin brim) and stall there, with the tangles holding most of the face budget.
        public var linkPenalty: Float? = 4
        public static let strict = SimplifyConstraints()
        /// The pre-0.21 selection (every local cost minimum each round), kept for comparison.
        public static let unordered: SimplifyConstraints = { var c = SimplifyConstraints(); c.costOrdered = false; c.linkPenalty = nil; return c }()
    }

    /// How `simplify(hardCeiling:)` got under its target.
    public struct SimplifyCeilingReport: Sendable, Equatable {
        /// "strict" (plain simplify sufficed), "more-rounds", "drop-specks", "boundary", "no-flip-guard",
        /// "no-link-condition", "drop-components" or "drop-faces".
        public var stage = "strict"
        /// Components dropped: floaters (under 0.1 % of the area, cost-ordered loop) and, at "drop-components",
        /// the smallest whole components.
        public var droppedComponents = 0
        public var droppedFaces = 0
    }

    /// Simplify to AT MOST `targetNumFaces` faces — a ceiling, not a goal (AB-A-0265; MES Mesh §1.9
    /// requires faces ≤ max_faces). The first pass is exactly `simplify(targetNumFaces:constraints: base)`, so a
    /// mesh that lands under its target there is unchanged byte for byte. (v0.21 changed `.strict` itself,
    /// AB-T-0758, so results differ from v0.20 and earlier; `base: .unordered` gives the old loop.) Only if it stalls above the target
    /// (the 64-round cap, locked boundary edges, the link condition, the flip guard) does it go on, each
    /// stage relaxing one more guard: more strict rounds; (cost-ordered loop) components under 0.1 % of the
    /// area dropped; boundary edges collapsible; no flip guard; no link condition. If even that stalls, the smallest connected components go (fewest faces first),
    /// then the smallest-area faces of what remains. Every step is deterministic.
    public func simplify(hardCeiling targetNumFaces: Int, base: SimplifyConstraints = .strict) -> (mesh: Mesh, report: SimplifyCeilingReport) {
        var report = SimplifyCeilingReport()
        // Floaters first, when they'd hold a real share of the budget (cost-ordered loop only): each component
        // keeps a few faces however far the reduction goes, so a cloud of specks spends the target while the
        // body is worn down (a 2k hat with 1,080 components; a 4k sneaker pair with 1,054). Components under
        // 0.1 % of the area go, smallest first and 2 % of the area at most, when at about 8 faces each they
        // would take more than a tenth of the target. Only a mesh over its target is touched.
        var source = self
        if base.costOrdered && faceCount > targetNumFaces {
            let (keep, specks) = speckMask(areaFraction: 1e-3, areaCap: 0.02)
            if specks > 0 && specks * 8 > targetNumFaces / 10 {
                source = selectingFaces(MLXArray(keep, [faceCount])); report.droppedComponents = specks
            }
        }
        // The quadrics carry over from stage to stage (cost-ordered path), so every stage measures error
        // against the input surface, not against what the stage before left.
        var (current, quadrics) = source.simplifyRounds(targetNumFaces: targetNumFaces, iterations: 0 ..< 64, constraints: base)
        if current.faceCount <= targetNumFaces { return (current, report) }
        var relaxed = base
        let stages: [(String, (inout SimplifyConstraints) -> Void)] = [
            ("more-rounds", { _ in }),
            ("drop-specks", { _ in }),
            ("boundary", { $0.protectBoundary = false }),
            ("no-flip-guard", { $0.normalFlipGuard = false }),
            ("no-link-condition", { $0.linkCondition = false }),
        ]
        var iterBase = 64
        for (name, relax) in stages {
            relax(&relaxed)
            report.stage = name
            if name == "drop-specks" {
                // Floaters: every component holds a few faces however far it goes, so a cloud of them can hold
                // the whole budget (1,080 components on a 2k hat) while the strict rounds wear the body down,
                // and the relaxed stages then tear it. Components of the INPUT under 0.1 % of its area go and the
                // reduction starts again from what is left, before any guard is relaxed (cost-ordered loop only).
                guard base.costOrdered, report.droppedComponents == 0 else { continue }
                let (kept, n) = droppingSpecks(areaFraction: 1e-3)
                if n == 0 { continue }
                current = kept; quadrics = nil; report.droppedComponents = n
            }
            (current, quadrics) = current.simplifyRounds(targetNumFaces: targetNumFaces, iterations: iterBase ..< iterBase + 256,
                                                         constraints: relaxed, quadrics: quadrics)
            iterBase += 256
            if current.faceCount <= targetNumFaces { return (current, report) }
        }
        // Components, fewest faces first (ties: the one whose first face comes first).
        report.stage = "drop-components"
        let label = current.connectedComponents().asArray(Int32.self)
        let f = current.faces.asArray(Int32.self)
        let faceComp = (0 ..< current.faceCount).map { Int(label[Int(f[$0 * 3])]) }
        var size = [Int: Int](), first = [Int: Int]()
        for (fi, c) in faceComp.enumerated() { size[c, default: 0] += 1; if first[c] == nil { first[c] = fi } }
        var keep = Set(size.keys)
        var faces = current.faceCount
        for c in size.keys.sorted(by: { (size[$0]!, first[$0]!) < (size[$1]!, first[$1]!) }) where faces > targetNumFaces && keep.count > 1 {
            keep.remove(c); faces -= size[c]!; report.droppedComponents += 1
        }
        current = current.selectingFaces(MLXArray(faceComp.map { keep.contains($0) }, [current.faceCount]))
        if current.faceCount <= targetNumFaces { return (current, report) }
        // Last resort: keep the largest-area faces (ties by index) — the count is guaranteed.
        report.stage = "drop-faces"
        let area = current.faceAreas().asArray(Float.self)
        let order = (0 ..< current.faceCount).sorted { area[$0] != area[$1] ? area[$0] > area[$1] : $0 < $1 }
        var mask = [Bool](repeating: false, count: current.faceCount)
        for fi in order.prefix(targetNumFaces) { mask[fi] = true }
        report.droppedFaces = current.faceCount - targetNumFaces
        return (current.selectingFaces(MLXArray(mask, [current.faceCount])), report)
    }

    /// Rounds of `simplifyOneIteration` until ≤ target, no progress, or the iterations run out.
    /// With `costOrdered`, the vertex quadrics accumulate (Garland–Heckbert: a collapse's survivor takes the sum
    /// of both endpoints'), starting from the input's area-weighted face planes, or from `quadrics` if given. The
    /// unordered path rebuilds them from the current faces every round, as before 0.21.
    func simplifyRounds(targetNumFaces: Int, iterations: Range<Int>, constraints: SimplifyConstraints,
                        quadrics: [Float]? = nil) -> (mesh: Mesh, quadrics: [Float]?) {
        var current = self
        var Q: [Float]? = constraints.costOrdered ? (quadrics ?? areaWeightedQuadrics()) : nil
        for iter in iterations {
            if current.faceCount <= targetNumFaces { return (current, Q) }
            let (next, nextQ) = current.simplifyStep(iter: iter, constraints: constraints,
                                                     maxCollapses: constraints.costOrdered ? max(1, (current.faceCount - targetNumFaces + 1) / 2) : nil,
                                                     quadrics: Q)
            if next.faceCount == current.faceCount { return (current, Q) }  // no progress
            current = next; Q = nextQ
            if next.faceCount == 0 { return (current, Q) }
        }
        return (current, Q)
    }

    /// The floaters: components under `areaFraction` of the total area (never the largest), smallest first, while
    /// together they stay within `areaCap` of it. Areas sum in face order and components sort by (area, first
    /// face), so the choice is the same in every process. Returns, per face, whether it is kept.
    func speckMask(areaFraction: Float, areaCap: Float) -> (keep: [Bool], count: Int) {
        let label = connectedComponents().asArray(Int32.self)
        let f = faces.asArray(Int32.self), areas = faceAreas().asArray(Float.self)
        var compArea = [Int: Float](), first = [Int: Int](), total: Float = 0
        for fi in 0 ..< faceCount {
            let c = Int(label[Int(f[fi*3])])
            compArea[c, default: 0] += areas[fi]; total += areas[fi]
            if first[c] == nil { first[c] = fi }
        }
        let comps = compArea.keys.sorted { (compArea[$0]!, first[$0]!) < (compArea[$1]!, first[$1]!) }
        guard comps.count > 1 else { return ([Bool](repeating: true, count: faceCount), 0) }
        var drop = Set<Int>(), dropped: Float = 0
        for c in comps.dropLast() {   // the last is the largest
            let a = compArea[c]!
            if a >= areaFraction * total || dropped + a > areaCap * total { break }
            drop.insert(c); dropped += a
        }
        return ((0 ..< faceCount).map { !drop.contains(Int(label[Int(f[$0*3])])) }, drop.count)
    }

    /// Drop the floaters `speckMask` picks. Returns how many components went.
    func droppingSpecks(areaFraction: Float, areaCap: Float = 0.02) -> (Mesh, Int) {
        let (keep, n) = speckMask(areaFraction: areaFraction, areaCap: areaCap)
        return n == 0 ? (self, 0) : (selectingFaces(MLXArray(keep, [faceCount])), n)
    }

    /// The input's vertex quadrics, each face plane weighted by the face's area (the accumulated path's start).
    func areaWeightedQuadrics() -> [Float] {
        let v = vertices.asArray(Float.self), f = faces.asArray(Int32.self)
        var Q = [Float](repeating: 0, count: vertexCount * 10)
        for fi in 0 ..< faceCount {
            let i0 = Int(f[fi*3]), i1 = Int(f[fi*3 + 1]), i2 = Int(f[fi*3 + 2])
            let e1 = (v[i1*3] - v[i0*3], v[i1*3+1] - v[i0*3+1], v[i1*3+2] - v[i0*3+2])
            let e2 = (v[i2*3] - v[i0*3], v[i2*3+1] - v[i0*3+1], v[i2*3+2] - v[i0*3+2])
            let cx = e1.1 * e2.2 - e1.2 * e2.1, cy = e1.2 * e2.0 - e1.0 * e2.2, cz = e1.0 * e2.1 - e1.1 * e2.0
            let ln = (cx*cx + cy*cy + cz*cz).squareRoot()
            if ln < 1e-12 { continue }
            let w = ln / 2, nx = cx / ln, ny = cy / ln, nz = cz / ln
            let d = -(nx * v[i0*3] + ny * v[i0*3+1] + nz * v[i0*3+2])
            let k: [Float] = [nx*nx, nx*ny, nx*nz, nx*d, ny*ny, ny*nz, ny*d, nz*nz, nz*d, d*d]
            for vi in [i0, i1, i2] { for j in 0 ..< 10 { Q[vi*10 + j] += w * k[j] } }
        }
        return Q
    }

    /// One simplification round. Public for testing / step-by-step usage.
    /// `maxCollapses`: if set, only the `maxCollapses` cheapest finite-cost edges (ties by edge index) are candidates
    /// this round, so collapses go in cost order and a round never removes much more than is asked (an interior
    /// collapse removes two faces).
    public func simplifyOneIteration(iter: Int, constraints: SimplifyConstraints = .strict, maxCollapses: Int? = nil) -> Mesh {
        simplifyStep(iter: iter, constraints: constraints, maxCollapses: maxCollapses, quadrics: nil).mesh
    }

    /// One round. With `quadrics` (V×10, accumulated), costs use them and the survivors' sums come back, compacted
    /// like the mesh; without, the quadrics are rebuilt from the current faces (pre-0.21).
    func simplifyStep(iter: Int, constraints: SimplifyConstraints, maxCollapses: Int?, quadrics: [Float]?) -> (mesh: Mesh, quadrics: [Float]?) {
        let table = edgeTable()
        if table.count == 0 { return (self, quadrics) }

        let Q = quadrics.map { MLXArray($0, [vertexCount, 10]) } ?? vertexQuadrics()
        var accQ = quadrics
        var (rawCost, targetPos) = edgeCollapseCosts(quadrics: Q, edgeTable: table)
        if !constraints.protectBoundary {
            // Give the locked (non-2-face) edges a finite cost above every interior one, collapsing to
            // their midpoint, so they go last but can go.
            var c = rawCost.asArray(Float.self), tgtArr = targetPos.asArray(Float.self)
            let cnt = table.edgeFaceCount.asArray(Int32.self), ed = table.edges.asArray(Int32.self)
            let v = vertices.asArray(Float.self)
            let maxFinite = c.filter(\.isFinite).max() ?? 0
            for e in 0 ..< table.count where cnt[e] != 2 && !c[e].isFinite {
                let a = Int(ed[e*2]), b = Int(ed[e*2 + 1])
                var len2: Float = 0
                for k in 0 ..< 3 {
                    let d = v[a*3 + k] - v[b*3 + k]; len2 += d * d
                    tgtArr[e*3 + k] = (v[a*3 + k] + v[b*3 + k]) / 2
                }
                c[e] = maxFinite + 1 + len2
            }
            rawCost = MLXArray(c, [table.count]); targetPos = MLXArray(tgtArr, [table.count, 3])
        }
        let vea = vertexEdgeAdjacency(edgeTable: table)
        let edges = table.edges.asArray(Int32.self)

        // Link condition for an interior edge (a, b): the endpoints must
        // share exactly two neighbour vertices — the two face-opposite ones.
        // Collapsing an edge whose endpoints share more folds two distinct
        // edges into one, leaving a >2-face (non-manifold) edge. Violating
        // edges are excluded from this round's candidates (+inf cost) rather
        // than skipped at apply time, so their neighbours can still win the
        // Luby selection and the iteration keeps making progress; the next
        // iteration re-evaluates them on the updated topology.
        var costArr = rawCost.asArray(Float.self)
        let vAdj = vertexAdjacency(edgeTable: table)
        let nbr = vAdj.neighbors.asArray(Int32.self)
        let off = vAdj.offsets.asArray(Int32.self)
        // The link penalty applies only where the topology is already non-manifold: an edge with an endpoint on
        // a >2-face edge. Elsewhere the condition keeps excluding, so a manifold region stays manifold.
        var pinched = [Bool](repeating: false, count: constraints.linkPenalty != nil && constraints.costOrdered ? vertexCount : 0)
        if !pinched.isEmpty {
            let fc = table.edgeFaceCount.asArray(Int32.self)
            for e in 0 ..< table.count where fc[e] > 2 { pinched[Int(edges[e*2])] = true; pinched[Int(edges[e*2 + 1])] = true }
        }
        for e in 0..<table.count where constraints.linkCondition && costArr[e].isFinite {
            let a = Int(edges[e*2 + 0])
            let b = Int(edges[e*2 + 1])
            var common = 0
            for i in Int(off[a])..<Int(off[a + 1]) {
                let w = nbr[i]
                for j in Int(off[b])..<Int(off[b + 1]) where nbr[j] == w {
                    common += 1
                    break
                }
            }
            if common != 2 {
                if let pen = constraints.linkPenalty, !pinched.isEmpty, pinched[a] || pinched[b] { costArr[e] *= pen } else { costArr[e] = .infinity }
            }
        }
        let tgt = targetPos.asArray(Float.self)
        var verts = vertices.asArray(Float.self)
        var facesArr = faces.asArray(Int32.self)

        // Vertex redirect: identity by default. For each selected edge (a, b),
        // move a to v* and direct b → a.
        //
        // Greedy 1-ring lock: accept a selected collapse only when neither
        // endpoint nor any of their neighbours is an endpoint of an already-
        // accepted collapse this iteration. The Luby IS keeps selected edges
        // from sharing vertices, but two collapses at distance one (endpoints
        // joined by a mesh edge) can still fold two distinct edges onto the
        // same vertex pair, leaving a >2-face edge. Accepted collapses are
        // pairwise distance ≥ 2, so they touch disjoint face sets and each is
        // exactly the serial link-condition-checked case, which preserves
        // manifoldness. Rejected edges stay for later iterations.
        // Vertex → incident faces (flat CSR), for the normal-flip guard.
        var vfOff = [Int32](repeating: 0, count: vertexCount + 1)
        for fi in 0..<faceCount {
            for k in 0..<3 { vfOff[Int(facesArr[fi*3 + k]) + 1] += 1 }
        }
        for v in 0..<vertexCount { vfOff[v + 1] += vfOff[v] }
        var vfFaces = [Int32](repeating: 0, count: Int(vfOff[vertexCount]))
        var vfFill = vfOff
        for fi in 0..<faceCount {
            for k in 0..<3 {
                let v = Int(facesArr[fi*3 + k])
                vfFaces[Int(vfFill[v])] = Int32(fi)
                vfFill[v] += 1
            }
        }

        // Normal-flip guard: simulate the collapse (a→v*, b→v*) and reject it
        // if any surviving incident face's normal reverses. Without this,
        // collapses on thin double-shell geometry (o-voxel meshes) pull walls
        // through each other — the measured "shard" defect. This is the
        // standard QEM guard; CuMesh's simplify survives the same inputs.
        func normalFlips(_ a: Int, _ b: Int, _ tx: Float, _ ty: Float, _ tz: Float) -> Bool {
            for endpoint in [a, b] {
                for i in Int(vfOff[endpoint])..<Int(vfOff[endpoint + 1]) {
                    let fi = Int(vfFaces[i])
                    let i0 = Int(facesArr[fi*3]), i1 = Int(facesArr[fi*3 + 1]), i2 = Int(facesArr[fi*3 + 2])
                    // faces containing both endpoints degenerate away — skip
                    let hasA = i0 == a || i1 == a || i2 == a
                    let hasB = i0 == b || i1 == b || i2 == b
                    if hasA && hasB { continue }
                    func pos(_ v: Int) -> (Float, Float, Float) {
                        if v == a || v == b { return (tx, ty, tz) }
                        return (verts[v*3], verts[v*3 + 1], verts[v*3 + 2])
                    }
                    let o0 = (verts[i0*3], verts[i0*3 + 1], verts[i0*3 + 2])
                    let o1 = (verts[i1*3], verts[i1*3 + 1], verts[i1*3 + 2])
                    let o2 = (verts[i2*3], verts[i2*3 + 1], verts[i2*3 + 2])
                    let n0 = pos(i0), n1 = pos(i1), n2 = pos(i2)
                    // unnormalized normals before / after
                    let oe1 = (o1.0 - o0.0, o1.1 - o0.1, o1.2 - o0.2)
                    let oe2 = (o2.0 - o0.0, o2.1 - o0.1, o2.2 - o0.2)
                    let ne1 = (n1.0 - n0.0, n1.1 - n0.1, n1.2 - n0.2)
                    let ne2 = (n2.0 - n0.0, n2.1 - n0.1, n2.2 - n0.2)
                    let ox = oe1.1 * oe2.2 - oe1.2 * oe2.1
                    let oy = oe1.2 * oe2.0 - oe1.0 * oe2.2
                    let oz = oe1.0 * oe2.1 - oe1.1 * oe2.0
                    let nx = ne1.1 * ne2.2 - ne1.2 * ne2.1
                    let ny = ne1.2 * ne2.0 - ne1.0 * ne2.2
                    let nz = ne1.0 * ne2.1 - ne1.1 * ne2.0
                    if ox * nx + oy * ny + oz * nz <= 0 { return true }
                }
            }
            return false
        }

        // Cost order (AB-T-0758). The pool is the 4k cheapest finite edges that pass the flip guard; the rest
        // wait for a later round. Ties (a flat area costs ~0 everywhere) break on a hash of the edge id, so equal
        // edges spread over the surface instead of clustering by index, which starved the independent set.
        // Testing the guard here, not only at apply time, lets an edge it would reject give its place to the
        // next cheapest (the 1-ring lock below keeps accepted collapses' faces disjoint, so a test on this
        // round's positions holds). At apply time the selected edges go in this same order, k at most.
        var rank: [Int32]? = nil
        if let k = maxCollapses {
            func spread(_ e: Int) -> UInt32 { var x = UInt32(truncatingIfNeeded: e) &* 0x9E37_79B1; x ^= x >> 15; x = x &* 0x85EB_CA77; x ^= x >> 13; return x }
            let order = (0 ..< table.count).filter { costArr[$0].isFinite }
                .sorted { costArr[$0] != costArr[$1] ? costArr[$0] < costArr[$1] : (spread($0), $0) < (spread($1), $1) }
            var kept = 0
            var r = [Int32](repeating: -1, count: table.count)
            for e in order {
                if kept >= 4 * k { costArr[e] = .infinity; continue }
                let a = Int(edges[e*2]), b = Int(edges[e*2 + 1])
                if constraints.normalFlipGuard && normalFlips(a, b, tgt[e*3], tgt[e*3 + 1], tgt[e*3 + 2]) { costArr[e] = .infinity; continue }
                r[e] = Int32(kept); kept += 1
            }
            rank = r
        }
        let cost = MLXArray(costArr, [table.count])

        let selectedMask = selectIndependentEdges(
            edgeTable: table, cost: cost, vertexEdgeAdj: vea, iter: iter
        )

        let selected = selectedMask.asArray(Bool.self)
        var acceptedEndpoint = [Bool](repeating: false, count: vertexCount)
        var remap = (0..<vertexCount).map { Int32($0) }
        var applyOrder = (0 ..< table.count).filter { selected[$0] }
        if let r = rank { applyOrder.sort { r[$0] < r[$1] } }
        var accepted = 0
        for e in applyOrder {
            if let k = maxCollapses, accepted >= k { break }
            let a = Int(edges[e*2 + 0])
            let b = Int(edges[e*2 + 1])
            var blocked = acceptedEndpoint[a] || acceptedEndpoint[b]
            if !blocked {
                scan: for v in [a, b] {
                    for i in Int(off[v])..<Int(off[v + 1]) where acceptedEndpoint[Int(nbr[i])] {
                        blocked = true
                        break scan
                    }
                }
            }
            if blocked { continue }
            if constraints.normalFlipGuard && normalFlips(a, b, tgt[e*3], tgt[e*3 + 1], tgt[e*3 + 2]) { continue }
            acceptedEndpoint[a] = true
            acceptedEndpoint[b] = true
            accepted += 1
            verts[a*3 + 0] = tgt[e*3 + 0]
            verts[a*3 + 1] = tgt[e*3 + 1]
            verts[a*3 + 2] = tgt[e*3 + 2]
            remap[b] = Int32(a)
            if accQ != nil { for k in 0 ..< 10 { accQ![a*10 + k] += accQ![b*10 + k] } }
        }

        // Apply remap to face indices; flag any face that became degenerate
        // (two equal vertex indices after redirect).
        var faceValid = [Bool](repeating: true, count: faceCount)
        for fi in 0..<faceCount {
            let n0 = remap[Int(facesArr[fi*3 + 0])]
            let n1 = remap[Int(facesArr[fi*3 + 1])]
            let n2 = remap[Int(facesArr[fi*3 + 2])]
            facesArr[fi*3 + 0] = n0
            facesArr[fi*3 + 1] = n1
            facesArr[fi*3 + 2] = n2
            if n0 == n1 || n1 == n2 || n0 == n2 {
                faceValid[fi] = false
            }
        }

        if constraints.costOrdered {
            // Collapsing across fused thin walls stacks faces on the same three vertices. A copy with the same
            // winding draws nothing new and spends the budget (40 % of a 2k hat before this), so it goes; the
            // first in face order stays. An opposite-winding copy is the other side of a sheet and stays.
            struct Tri: Hashable { let a: Int32, b: Int32, c: Int32 }
            var seen = Set<Tri>(); seen.reserveCapacity(faceCount)
            for fi in 0 ..< faceCount where faceValid[fi] {
                let x = facesArr[fi*3], y = facesArr[fi*3 + 1], z = facesArr[fi*3 + 2]
                let t = x < y ? (x < z ? Tri(a: x, b: y, c: z) : Tri(a: z, b: x, c: y))
                              : (y < z ? Tri(a: y, b: z, c: x) : Tri(a: z, b: x, c: y))
                if !seen.insert(t).inserted { faceValid[fi] = false }
            }
        }
        let rewritten = Mesh(
            vertices: MLXArray(verts, [vertexCount, 3]),
            faces: MLXArray(facesArr, [faceCount, 3])
        )
        let out = rewritten.selectingFaces(MLXArray(faceValid, [faceCount]))
        guard let q = accQ else { return (out, nil) }
        // Compact the quadrics the way selectingFaces compacts vertices: referenced ones, in old-index order.
        var referenced = [Bool](repeating: false, count: vertexCount)
        for fi in 0 ..< faceCount where faceValid[fi] { for k in 0 ..< 3 { referenced[Int(facesArr[fi*3 + k])] = true } }
        var nq: [Float] = []; nq.reserveCapacity(out.vertexCount * 10)
        for vi in 0 ..< vertexCount where referenced[vi] { nq += q[(vi*10) ..< (vi*10 + 10)] }
        return (out, nq)
    }
}
