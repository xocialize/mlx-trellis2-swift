import Foundation
import MLX
import MLXMesh

// simplifyprobe IN.glb OUTDIR T1 T2 ... [--stall] : AB-T-0758. Loads a generated mesh (the GLB's triangles, its UV-seam
// duplicates welded back by exact position, so it is the DC-remeshed mesh MeshBake simplifies; a PLY works too) and
// writes OUTDIR/input.obj. For each target it runs simplify(hardCeiling:) with the pre-0.21 loop (.unordered, "old")
// and the current one (.strict, "new"), prints the stage each reached and the result's topology (faces, boundary and
// non-manifold edges, components), and writes OUTDIR/<target>-{old,new}.obj. --stall also reports where the plain
// strict simplify stalls and why. LINK_PENALTY=<x> overrides the new loop's link penalty.
let args = CommandLine.arguments
guard args.count >= 4 else { print("usage: simplifyprobe IN.glb OUTDIR T1 [T2 …]"); exit(2) }
let loaded = try readMesh(path: args[1])
let outDir = args[2]
try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
let targets = args[3...].compactMap { Int($0) }

// weld exact duplicates
var key = [SIMD3<Float>: Int32](); var pos: [Float] = []; var remap = [Int32](repeating: 0, count: loaded.vertexCount)
for v in 0 ..< loaded.vertexCount {
    let p = SIMD3(loaded.positions[v*3], loaded.positions[v*3+1], loaded.positions[v*3+2])
    if let k = key[p] { remap[v] = k } else { let k = Int32(pos.count / 3); key[p] = k; remap[v] = k; pos += [p.x, p.y, p.z] }
}
let idx = loaded.indices.map { remap[Int($0)] }
let mesh = Mesh(vertices: MLXArray(pos, [pos.count / 3, 3]), faces: MLXArray(idx, [idx.count / 3, 3]))

func describe(_ m: Mesh) -> String {
    let t = m.edgeTable()
    let nm = t.nonManifoldMask.asArray(Bool.self).filter { $0 }.count
    return "\(m.faceCount) faces, \(m.vertexCount) verts, \(m.numBoundaryEdges) boundary, \(nm) non-manifold edges, \(m.componentCount()) components"
}
func writeOBJ(_ m: Mesh, _ path: String) throws {
    let v = m.vertices.asArray(Float.self), f = m.faces.asArray(Int32.self)
    var s = ""; s.reserveCapacity(v.count * 12 + f.count * 8)
    for i in 0 ..< m.vertexCount { s += "v \(v[i*3]) \(v[i*3+1]) \(v[i*3+2])\n" }
    for i in 0 ..< m.faceCount { s += "f \(f[i*3]+1) \(f[i*3+1]+1) \(f[i*3+2]+1)\n" }
    try s.write(toFile: path, atomically: true, encoding: .utf8)
}
print("input (welded): \(describe(mesh))")
try writeOBJ(mesh, "\(outDir)/input.obj")
// Where the strict pass stalls, and why: edges that are not 2-face (locked), edges failing the link condition,
// edges the flip guard rejects, and the rest.
if CommandLine.arguments.contains("--stall") {
    let st = mesh.simplify(targetNumFaces: 100, maxIterations: 2000)
    MLX.eval(st.vertices, st.faces)
    let t = st.edgeTable(); let cnt = t.edgeFaceCount.asArray(Int32.self); let ed = t.edges.asArray(Int32.self)
    let adj = st.vertexAdjacency(edgeTable: t); let nb = adj.neighbors.asArray(Int32.self), of = adj.offsets.asArray(Int32.self)
    var locked = 0, link = 0, free = 0, lockedNM = 0
    for e in 0 ..< t.count {
        if cnt[e] != 2 { locked += 1; if cnt[e] > 2 { lockedNM += 1 }; continue }
        let a = Int(ed[e*2]), b = Int(ed[e*2+1]); var common = 0
        for i in Int(of[a]) ..< Int(of[a+1]) { for j in Int(of[b]) ..< Int(of[b+1]) where nb[j] == nb[i] { common += 1; break } }
        if common != 2 { link += 1 } else { free += 1 }
    }
    print("strict stall: \(describe(st)); edges \(t.count): not-2-face \(locked) (>2: \(lockedNM)), link-fail \(link), otherwise free \(free) (these are flip-rejected)")
    try writeOBJ(st, "\(outDir)/stall.obj")
}
for target in targets {
    var newBase = Mesh.SimplifyConstraints.strict
if let lp = ProcessInfo.processInfo.environment["LINK_PENALTY"].flatMap(Float.init) { newBase.linkPenalty = lp }
for (name, base) in [("old", Mesh.SimplifyConstraints.unordered), ("new", newBase)] {
        let t = Date()
        let (ceil, report) = mesh.simplify(hardCeiling: target, base: base)
        MLX.eval(ceil.vertices, ceil.faces)
        print("target \(target) \(name): stage \(report.stage) (dropped \(report.droppedComponents) components, \(report.droppedFaces) faces): \(describe(ceil))  [\(String(format: "%.2f", -t.timeIntervalSinceNow)) s]")
        try writeOBJ(ceil, "\(outDir)/\(target)-\(name).obj")
    }
}
