import Foundation
import MLX
import TRELLIS2

// Offline decoder memory + parity probe (AB-R-1310 follow-up). Reads the decoder inputs that
// trellis2-run-engine saves with DUMP_DECODER_INPUTS=<dir>, runs the shape decoder (free-run,
// capturing subdivision masks) and the tex decoder (guided by the dumped masks, exactly as the
// pipeline does), and prints the MLX GPU peak inside every block.
//
//   decodeprobe run <inputsDir> <outPrefix>     env WEIGHTS_DIR (consolidated), DECODE_LOW_MEMORY=1 for the low-memory path
//   decodeprobe compare <a.safetensors> <b.safetensors>   byte-for-byte equality of every array
setvbuf(stdout, nil, _IONBF, 0)
let args = CommandLine.arguments
func gb(_ b: Int) -> String { String(format: "%.2f", Double(b) / 1e9) }
func bytes(_ a: MLXArray) -> Data { a.asData(access: .copy).data }

if args.count == 4 && args[1] == "compare" {
    let a = try loadArrays(url: URL(fileURLWithPath: args[2])), b = try loadArrays(url: URL(fileURLWithPath: args[3]))
    var same = Set(a.keys) == Set(b.keys)
    if !same { print("key sets differ: \(a.keys.sorted()) vs \(b.keys.sorted())") }
    for k in a.keys.sorted() where b[k] != nil {
        let x = a[k]!, y = b[k]!
        let eq = x.shape == y.shape && x.dtype == y.dtype && bytes(x) == bytes(y)
        var note = ""
        if !eq && x.shape == y.shape {
            let d = MLX.abs(x.asType(.float32) - y.asType(.float32))
            note = String(format: " maxAbs=%.3g differing=%d/%d", d.max().item(Float.self), (d .> 0).sum().item(Int.self), x.size)
        }
        print("\(k) \(x.shape) \(eq ? "IDENTICAL" : "DIFFERENT")\(note)")
        same = same && eq
    }
    print(same ? "COMPARE: IDENTICAL" : "COMPARE: DIFFERENT")
    exit(same ? 0 : 1)
}
guard args.count == 4 && args[1] == "run", let wdir = ProcessInfo.processInfo.environment["WEIGHTS_DIR"] else {
    print("usage: decodeprobe run <inputsDir> <outPrefix> (WEIGHTS_DIR set) | decodeprobe compare <a> <b>"); exit(2)
}
let inDir = args[2], outPrefix = args[3]
let low = ProcessInfo.processInfo.environment["DECODE_LOW_MEMORY"] == "1"
func loadW(_ n: String) throws -> [String: MLXArray] {
    let w = try loadArrays(url: URL(fileURLWithPath: "\(wdir)/\(n).safetensors")); MLX.eval(Array(w.values)); return w
}
func traced(_ d: ShapeSlatDecoder, _ tag: String) -> ShapeSlatDecoder {
    d.trace = { label, n in
        print("  \(tag) \(label.padding(toLength: 7, withPad: " ", startingAt: 0)) voxels \(String(n).padding(toLength: 9, withPad: " ", startingAt: 0)) peak \(gb(Memory.peakMemory)) GB  active \(gb(Memory.activeMemory))")
        Memory.peakMemory = 0
    }
    return d
}
let shapeDec = traced(ShapeSlatDecoder(weights: try loadW("shape_dec")), "shape")
let texDec = traced(ShapeSlatDecoder(weights: try loadW("tex_dec")), "tex  ")
shapeDec.lowMemory = low; texDec.lowMemory = low
print("decodeprobe: low-memory \(low ? "ON" : "off"); weights loaded, active \(gb(Memory.activeMemory)) GB")

let si = try loadArrays(url: URL(fileURLWithPath: "\(inDir)/shape.safetensors"))
Memory.peakMemory = 0
var t = Date()
let (shapeOut, subs) = shapeDec.decodeCapturingSubs(SparseTensor(feats: si["feats"]!, coords: si["coords"]!))
MLX.eval(shapeOut.feats, shapeOut.coords)
let shapeS = -t.timeIntervalSinceNow
var shapeArrays: [String: MLXArray] = ["feats": shapeOut.feats, "coords": shapeOut.coords]
for (i, m) in subs.enumerated() { shapeArrays["mask\(i)"] = m }
try MLX.save(arrays: shapeArrays, url: URL(fileURLWithPath: "\(outPrefix)-shape.safetensors"))
print(String(format: "SHAPE: %d voxels in %.1f s", shapeOut.count, shapeS))
shapeArrays = [:]

let ti = try loadArrays(url: URL(fileURLWithPath: "\(inDir)/tex.safetensors"))
let guide = (0..<4).compactMap { ti["mask\($0)"] }
// The pipeline guides the tex decoder with the shape decoder's own masks: check the probe reproduced them.
let masksMatch = guide.count == subs.count && zip(guide, subs).allSatisfy { bytes($0.asType(.int32)) == bytes($1.asType(.int32)) }
print("shape masks match the pipeline's dumped tex guide: \(masksMatch)")
Memory.peakMemory = 0
t = Date()
let texOut = texDec(SparseTensor(feats: ti["feats"]!, coords: ti["coords"]!), guidedMasks: guide)
MLX.eval(texOut.feats)
let texS = -t.timeIntervalSinceNow
try MLX.save(arrays: ["feats": texOut.feats, "coords": texOut.coords], url: URL(fileURLWithPath: "\(outPrefix)-tex.safetensors"))
print(String(format: "TEX: %d voxels in %.1f s", texOut.count, texS))
