import CoreGraphics
import Foundation
import ImageIO
import MLXToolKit
import TRELLIS2
import Trellis2Kit

// AB-A-0395: the checks a host can make with what a job returns.
//
//   pixal3deval --original <glb> <response.json> <picture> [out.json] [overlay.png]
//     Projects the returned mesh onto the ORIGINAL picture (full resolution, not the crop) with the
//     returned camera (`ImageTo3DResponse.camera`, as trellis2-run-engine's RESPONSE_JSON writes it)
//     and the crop in the GLB (`asset.extras.trellis2.pixal3d_crop`), and reads silhouette IoU
//     against the picture's own alpha > 0.5 (or REF_ALPHA=<png>'s, for an opaque picture the package
//     matted). Nothing here calls the package: the projection is the formula in `Pixal3DCrop`'s
//     documentation. HALF_PIXEL=<r> adds upstream's half-pixel term at conditioning resolution r
//     (its projection puts pixel centres at integers, so its principal point sits 0.5/r of the crop
//     right of and below the crop's centre).
//
//   pixal3deval --crop-check <picture>
//     CPU round trip of the reported crop: resamples the picture's alpha through the box
//     `Pixal3DPreprocess.singleViewCrop` reports (host-side code), compares it with the package's own
//     crop-frame alpha (`singleViewAlpha`, 512²), and searches shifts of the box (±3 px of the
//     picture, 0.5 px steps). A right crop has its best match at no shift.
//
//   pixal3deval --render-ortho <glb> <out.png> [size] [margin]
//     Renders a GLB's base colour unlit and orthographically from the Pixal3D front (the camera at
//     −Y looking +Y, Z up; a `y_up: false` GLB), on transparent, the subject spanning 1/margin of the
//     picture (default 1.1). For question 4: an orthographic picture whose true shape is known.

struct GLBMesh {
    let json: [String: Any]
    let positions: [Float]
    let uvs: [Float]?
    let indices: [UInt32]
    let atlas: (pixels: [UInt8], width: Int, height: Int)?

    init(path: String) throws {
        let glb = try Data(contentsOf: URL(fileURLWithPath: path))
        func u32(_ o: Int) -> Int { Int(glb.subdata(in: o ..< o + 4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }.littleEndian) }
        let jsonLen = u32(12)
        json = try JSONSerialization.jsonObject(with: glb.subdata(in: 20 ..< 20 + jsonLen)) as! [String: Any]
        let binStart = 20 + jsonLen + 8
        let bufferViews = json["bufferViews"] as! [[String: Any]]
        let accessors = json["accessors"] as! [[String: Any]]
        func viewBytes(_ bv: Int) -> Data {
            let v = bufferViews[bv]
            let off = (v["byteOffset"] as? Int) ?? 0, len = v["byteLength"] as! Int
            return glb.subdata(in: binStart + off ..< binStart + off + len)
        }
        func floats(_ acc: Int) -> [Float] {
            viewBytes(accessors[acc]["bufferView"] as! Int).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let prim = ((json["meshes"] as! [[String: Any]])[0]["primitives"] as! [[String: Any]])[0]
        let attrs = prim["attributes"] as! [String: Int]
        positions = floats(attrs["POSITION"]!)
        uvs = attrs["TEXCOORD_0"].map { floats($0) }
        indices = viewBytes(accessors[prim["indices"] as! Int]["bufferView"] as! Int)
            .withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        if let images = json["images"] as? [[String: Any]], let bv = images.first?["bufferView"] as? Int,
           let src = CGImageSourceCreateWithData(viewBytes(bv) as CFData, nil),
           let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) {
            atlas = (rgba8(cg, cg.width, cg.height), cg.width, cg.height)
        } else {
            atlas = nil
        }
    }

    /// `asset.extras.trellis2`, or nil.
    var trellis2Extras: [String: Any]? {
        ((json["asset"] as? [String: Any])?["extras"] as? [String: Any])?["trellis2"] as? [String: Any]
    }
}

/// RGBA8, premultiplied, rows top-down.
func rgba8(_ cg: CGImage, _ w: Int, _ h: Int) -> [UInt8] {
    var px = [UInt8](repeating: 0, count: w * h * 4)
    px.withUnsafeMutableBytes { buf in
        let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    }
    return px
}

func loadCG(_ path: String) -> CGImage {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { fatalError("cannot decode \(path)") }
    return cg
}

/// The picture's alpha in [0,1] at w×h. An image with no alpha channel gives its luminance (a matte PNG).
func alphaPlane(_ cg: CGImage, _ w: Int, _ h: Int) -> [Float] {
    let px = rgba8(cg, w, h)
    let hasAlpha: Bool
    switch cg.alphaInfo { case .none, .noneSkipFirst, .noneSkipLast: hasAlpha = false; default: hasAlpha = true }
    return (0 ..< w * h).map { i in
        hasAlpha ? Float(px[4 * i + 3]) / 255
                 : (0.2126 * Float(px[4 * i]) + 0.7152 * Float(px[4 * i + 1]) + 0.0722 * Float(px[4 * i + 2])) / 255
    }
}

func writePNG(_ rgba: [UInt8], _ w: Int, _ h: Int, _ path: String) {
    let provider = CGDataProvider(data: Data(rgba) as CFData)!
    let cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                     space: CGColorSpace(name: CGColorSpace.sRGB)!,
                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(dst, cg, nil); CGImageDestinationFinalize(dst)
}

/// Coverage raster of screen-space triangles: pixel (i, j) is covered when its centre (i+0.5, j+0.5)
/// is inside a triangle. Optional per-pixel depth/barycentric callback for shading (nearest wins).
func rasterize(sx: [Double], sy: [Double], depth: [Double], indices: [UInt32], width W: Int, height H: Int,
               shade: ((Int, (Int, Int, Int), (Double, Double, Double)) -> Void)? = nil) -> [Bool] {
    var cov = [Bool](repeating: false, count: W * H)
    var zbuf = [Double](repeating: .infinity, count: shade == nil ? 0 : W * H)
    for t in 0 ..< indices.count / 3 {
        let a = Int(indices[3 * t]), b = Int(indices[3 * t + 1]), c = Int(indices[3 * t + 2])
        let x0 = sx[a], y0 = sy[a], x1 = sx[b], y1 = sy[b], x2 = sx[c], y2 = sy[c]
        let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12 || !area.isFinite { continue }
        let minX = max(0, Int(floor(min(x0, x1, x2) - 0.5))), maxX = min(W - 1, Int(ceil(max(x0, x1, x2) - 0.5)))
        let minY = max(0, Int(floor(min(y0, y1, y2) - 0.5))), maxY = min(H - 1, Int(ceil(max(y0, y1, y2) - 0.5)))
        if minX > maxX || minY > maxY { continue }
        for py in minY ... maxY {
            let Y = Double(py) + 0.5
            for px in minX ... maxX {
                let X = Double(px) + 0.5
                let w0 = ((x1 - X) * (y2 - Y) - (x2 - X) * (y1 - Y)) / area
                let w1 = ((x2 - X) * (y0 - Y) - (x0 - X) * (y2 - Y)) / area
                let w2 = 1 - w0 - w1
                if w0 < 0 || w1 < 0 || w2 < 0 { continue }
                let k = py * W + px
                cov[k] = true
                if let shade {
                    let z = w0 * depth[a] + w1 * depth[b] + w2 * depth[c]
                    if z < zbuf[k] { zbuf[k] = z; shade(k, (a, b, c), (w0, w1, w2)) }
                }
            }
        }
    }
    return cov
}

func numberArray(_ any: Any?) -> [Double]? { (any as? [Any])?.compactMap { ($0 as? NSNumber)?.doubleValue } }

func runOriginal(_ args: [String]) throws {
    guard args.count >= 5 else { fatalError("usage: pixal3deval --original <glb> <response.json> <picture> [out.json] [overlay.png]") }
    let env = ProcessInfo.processInfo.environment
    let mesh = try GLBMesh(path: args[2])
    guard let crop = numberArray(mesh.trellis2Extras?["pixal3d_crop"]), crop.count == 4 else {
        fatalError("\(args[2]): no asset.extras.trellis2.pixal3d_crop (a GLB before v0.19.0, or not single-view Pixal3D)")
    }
    let resp = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: args[3]))) as! [String: Any]
    let cam = resp["camera"] as! [String: Any]
    let fov = (cam["fovXDegrees"] as! NSNumber).doubleValue * .pi / 180
    let w2c = Mat4(flat: numberArray(cam["cameraToWorld"])!).inverse

    let picture = loadCG(args[4])
    let W = picture.width, H = picture.height
    if let size = numberArray(mesh.trellis2Extras?["pixal3d_image_size"]), size != [Double(W), Double(H)] {
        fatalError("pixal3d_image_size \(size) is not this picture's \(W)×\(H)")
    }
    let ref = alphaPlane(env["REF_ALPHA"].map(loadCG) ?? picture, W, H)

    // The host formula (Pixal3DCrop): camera frame −Z forward, +Y up; fovX spans the crop.
    let (cx0, cy0, cw, ch) = (crop[0], crop[1], crop[2], crop[3])
    let half = env["HALF_PIXEL"].flatMap(Double.init).map { 0.5 / $0 } ?? 0
    let t2 = 2 * tan(fov / 2)
    let P = mesh.positions, nV = P.count / 3
    var sx = [Double](repeating: 0, count: nV), sy = sx, sd = sx
    for i in 0 ..< nV {
        let x = Double(P[3 * i]), y = Double(P[3 * i + 1]), z = Double(P[3 * i + 2])
        let xc = w2c[0, 0] * x + w2c[0, 1] * y + w2c[0, 2] * z + w2c[0, 3]
        let yc = w2c[1, 0] * x + w2c[1, 1] * y + w2c[1, 2] * z + w2c[1, 3]
        let zc = w2c[2, 0] * x + w2c[2, 1] * y + w2c[2, 2] * z + w2c[2, 3]
        let d = -zc
        sx[i] = cx0 + cw * (0.5 + xc / (d * t2) + half)
        sy[i] = cy0 + ch * (0.5 - yc / (d * t2) + half)
        sd[i] = d
    }
    let cov = rasterize(sx: sx, sy: sy, depth: sd, indices: mesh.indices, width: W, height: H)
    var inter = 0, uni = 0, refN = 0, covN = 0
    for k in 0 ..< W * H {
        let a = ref[k] > 0.5
        if a { refN += 1 }; if cov[k] { covN += 1 }
        if a && cov[k] { inter += 1 }
        if a || cov[k] { uni += 1 }
    }
    let iou = Double(inter) / Double(max(uni, 1))
    print(String(format: "ORIGINAL iou=%.4f picture=%dx%d crop=[%.2f, %.2f, %.2f, %.2f] fov=%.2f° mask=%d render=%d half_pixel=%@  %@",
                 iou, W, H, cx0, cy0, cw, ch, fov * 180 / .pi, refN, covN, env["HALF_PIXEL"] ?? "off",
                 (args[2] as NSString).lastPathComponent))
    if args.count >= 6 {
        let out: [String: Any] = ["glb": args[2], "picture": args[4], "iou": iou, "picture_size": [W, H], "crop": crop,
                                  "fov_deg": fov * 180 / .pi, "mask_px": refN, "render_px": covN,
                                  "half_pixel": env["HALF_PIXEL"] ?? "off", "ref_alpha": env["REF_ALPHA"] ?? "picture"]
        try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: args[5]))
    }
    if args.count >= 7 {
        // the picture, dimmed; the mesh's silhouette in green where it agrees, red where only the mesh, blue only the picture
        var px = rgba8(picture, W, H)
        for k in 0 ..< W * H {
            let a = ref[k] > 0.5
            for c in 0 ..< 3 { px[4 * k + c] = UInt8(Double(px[4 * k + c]) * 0.55) }
            px[4 * k + 3] = 255
            if cov[k] && a { px[4 * k + 1] = UInt8(min(255, Int(px[4 * k + 1]) + 90)) }
            else if cov[k] { px[4 * k] = 255; px[4 * k + 1] = 40; px[4 * k + 2] = 40 }
            else if a { px[4 * k] = 40; px[4 * k + 1] = 90; px[4 * k + 2] = 255 }
        }
        // the crop's outline
        func dot(_ x: Int, _ y: Int) { if x >= 0, x < W, y >= 0, y < H { let k = (y * W + x) * 4; px[k] = 255; px[k + 1] = 220; px[k + 2] = 0 } }
        let x0 = Int(cx0.rounded()), y0 = Int(cy0.rounded()), x1 = Int((cx0 + cw).rounded()) - 1, y1 = Int((cy0 + ch).rounded()) - 1
        for x in x0 ... x1 { for d in 0 ..< 3 { dot(x, y0 + d); dot(x, y1 - d) } }
        for y in y0 ... y1 { for d in 0 ..< 3 { dot(x0 + d, y); dot(x1 - d, y) } }
        writePNG(px, W, H, args[6])
    }
}

func runCropCheck(_ args: [String]) throws {
    guard args.count >= 3 else { fatalError("usage: pixal3deval --crop-check <picture>") }
    let data = try Data(contentsOf: URL(fileURLWithPath: args[2]))
    let img = Image(format: args[2].lowercased().hasSuffix(".png") ? .png : .jpeg, data: data)
    let crop = try Pixal3DPreprocess.singleViewCrop(img)
    let res = 512
    guard let pkg = try Pixal3DPreprocess.singleViewAlpha(img, size: res) else {
        print(String(format: "CROPCHECK no alpha: crop=[%.2f, %.2f, %.2f, %.2f] (the whole picture %dx%d)",
                     crop.x, crop.y, crop.width, crop.height, crop.imageWidth, crop.imageHeight))
        return
    }
    let cg = loadCG(args[2])
    let W = cg.width, H = cg.height
    let alpha = alphaPlane(cg, W, H)
    func at(_ x: Int, _ y: Int) -> Float { x >= 0 && x < W && y >= 0 && y < H ? alpha[y * W + x] : 0 }
    func bilinear(_ ex: Double, _ ey: Double) -> Float {   // edge coordinates → sample at pixel centres
        let fx = ex - 0.5, fy = ey - 0.5
        let x0 = Int(floor(fx)), y0 = Int(floor(fy))
        let tx = Float(fx - Double(x0)), ty = Float(fy - Double(y0))
        return (at(x0, y0) * (1 - tx) + at(x0 + 1, y0) * tx) * (1 - ty) + (at(x0, y0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1) * tx) * ty
    }
    // host resample of the picture through a box, 4×4 supersampled per output pixel
    func resample(dx: Double, dy: Double) -> [Float] {
        var out = [Float](repeating: 0, count: res * res)
        let n = 4
        for j in 0 ..< res { for i in 0 ..< res {
            var s: Float = 0
            for b in 0 ..< n { for a in 0 ..< n {
                let u = (Double(i) + (Double(a) + 0.5) / Double(n)) / Double(res)
                let v = (Double(j) + (Double(b) + 0.5) / Double(n)) / Double(res)
                s += bilinear(crop.x + dx + u * crop.width, crop.y + dy + v * crop.height)
            } }
            out[j * res + i] = s / Float(n * n)
        } }
        return out
    }
    func l1(_ a: [Float]) -> Double { zip(a, pkg).reduce(0) { $0 + Double(abs($1.0 - $1.1)) } / Double(res * res) }
    var best = (dx: 0.0, dy: 0.0, err: Double.infinity)
    let atZero = l1(resample(dx: 0, dy: 0))
    for iy in -6 ... 6 { for ix in -6 ... 6 {
        let dx = Double(ix) * 0.5, dy = Double(iy) * 0.5
        let e = l1(resample(dx: dx, dy: dy))
        if e < best.err { best = (dx, dy, e) }
    } }
    print(String(format: "CROPCHECK crop=[%.2f, %.2f, %.2f, %.2f] picture=%dx%d  L1@0=%.5f  best shift (%+.1f, %+.1f) px L1=%.5f  %@",
                 crop.x, crop.y, crop.width, crop.height, W, H, atZero, best.dx, best.dy, best.err,
                 (args[2] as NSString).lastPathComponent))
}

func runRenderOrtho(_ args: [String]) throws {
    guard args.count >= 4 else { fatalError("usage: pixal3deval --render-ortho <glb> <out.png> [size] [margin]") }
    let mesh = try GLBMesh(path: args[2])
    let S = args.count >= 5 ? Int(args[4])! : 1024
    let margin = args.count >= 6 ? Double(args[5])! : 1.1
    guard let atlas = mesh.atlas, let UV = mesh.uvs else { fatalError("no base-colour atlas") }
    let P = mesh.positions, nV = P.count / 3
    // front view: screen x = world x, screen up = world z, depth = world y (camera at −Y)
    var minX = Double.infinity, maxX = -Double.infinity, minZ = Double.infinity, maxZ = -Double.infinity
    for i in 0 ..< nV {
        minX = min(minX, Double(P[3 * i])); maxX = max(maxX, Double(P[3 * i]))
        minZ = min(minZ, Double(P[3 * i + 2])); maxZ = max(maxZ, Double(P[3 * i + 2]))
    }
    let ext = max(maxX - minX, maxZ - minZ), scale = Double(S) / (ext * margin)
    let mx = (minX + maxX) / 2, mz = (minZ + maxZ) / 2
    var sx = [Double](repeating: 0, count: nV), sy = sx, sd = sx
    for i in 0 ..< nV {
        sx[i] = Double(S) / 2 + (Double(P[3 * i]) - mx) * scale
        sy[i] = Double(S) / 2 - (Double(P[3 * i + 2]) - mz) * scale
        sd[i] = Double(P[3 * i + 1])
    }
    var px = [UInt8](repeating: 0, count: S * S * 4)
    _ = rasterize(sx: sx, sy: sy, depth: sd, indices: mesh.indices, width: S, height: S) { k, tri, w in
        let u = Float(w.0) * UV[2 * tri.0] + Float(w.1) * UV[2 * tri.1] + Float(w.2) * UV[2 * tri.2]
        let v = Float(w.0) * UV[2 * tri.0 + 1] + Float(w.1) * UV[2 * tri.1 + 1] + Float(w.2) * UV[2 * tri.2 + 1]
        let ax = min(max(Int(u * Float(atlas.width)), 0), atlas.width - 1)
        let ay = min(max(Int(v * Float(atlas.height)), 0), atlas.height - 1)
        let o = (ay * atlas.width + ax) * 4
        px[4 * k] = atlas.pixels[o]; px[4 * k + 1] = atlas.pixels[o + 1]; px[4 * k + 2] = atlas.pixels[o + 2]; px[4 * k + 3] = 255
    }
    writePNG(px, S, S, args[3])
    print(String(format: "ORTHO %@ → %@ %d² (subject %.3f × %.3f, depth %.3f)", (args[2] as NSString).lastPathComponent,
                 args[3], S, maxX - minX, maxZ - minZ, depthExtent(P)))
}

/// Extent along world Y (the Pixal3D front camera's view axis in a `y_up: false` GLB).
func depthExtent(_ P: [Float]) -> Double {
    var lo = Double.infinity, hi = -Double.infinity
    for i in Swift.stride(from: 1, to: P.count, by: 3) { lo = min(lo, Double(P[i])); hi = max(hi, Double(P[i])) }
    return hi - lo
}

//   pixal3deval --compare <generated.glb> <source.glb>
//     Question 4: how close a mesh generated from `--render-ortho`'s picture of <source> is to <source>.
//     Both are in the Pixal3D front frame (`y_up: false`). The generated mesh is aligned by its
//     bounding box (uniform scale from the across/up extents, centres matched), then: symmetric
//     chamfer (mean nearest-vertex distance both ways) and the mean |Δdepth| of the front and back
//     surfaces on a 64² grid across the picture, each as a fraction of the source's across extent.
func runCompare(_ args: [String]) throws {
    guard args.count >= 4 else { fatalError("usage: pixal3deval --compare <generated.glb> <source.glb>") }
    let gen = try GLBMesh(path: args[2]).positions, src = try GLBMesh(path: args[3]).positions
    func box(_ P: [Float]) -> (lo: [Double], hi: [Double]) {
        var lo = [Double](repeating: .infinity, count: 3), hi = [Double](repeating: -.infinity, count: 3)
        for i in 0 ..< P.count / 3 { for a in 0 ..< 3 { lo[a] = min(lo[a], Double(P[3*i+a])); hi[a] = max(hi[a], Double(P[3*i+a])) } }
        return (lo, hi)
    }
    let bg = box(gen), bs = box(src)
    let s = ((bs.hi[0] - bs.lo[0]) + (bs.hi[2] - bs.lo[2])) / ((bg.hi[0] - bg.lo[0]) + (bg.hi[2] - bg.lo[2]))
    let cg = (0 ..< 3).map { (bg.lo[$0] + bg.hi[$0]) / 2 }, cs = (0 ..< 3).map { (bs.lo[$0] + bs.hi[$0]) / 2 }
    let G: [[Double]] = (0 ..< gen.count / 3).map { i in (0 ..< 3).map { a in (Double(gen[3*i+a]) - cg[a]) * s + cs[a] } }
    let S: [[Double]] = (0 ..< src.count / 3).map { i in (0 ..< 3).map { a in Double(src[3*i+a]) } }
    let across = bs.hi[0] - bs.lo[0]
    // nearest-vertex distance through a uniform grid
    func meanNN(_ from: [[Double]], _ to: [[Double]]) -> Double {
        let cell = across / 64
        var grid: [Int64: [Int]] = [:]
        func key(_ p: [Double]) -> (Int, Int, Int) { (Int(floor(p[0] / cell)), Int(floor(p[1] / cell)), Int(floor(p[2] / cell))) }
        func pack(_ k: (Int, Int, Int)) -> Int64 { Int64(k.0 + 4096) << 26 | Int64(k.1 + 4096) << 13 | Int64(k.2 + 4096) }
        for (j, p) in to.enumerated() { grid[pack(key(p)), default: []].append(j) }
        var sum = 0.0, n = 0
        for i in Swift.stride(from: 0, to: from.count, by: max(1, from.count / 20000)) {
            let p = from[i], k = key(p)
            var best = Double.infinity, r = 1
            while best == .infinity || Double(r - 1) * cell < best.squareRoot() {
                for dx in -r ... r { for dy in -r ... r { for dz in -r ... r where max(abs(dx), abs(dy), abs(dz)) == r || r == 1 {
                    for j in grid[pack((k.0 + dx, k.1 + dy, k.2 + dz))] ?? [] {
                        let q = to[j]; let d = (p[0]-q[0])*(p[0]-q[0]) + (p[1]-q[1])*(p[1]-q[1]) + (p[2]-q[2])*(p[2]-q[2])
                        if d < best { best = d }
                    }
                } } }
                r += 1
                if r > 64 { break }
            }
            sum += best.squareRoot(); n += 1
        }
        return sum / Double(max(n, 1))
    }
    let chamfer = (meanNN(G, S) + meanNN(S, G)) / 2 / across
    // front/back depth maps on a 64² grid over x/z
    func depthMaps(_ P: [[Double]]) -> (front: [Double], back: [Double]) {
        var f = [Double](repeating: .infinity, count: 64 * 64), b = [Double](repeating: -.infinity, count: 64 * 64)
        let ext = max(bs.hi[0] - bs.lo[0], bs.hi[2] - bs.lo[2])
        for p in P {
            let u = Int((p[0] - (cs[0] - ext / 2)) / ext * 64), v = Int((p[2] - (cs[2] - ext / 2)) / ext * 64)
            guard u >= 0, u < 64, v >= 0, v < 64 else { continue }
            f[v * 64 + u] = min(f[v * 64 + u], p[1]); b[v * 64 + u] = max(b[v * 64 + u], p[1])
        }
        return (f, b)
    }
    let dg = depthMaps(G), ds = depthMaps(S)
    var df = 0.0, db = 0.0, dt = 0.0, n = 0
    for k in 0 ..< 64 * 64 where dg.front[k].isFinite && ds.front[k].isFinite {
        df += abs(dg.front[k] - ds.front[k]); db += abs(dg.back[k] - ds.back[k])
        dt += (dg.back[k] - dg.front[k]) - (ds.back[k] - ds.front[k]); n += 1
    }
    let N = Double(max(n, 1))
    print(String(format: "COMPARE chamfer=%.4f front|dz|=%.4f back|dz|=%.4f thickness bias=%+.4f (of across %.3f; scale %.3f, %d cells)  %@ vs %@",
                 chamfer, df / N / across, db / N / across, dt / N / across, across, s, n,
                 (args[2] as NSString).lastPathComponent, (args[3] as NSString).lastPathComponent))
}
