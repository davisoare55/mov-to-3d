import CryptoKit
import Darwin
import Foundation

struct PackagedEngine: Sendable {
    private struct Manifest: Decodable, Sendable {
        let format: Int
        let build: String
        let version: String
        let archive_sha256: String
        let files: [String: String]
        let uv_sha256: String
        let licenses: [String: String]
    }

    private struct InvalidBundle: LocalizedError {
        let reason: String
        var errorDescription: String? { "MOV.3D: \(reason)" }
    }

    private let archive: URL
    private let tools: URL
    private let manifest: Manifest

    private static func regularData(_ url: URL, limit: Int = 128 * 1024 * 1024, allowEmpty: Bool = false) throws -> Data {
        let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard values.isRegularFile == true, values.isSymbolicLink == false, let size = values.fileSize,
              (allowEmpty || size > 0), size <= limit else { throw InvalidBundle(reason: "Invalid resource: \(url.lastPathComponent)") }
        return try Data(contentsOf: url, options: .mappedIfSafe)
    }

    private static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func digest(_ url: URL) throws -> String { try digest(regularData(url)) }

    private static func parts(_ name: String) throws -> [Substring] {
        let parts = name.split(separator: "/", omittingEmptySubsequences: false)
        guard !name.unicodeScalars.contains(where: { CharacterSet.controlCharacters.contains($0) }),
              parts.allSatisfy({ !$0.isEmpty && !$0.hasPrefix(".") && !$0.contains("\\") && !$0.contains(":") })
        else { throw InvalidBundle(reason: "Invalid packaged source member") }
        return parts
    }

    /// Returns nil only for a development build with no packaged resources.
    static func load(_ bundle: Bundle = .main) throws -> Self? {
        guard let resources = bundle.resourceURL else { throw InvalidBundle(reason: "Missing app resources") }
        let info = bundle.infoDictionary ?? [:]
        let archive = resources.appendingPathComponent("source.zip")
        let manifestFile = resources.appendingPathComponent("source-manifest.json")
        let fm = FileManager.default
        let hasResources = fm.fileExists(atPath: archive.path) || fm.fileExists(atPath: manifestFile.path)
        let hasManifest = info["MOV3DEngineSHA256"] != nil || info["MOV3DEngineManifestSHA256"] != nil
        if !hasResources && !hasManifest, info["MOVto3DRoot"] != nil || bundle.bundleURL.pathExtension != "app" {
            return nil
        }
        guard info["MOVto3DRoot"] == nil, let bin = bundle.executableURL?.deletingLastPathComponent(),
            let archiveDigest = info["MOV3DEngineSHA256"] as? String,
            let manifestDigest = info["MOV3DEngineManifestSHA256"] as? String
        else { throw InvalidBundle(reason: "Packaged source integrity check failed") }
        let manifest = try regularData(manifestFile, limit: 1024 * 1024)
        guard try digest(archive) == archiveDigest, digest(manifest) == manifestDigest else {
            throw InvalidBundle(reason: "Packaged source integrity check failed")
        }
        let result = try JSONDecoder().decode(Manifest.self, from: manifest)
        guard result.format == 2, result.version == info["CFBundleShortVersionString"] as? String,
              result.build == info["CFBundleVersion"] as? String, result.archive_sha256 == archiveDigest,
              result.version.range(of: #"^\d+\.\d+\.\d+$"#, options: .regularExpression) != nil,
              result.build.range(of: #"^[1-9][0-9]{0,5}$"#, options: .regularExpression) != nil,
              !result.files.isEmpty else { throw InvalidBundle(reason: "Packaged source version mismatch") }
        for name in result.files.keys { _ = try parts(name) }
        let uv = bin.appendingPathComponent("uv")
        guard try digest(uv) == result.uv_sha256, fm.isExecutableFile(atPath: uv.path),
              Set(result.licenses.keys) == ["LICENSE-APACHE", "LICENSE-MIT"] else {
            throw InvalidBundle(reason: "Bundled uv or its licenses are missing or damaged")
        }
        for (name, expected) in result.licenses {
            let file = resources.appendingPathComponent("licenses").appendingPathComponent(name)
            guard try digest(regularData(file, limit: 1024 * 1024)) == expected else {
                throw InvalidBundle(reason: "Bundled license differs: \(name)")
            }
        }
        return PackagedEngine(archive: archive, tools: bin, manifest: result)
    }

    func root(in support: URL) -> URL {
        support.appendingPathComponent("Engine-\(manifest.version)-\(manifest.build)-\(manifest.archive_sha256)/mov-to-3d", isDirectory: true)
    }

    private func checkFiles(_ folder: URL) throws {
        for (name, value) in manifest.files {
            var url = folder
            for part in try Self.parts(name) {
                url.appendPathComponent(String(part))
                guard try url.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false else {
                    throw InvalidBundle(reason: "Unexpected link in packaged source")
                }
            }
            // Empty source files are permitted in a signed archive.
            guard try Self.digest(Self.regularData(url, allowEmpty: true)) == value else {
                throw InvalidBundle(reason: "Packaged source differs for \(name)")
            }
        }
    }

    private let pendingData = Data("setup pending\n".utf8)
    private var readyData: Data { Data("\(manifest.version) \(manifest.build) \(manifest.archive_sha256)\n".utf8) }

    func installed(in support: URL) -> Bool {
        let root = root(in: support)
        let fm = FileManager.default
        guard realDirectory(support), realDirectory(root.deletingLastPathComponent()), realDirectory(root),
              (try? Self.regularData(root.appendingPathComponent(".ready"), limit: 256)) == readyData,
              realDirectory(root.appendingPathComponent(".venv")), realDirectory(root.appendingPathComponent(".venv-sam31")),
              fm.isExecutableFile(atPath: root.appendingPathComponent(".venv/bin/mov-to-3d").path),
              fm.isExecutableFile(atPath: root.appendingPathComponent(".venv/bin/python").path),
              fm.isExecutableFile(atPath: root.appendingPathComponent(".venv-sam31/bin/python").path)
        else { return false }
        return (try? checkFiles(root)) != nil
    }

    private func realDirectory(_ url: URL) -> Bool {
        let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        return values?.isDirectory == true && values?.isSymbolicLink == false
    }

    private func ensureDirectory(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        guard realDirectory(url) else { throw InvalidBundle(reason: "Invalid engine folder: \(url.path)") }
    }

    static func run(
        _ binary: URL, _ args: [String], from directory: URL,
        environment: [String: String], step: String, timeout: TimeInterval
    ) throws {
        let process = Process()
        process.executableURL = binary
        process.arguments = args
        process.currentDirectoryURL = directory
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
        let finished = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in finished.signal() }
        try process.run()
        if finished.wait(timeout: .now() + timeout) == .timedOut {
            let pid = process.processIdentifier
            if process.isRunning {
                // Foundation gives its child a process group. Target only a group proven to be its own.
                let target = Darwin.getpgid(pid) == pid ? -pid : pid
                Darwin.kill(target, SIGTERM)
                _ = finished.wait(timeout: .now() + .seconds(3))
                if target < 0 || process.isRunning { Darwin.kill(target, SIGKILL) }
                if process.isRunning { _ = finished.wait(timeout: .now() + .seconds(3)) }
            }
            throw InvalidBundle(reason: "\(step) timed out")
        }
        guard process.terminationStatus == 0 else {
            throw InvalidBundle(reason: "\(step) exited with status \(process.terminationStatus)")
        }
    }

    /// Call from the explicit setup flow only. The --check route calls load(), never prepare().
    private struct Form: Decodable { let size:Int, sha256:String }
    private struct Model: Decodable { let path:String, size:Int, sha256:String, skip:String?, compact:Form? }
    private var receiptKey:String {
        "modelConsent." + (manifest.files["THIRD_PARTY.md"] ?? "") + "." + (manifest.files["src/mov_to_3d/models.json"] ?? "")
    }
    var hasConsent:Bool { UserDefaults.standard.bool(forKey:receiptKey) }
    struct GroupInfo: Identifiable, Sendable {
        let id: String
        var bytes = 0
        var disk = 0
    }
    func modelGroups(in support: URL) throws -> [GroupInfo] {
        let file = "src/mov_to_3d/models.json"
        let data = try Self.regularData(root(in:support).appendingPathComponent(file))
        guard Self.digest(data)==manifest.files[file] else { throw InvalidBundle(reason:"Invalid catalog") }
        let entries = try JSONDecoder().decode([Model].self,from:data)
        var groups = [String:GroupInfo]()
        for item in entries where item.skip != "darwin" {
            let path = try Self.parts(item.path)
            guard let first = path.first else { throw InvalidBundle(reason:"Missing group") }
            let key = String(first)
            var group = groups[key] ?? GroupInfo(id:key)
            let url = support.appendingPathComponent("models").appendingPathComponent(item.path)
            var found = 0
            if let content = try? Self.regularData(url,limit:item.size) {
                let expected = content.count==item.compact?.size ? item.compact?.sha256 : content.count==item.size ? item.sha256 : nil
                if let expected, Self.digest(content)==expected { found = content.count }
            }
            if found == 0 { group.bytes += item.size }
            group.disk += found == 0 ? (item.compact?.size ?? item.size) : found
            groups[key] = group
        }
        guard !groups.isEmpty else { throw InvalidBundle(reason:"Empty catalog") }
        return groups.values.sorted { $0.disk < $1.disk }
    }
    func modelsReady(in support:URL) -> Bool {
        (try? modelGroups(in:support).allSatisfy { $0.bytes == 0 }) ?? false
    }
    func restore(in support:URL) throws -> Bool {
        if !installed(in:support) {
            let previous = try FileManager.default.contentsOfDirectory(at:support,includingPropertiesForKeys:nil)
            guard previous.contains(where: { $0.lastPathComponent.hasPrefix("Engine-") &&
                realDirectory($0) && (try? Self.regularData($0.appendingPathComponent("mov-to-3d/.ready"),limit:256)) != nil }) else {return false}
            try prepare(in:support)
        }
        // Repairs and additional groups always require an explicit download action.
        return true
    }

    func prepare(in support: URL, models: Bool = false, group: String? = nil) throws {
        let fm = FileManager.default
        let root = root(in: support)
        let engine = root.deletingLastPathComponent()
        try ensureDirectory(support)
        try ensureDirectory(engine)
        let lock = Darwin.open(engine.appendingPathComponent(".setup-lock").path, O_CREAT | O_NOFOLLOW | O_WRONLY | O_NONBLOCK, 0o600)
        guard lock >= 0 else { throw InvalidBundle(reason: "Could not lock engine folder") }
        defer { Darwin.close(lock) }
        var info = stat()
        guard fstat(lock, &info) == 0, info.st_mode & S_IFMT == S_IFREG, flock(lock, LOCK_EX | LOCK_NB) == 0 else {
            throw InvalidBundle(reason: "Engine setup is already running or its lock is invalid")
        }

        let ready = installed(in: support)
        if ready && !models { return }
        let python = support.appendingPathComponent("Python", isDirectory: true)
        let cache = support.appendingPathComponent("uv-cache.noindex", isDirectory: true)
        try ensureDirectory(python)
        try ensureDirectory(cache)
        var env = ProcessInfo.processInfo.environment.filter { ["HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "LOGNAME"].contains($0.key) }
        env["PATH"] = "\(tools.path):/usr/bin:/bin:/usr/sbin:/sbin"
        env["UV_CACHE_DIR"] = cache.path
        env["UV_PYTHON_INSTALL_DIR"] = python.path
        env["UV_MANAGED_PYTHON"] = "1"
        env["UV_NO_DEV"] = "1"
        env["UV_NO_CONFIG"] = "1"
        // A local installation may explicitly restrict first setup to the on-disk cache.
        if ProcessInfo.processInfo.environment["UV_OFFLINE"] == "1" { env["UV_OFFLINE"] = "1" }
        env["MOV_TO_3D_MODELS"] = support.appendingPathComponent("models", isDirectory: true).path
        env["UV_HTTP_TIMEOUT"] = "60"
        env["UV_HTTP_RETRIES"] = "2"
        env["PYTHONNOUSERSITE"] = "1"

        let cli = root.appendingPathComponent(".venv/bin/mov-to-3d")
        let marker = root.appendingPathComponent(".ready")
        if !ready {
            guard fm.isExecutableFile(atPath: tools.appendingPathComponent("uv").path) else {
                throw InvalidBundle(reason: "Bundled uv executable is missing")
            }
            if (try? fm.attributesOfItem(atPath: root.path)) != nil {
                guard realDirectory(root) else { throw InvalidBundle(reason: "Invalid existing source folder") }
                do { try checkFiles(root) } catch {
                    throw InvalidBundle(reason: "Engine files changed. Move this folder aside and retry: \(engine.path)")
                }
            } else {
                let stage = engine.appendingPathComponent(".stage-\(UUID().uuidString)", isDirectory: true)
                try fm.createDirectory(at: stage, withIntermediateDirectories: false)
                defer { try? fm.removeItem(at: stage) }
                guard try Self.digest(archive) == manifest.archive_sha256 else {
                    throw InvalidBundle(reason: "Packaged source changed before extraction")
                }
                try Self.run(URL(fileURLWithPath: "/usr/bin/ditto"), ["-x", "-k", archive.path, stage.path],
                             from: engine, environment: env, step: "Extracting engine files", timeout: 60)
                let extracted = stage.appendingPathComponent("mov-to-3d", isDirectory: true)
                guard realDirectory(extracted) else { throw InvalidBundle(reason: "Missing engine source in archive") }
                try checkFiles(extracted)
                try fm.moveItem(at: extracted, to: root)
            }
            for name in [".venv", ".venv-sam31"] {
                let path = root.appendingPathComponent(name)
                if (try? fm.attributesOfItem(atPath: path.path)) != nil && !realDirectory(path) {
                    throw InvalidBundle(reason: "Existing environment is not a real directory")
                }
            }
            if (try? fm.attributesOfItem(atPath: marker.path)) != nil {
                let existingMarker = try Self.regularData(marker, limit: 256)
                if existingMarker == readyData {
                    try pendingData.write(to: marker, options: .atomic)
                } else if existingMarker != pendingData {
                    throw InvalidBundle(reason: "Unexpected setup receipt: \(marker.path)")
                }
            }
            try Self.run(URL(fileURLWithPath: "/bin/bash"), [root.appendingPathComponent("scripts/setup.sh").path],
                         from: root, environment: env, step: "Installing locked Python dependencies", timeout: 1200)
            for name in [".venv", ".venv-sam31"] {
                try Self.run(root.appendingPathComponent("\(name)/bin/python"), ["--version"], from: root, environment: env,
                             step: "Checking Python in \(name)", timeout: 30)
            }
            try Self.run(cli, ["summary", "examples/demo.areas.json"], from: root, environment: env,
                         step: "Checking the installed engine", timeout: 60)
        }
        if !ready {
            try readyData.write(to: marker, options: .atomic)
            guard installed(in: support) else { throw InvalidBundle(reason: "Engine setup did not pass verification") }
        }
        if models {
            let modelSetup = "import sys; from mov_to_3d.models import install; install(compact=True, groups=sys.argv[1:] or None)"
            try Self.run(root.appendingPathComponent(".venv/bin/python"), ["-c", modelSetup] + (group.map { [$0] } ?? []),
                         from: root, environment: env, step: "Downloading tracking models", timeout: 3600)
            UserDefaults.standard.set(true,forKey:receiptKey)
        }
    }
}
