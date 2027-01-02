import CryptoKit
import XCTest
import NitroModules
@testable import LiteRTLM

/// What HybridModelStore's download does when the network answers, against a
/// stub server (a URLProtocol in front of the session) — the cases
/// HybridModelStoreDownloadTest covers on Android: a partial download kept and
/// continued with a Range request (from the bytes synced to disk, under a new
/// URL signature); the answers that start it over, keep it or discard it (a
/// server that ignores the range, a 416, a 206 of another version, a 503, a
/// 404); a continuation short of the whole file; two downloads of one file at
/// once; the sha256 check and the hash kept for a cached file; old partial
/// downloads deleted when another download starts; a download that would fill
/// the disk; names the cache reserves; and a new download that takes a 200 only.
final class HybridModelStoreDownloadTests: XCTestCase {
    private var store: HybridModelStore!
    private var names: [String] = []
    private let payload = Data((0..<(300 * 1024)).map { UInt8(truncatingIfNeeded: $0 &* 7 &+ 3) })
    private var availableCapacity: ((String) -> Int64)!

    override func setUp() {
        super.setUp()
        StubServer.reset()
        ResumableDownload.protocolClasses = [StubServer.self]
        availableCapacity = ResumableDownload.availableCapacity
        store = HybridModelStore()
    }

    override func tearDown() {
        for name in names {
            for file in files(startingWith: name) {
                try? FileManager.default.removeItem(atPath: folder + "/" + file)
            }
        }
        ResumableDownload.availableCapacity = availableCapacity
        ResumableDownload.syncBytes = 64 << 20
        ResumableDownload.protocolClasses = []
        StubServer.reset()
        store = nil
        super.tearDown()
    }

    // MARK: - Helpers

    /// A file name of this test; its files go in tearDown.
    private func fileName(_ base: String) -> String {
        let name = "\(base)-\(UUID().uuidString.prefix(8)).litertlm"
        names.append(name)
        return name
    }

    /// The models dir.
    private var folder: String {
        (path("any") as NSString).deletingLastPathComponent
    }

    /// A model's file and what lies next to it under its name.
    private func files(startingWith name: String) -> Set<String> {
        Set(((try? FileManager.default.contentsOfDirectory(atPath: folder)) ?? []).filter { $0.hasPrefix(name) })
    }

    private func path(_ name: String, _ suffix: String = "") -> String {
        try! store.getFilePath(fileName: name) + suffix
    }

    /// Bytes of the file, nil when it is not there.
    private func size(_ name: String, _ suffix: String = "") -> Int? {
        (try? FileManager.default.attributesOfItem(atPath: path(name, suffix)))?[.size] as? Int
    }

    private func download(_ name: String, sha256: String = "", progress: ProgressLog? = nil,
                          query: String = "") throws -> Promise<String> {
        try store.downloadFile(url: "https://stub.test/models/\(name)\(query)", fileName: name, headersJson: "{}",
                               sha256: sha256) { value in progress?.add(value) }
    }

    /// Writes a file into the models dir.
    private func write(_ name: String, _ suffix: String = "", _ data: Data) throws {
        try FileManager.default.createDirectory(atPath: (path(name) as NSString).deletingLastPathComponent,
                                                withIntermediateDirectories: true)
        XCTAssertTrue(FileManager.default.createFile(atPath: path(name, suffix), contents: data))
    }

    /// The record of a partial download, or the hash kept for a model (`.sha256`).
    private func json(_ name: String, _ suffix: String) -> [String: Any]? {
        FileManager.default.contents(atPath: path(name, suffix))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
    }

    private func modified(_ name: String, _ suffix: String) -> Date? {
        (try? FileManager.default.attributesOfItem(atPath: path(name, suffix)))?[.modificationDate] as? Date
    }

    /// The promise's result, or a failure when it has not settled within `seconds`.
    /// A slow CI machine took over 10 s to send the first request.
    private func settle(_ promise: Promise<String>, within seconds: TimeInterval = 60) -> Result<String, Error> {
        let settled = DispatchSemaphore(value: 0)
        let box = ResultBox()
        promise.then { path in
            box.result = .success(path)
            settled.signal()
        }.catch { error in
            box.result = .failure(error)
            settled.signal()
        }
        guard settled.wait(timeout: .now() + seconds) == .success, let result = box.result else {
            return .failure(NSError(domain: "test", code: 0,
                                    userInfo: [NSLocalizedDescriptionKey: "Not settled within \(seconds) s"]))
        }
        return result
    }

    /// The path the download resolved with; a rejection fails the test with the whole error.
    private func resolved(_ promise: Promise<String>, within seconds: TimeInterval = 60,
                          file: StaticString = #filePath, line: UInt = #line) throws -> String {
        switch settle(promise, within: seconds) {
        case .success(let path):
            return path
        case .failure(let error):
            XCTFail("The download rejected: \(error as NSError)", file: file, line: line)
            throw error
        }
    }

    private func waitUntil(_ what: String, _ condition: () -> Bool) {
        let deadline = Date().addingTimeInterval(5)
        while !condition() && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.01)
        }
        XCTAssertTrue(condition(), what)
    }

    private func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// The whole payload with its version and size; `pauseAfter` bytes, then it waits for `resume`.
    private func whole(etag: String = "\"v1\"", body: Data? = nil, pauseAfter: Int? = nil,
                       resume: DispatchSemaphore? = nil, dropAfter: Int? = nil) -> StubAnswer {
        let body = body ?? payload
        return StubAnswer(status: 200, headers: ["Content-Length": "\(body.count)", "ETag": etag], body: body,
                          pauseAfter: pauseAfter, resume: resume, dropAfter: dropAfter)
    }

    /// The rest of the payload from byte `from`.
    private func rest(from: Int, etag: String = "\"v1\"") -> StubAnswer {
        StubAnswer(status: 206, headers: [
            "Content-Range": "bytes \(from)-\(payload.count - 1)/\(payload.count)",
            "Content-Length": "\(payload.count - from)",
            "ETag": etag,
        ], body: payload.subdata(in: from..<payload.count))
    }

    /// A first call that the connection drops after `cut` bytes, from a server
    /// that named the file's version and size: the partial file stays. The
    /// connection drops once those bytes are on disk (a drop that comes before
    /// the session hands them over keeps nothing: testADropBeforeAnyByteIsWrittenStartsTheNextCallOver).
    private func leavePartial(_ name: String, cut: Int, sha256: String = "", query: String = "") throws {
        let resume = DispatchSemaphore(value: 0)
        StubServer.enqueue(whole(pauseAfter: cut, resume: resume, dropAfter: cut))
        let promise = try download(name, sha256: sha256, query: query)
        waitUntil("the download writes \(cut) bytes") { size(name, ".tmp") == cut }
        resume.signal()
        if case .success = settle(promise) {
            XCTFail("A dropped download must reject")
        }
        XCTAssertEqual(size(name, ".tmp"), cut)
        XCTAssertNotNil(size(name, ".tmp.json"))
        XCTAssertNil(size(name))
        XCTAssertEqual(StubServer.requests.count, 1)
        StubServer.forgetRequests()
    }

    // MARK: - A download and its partial file

    func testADownloadIsMovedIntoPlace() throws {
        let name = fileName("whole")
        StubServer.enqueue(whole())
        let progress = ProgressLog()

        let path = try resolved(try download(name, progress: progress))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertNil(size(name, ".tmp"))
        XCTAssertNil(size(name, ".tmp.json"))
        XCTAssertEqual(progress.values.first, 0)
        XCTAssertEqual(progress.values.last, 1)
        XCTAssertEqual(progress.values, progress.values.sorted())
    }

    func testADroppedDownloadKeepsItsPartialFile() throws {
        let name = fileName("kept")
        try leavePartial(name, cut: 100 * 1024)

        XCTAssertFalse(try store.isCached(fileName: name))
        XCTAssertFalse(try store.listCachedFiles().contains { $0.fileName.hasPrefix(name) })
    }

    func testADropBeforeAnyByteIsWrittenStartsTheNextCallOver() throws {
        // The connection drops right after the headers: the session can end the
        // task before it hands the delegate a byte, so the partial file may be
        // empty and go. Either way, a wrong sha256 on the next call rejects the
        // whole file and leaves nothing; the call after that gets the file.
        let name = fileName("early")
        StubServer.enqueue(whole(dropAfter: 100 * 1024))
        if case .success = settle(try download(name)) {
            XCTFail("A dropped download must reject")
        }
        StubServer.enqueue(whole())
        let wrong = String(repeating: "0", count: 64)

        guard case .failure(let error) = settle(try download(name, sha256: wrong)) else {
            return XCTFail("A sha256 mismatch must reject")
        }

        XCTAssertTrue(error.localizedDescription.contains("sha256 mismatch"), "\(error as NSError)")
        XCTAssertNil(size(name))
        XCTAssertNil(size(name, ".tmp"))
        XCTAssertNil(size(name, ".tmp.json"))
        StubServer.enqueue(whole())
        let path = try resolved(try download(name, sha256: sha256(payload)))
        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
    }

    func testTheNextCallContinuesWithARangeRequest() throws {
        let name = fileName("resume")
        try leavePartial(name, cut: 100 * 1024)
        StubServer.enqueue(rest(from: 100 * 1024))
        let progress = ProgressLog()

        let path = try resolved(try download(name, progress: progress))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        let request = try XCTUnwrap(StubServer.requests.first)
        XCTAssertEqual(request.value(forHTTPHeaderField: "Range"), "bytes=\(100 * 1024)-")
        XCTAssertEqual(request.value(forHTTPHeaderField: "If-Range"), "\"v1\"")
        XCTAssertNil(size(name, ".tmp"))
        XCTAssertNil(size(name, ".tmp.json"))
        // Progress counts the bytes already there, ends at 1, never decreases
        let values = progress.values
        XCTAssertGreaterThanOrEqual(values.count, 2)
        XCTAssertEqual(values.dropFirst().first ?? -1, Double(100 * 1024) / Double(payload.count), accuracy: 1e-9)
        XCTAssertEqual(values.last, 1)
        XCTAssertEqual(values, values.sorted())
    }

    func testAServerThatIgnoresTheRangeStartsTheFileOver() throws {
        let name = fileName("norange")
        try leavePartial(name, cut: 100 * 1024)
        StubServer.enqueue(whole())

        let path = try resolved(try download(name))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(StubServer.requests.count, 1)
    }

    func testAnUnsatisfiableRangeStartsOverWithoutIt() throws {
        let name = fileName("r416")
        try leavePartial(name, cut: 100 * 1024)
        StubServer.enqueue(StubAnswer(status: 416, headers: ["Content-Range": "bytes */\(payload.count)"]))
        StubServer.enqueue(whole())

        let path = try resolved(try download(name))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        let requests = StubServer.requests
        XCTAssertEqual(requests.count, 2)
        XCTAssertNotNil(requests.first?.value(forHTTPHeaderField: "Range"))
        XCTAssertNil(requests.last?.value(forHTTPHeaderField: "Range"), "The second request asks for the whole file")
    }

    func testARangeOfAnotherVersionIsNotAppended() throws {
        // The Hugging Face CDN answers 206 whatever If-Range says: the validator
        // of the 206 itself has to match.
        let name = fileName("changed")
        try leavePartial(name, cut: 100 * 1024)
        let v2 = Data(payload.reversed())
        StubServer.enqueue(rest(from: 100 * 1024, etag: "\"v2\""))
        StubServer.enqueue(whole(etag: "\"v2\"", body: v2))

        let path = try resolved(try download(name))

        XCTAssertEqual(FileManager.default.contents(atPath: path), v2)
        XCTAssertEqual(StubServer.requests.count, 2)
        XCTAssertNil(StubServer.requests.last?.value(forHTTPHeaderField: "Range"))
    }

    func testAServerErrorOnTheContinuationKeepsThePartialFile() throws {
        let name = fileName("busy")
        try leavePartial(name, cut: 100 * 1024)
        StubServer.enqueue(StubAnswer(status: 503))

        guard case .failure(let error) = settle(try download(name)) else {
            return XCTFail("A 503 must reject")
        }

        XCTAssertTrue(error.localizedDescription.contains("503"), error.localizedDescription)
        XCTAssertEqual(size(name, ".tmp"), 100 * 1024)
        XCTAssertNotNil(size(name, ".tmp.json"))
    }

    func testAContinuationTheServerNoLongerHasDiscardsThePartialFile() throws {
        for code in [404, 410] {
            let name = fileName("gone\(code)")
            try leavePartial(name, cut: 100 * 1024)
            StubServer.enqueue(StubAnswer(status: code))

            guard case .failure(let error) = settle(try download(name)) else {
                return XCTFail("A \(code) must reject")
            }

            XCTAssertTrue(error.localizedDescription.contains("HTTP \(code)"), error.localizedDescription)
            XCTAssertNil(size(name, ".tmp"))
            XCTAssertNil(size(name, ".tmp.json"))
            StubServer.forgetRequests()
        }
    }

    func testASignedUrlWithANewSignatureContinuesThePartialFile() throws {
        let name = fileName("signed")
        try leavePartial(name, cut: 100 * 1024, query: "?X-Amz-Signature=one")
        // The record keeps no signature
        XCTAssertEqual(json(name, ".tmp.json")?["url"] as? String, "https://stub.test/models/\(name)")
        StubServer.enqueue(rest(from: 100 * 1024))

        let path = try resolved(try download(name, query: "?X-Amz-Signature=two"))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(StubServer.requests.first?.value(forHTTPHeaderField: "Range"), "bytes=\(100 * 1024)-")
    }

    func testDeleteFileRemovesAPartialDownload() throws {
        let name = fileName("deleted")
        try leavePartial(name, cut: 100 * 1024)

        try store.deleteFile(fileName: name)

        waitUntil("the partial download goes") { size(name, ".tmp") == nil && size(name, ".tmp.json") == nil }
    }

    // MARK: - What reaches the disk

    private func syncedBytes(_ name: String) -> Int? {
        (json(name, ".tmp.json")?["syncedBytes"] as? NSNumber)?.intValue
    }

    func testADroppedDownloadRecordsWhatItSyncedToDisk() throws {
        let name = fileName("synced")
        try leavePartial(name, cut: 100 * 1024)

        XCTAssertEqual(syncedBytes(name), 100 * 1024)
    }

    func testALongDownloadSyncsToDiskAsItGoes() throws {
        ResumableDownload.syncBytes = 64 * 1024
        let name = fileName("long")
        let resume = DispatchSemaphore(value: 0)
        StubServer.enqueue(whole(pauseAfter: 128 * 1024, resume: resume))

        let running = try download(name)
        waitUntil("the record counts synced bytes while the download runs") { (syncedBytes(name) ?? 0) >= 64 * 1024 }
        XCTAssertNil(size(name))
        resume.signal()

        XCTAssertEqual(FileManager.default.contents(atPath: try resolved(running)), payload)
    }

    func testAResumeStartsAtTheLastByteSyncedToDisk() throws {
        let name = fileName("powercut")
        try leavePartial(name, cut: 100 * 1024)
        // As after a power cut: the file holds more than the record says reached the disk
        var record = try XCTUnwrap(json(name, ".tmp.json"))
        record["syncedBytes"] = 64 * 1024
        try JSONSerialization.data(withJSONObject: record).write(to: URL(fileURLWithPath: path(name, ".tmp.json")))
        StubServer.enqueue(rest(from: 64 * 1024))

        let path = try resolved(try download(name, sha256: sha256(payload)))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(StubServer.requests.first?.value(forHTTPHeaderField: "Range"), "bytes=\(64 * 1024)-")
    }

    func testARecordWithoutSyncedBytesStartsOver() throws {
        let name = fileName("unsynced")
        try leavePartial(name, cut: 100 * 1024)
        var record = try XCTUnwrap(json(name, ".tmp.json"))
        record["syncedBytes"] = nil
        try JSONSerialization.data(withJSONObject: record).write(to: URL(fileURLWithPath: path(name, ".tmp.json")))
        StubServer.enqueue(whole())

        let path = try resolved(try download(name))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertNil(StubServer.requests.first?.value(forHTTPHeaderField: "Range"))
    }

    func testADownloadThatWouldFillTheDiskFailsBeforeWritingAByte() throws {
        // Room for the file, not for the margin on top
        let room = Int64(payload.count)
        ResumableDownload.availableCapacity = { _ in room }
        let name = fileName("full")
        StubServer.enqueue(whole())

        guard case .failure(let error) = settle(try download(name)) else {
            return XCTFail("A download the disk has no room for must reject")
        }

        XCTAssertTrue(error.localizedDescription.contains("Not enough free storage"), error.localizedDescription)
        XCTAssertNil(size(name))
        XCTAssertNil(size(name, ".tmp"))
        XCTAssertNil(size(name, ".tmp.json"))
    }

    func testAContinuationThatWouldFillTheDiskKeepsThePartialFile() throws {
        let name = fileName("fuller")
        try leavePartial(name, cut: 100 * 1024)
        ResumableDownload.availableCapacity = { _ in 0 }
        StubServer.enqueue(rest(from: 100 * 1024))

        guard case .failure(let error) = settle(try download(name)) else {
            return XCTFail("A continuation the disk has no room for must reject")
        }

        XCTAssertTrue(error.localizedDescription.contains("Not enough free storage"), error.localizedDescription)
        XCTAssertEqual(size(name, ".tmp"), 100 * 1024)
        XCTAssertNotNil(size(name, ".tmp.json"))
    }

    func testNamesTheCacheReservesAreRejected() throws {
        for name in ["x.tmp", "x.tmp.json", "x.sha256", ".", ""] {
            XCTAssertThrowsError(try store.isCached(fileName: name), "\"\(name)\"")
            let promise = try store.downloadFile(url: "https://stub.test/models/x", fileName: name,
                                                 headersJson: "{}", sha256: "") { _ in }
            if case .success = settle(promise) {
                XCTFail("\"\(name)\" must be rejected")
            }
        }
        XCTAssertEqual(StubServer.requests.count, 0)
    }

    func testAContinuationShortOfTheWholeFileIsNotInstalled() throws {
        let name = fileName("short")
        try leavePartial(name, cut: 100 * 1024)
        // A 206 sent chunked (no Content-Length to check) that ends 50 KiB in
        StubServer.enqueue(StubAnswer(status: 206, headers: [
            "Content-Range": "bytes \(100 * 1024)-\(payload.count - 1)/\(payload.count)",
            "ETag": "\"v1\"",
        ], body: payload.subdata(in: (100 * 1024)..<(150 * 1024))))

        guard case .failure(let error) = settle(try download(name)) else {
            return XCTFail("A continuation short of the whole file must reject")
        }

        XCTAssertTrue(error.localizedDescription.contains("Incomplete download: got \(150 * 1024) of \(payload.count) bytes"),
                      error.localizedDescription)
        XCTAssertNil(size(name))
        // What it got stays for the next call, which continues from there
        XCTAssertEqual(size(name, ".tmp"), 150 * 1024)
        XCTAssertNotNil(size(name, ".tmp.json"))
        StubServer.enqueue(rest(from: 150 * 1024))

        let path = try resolved(try download(name))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(StubServer.requests.last?.value(forHTTPHeaderField: "Range"), "bytes=\(150 * 1024)-")
    }

    // MARK: - Two downloads of one file

    func testTwoDownloadsOfTheSameFileRunOneAfterTheOther() throws {
        let name = fileName("twice")
        let resume = DispatchSemaphore(value: 0)
        StubServer.enqueue(whole(pauseAfter: 100 * 1024, resume: resume))

        let first = try download(name)
        waitUntil("the first download writes its partial file") { (size(name, ".tmp") ?? 0) >= 100 * 1024 }
        let second = try download(name)
        Thread.sleep(forTimeInterval: 0.5)
        XCTAssertEqual(StubServer.requests.count, 1, "The second call waits for the first instead of downloading")
        resume.signal()

        let path1 = try resolved(first)
        let path2 = try resolved(second)
        XCTAssertEqual(path1, path2)
        XCTAssertEqual(FileManager.default.contents(atPath: path1), payload)
        // The second found the file in the cache
        XCTAssertEqual(StubServer.requests.count, 1)
    }

    func testACallThatWaitedContinuesWhatAFailedDownloadLeft() throws {
        let name = fileName("again")
        let resume = DispatchSemaphore(value: 0)
        StubServer.enqueue(whole(pauseAfter: 100 * 1024, resume: resume, dropAfter: 100 * 1024))
        StubServer.enqueue(rest(from: 100 * 1024))

        let first = try download(name)
        waitUntil("the first download writes its partial file") { (size(name, ".tmp") ?? 0) >= 100 * 1024 }
        let second = try download(name)
        Thread.sleep(forTimeInterval: 0.5)
        XCTAssertEqual(StubServer.requests.count, 1)
        resume.signal()

        if case .success = settle(first) {
            XCTFail("The dropped download must reject")
        }
        let path = try resolved(second)
        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(StubServer.requests.last?.value(forHTTPHeaderField: "Range"), "bytes=\(100 * 1024)-")
    }

    func testDeleteFileLeavesThePartialFileOfARunningDownload() throws {
        let name = fileName("writing")
        let resume = DispatchSemaphore(value: 0)
        StubServer.enqueue(whole(pauseAfter: 100 * 1024, resume: resume))

        let running = try download(name)
        waitUntil("the download writes its partial file") { (size(name, ".tmp") ?? 0) >= 100 * 1024 }
        try store.deleteFile(fileName: name)

        XCTAssertEqual(size(name, ".tmp"), 100 * 1024)
        XCTAssertNotNil(size(name, ".tmp.json"))
        resume.signal()
        let path = try resolved(running)
        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
    }

    func testADownloadOfAnotherFileDoesNotWait() throws {
        let slow = fileName("slow")
        let other = fileName("other")
        let resume = DispatchSemaphore(value: 0)
        StubServer.enqueue(whole(pauseAfter: 100 * 1024, resume: resume))

        let first = try download(slow)
        waitUntil("the slow download writes its partial file") { (size(slow, ".tmp") ?? 0) >= 100 * 1024 }
        let waiting = try download(slow)
        StubServer.enqueue(whole())

        let path = try resolved(try download(other), within: 5)

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertNil(size(slow), "The slow download is still running")
        resume.signal()
        XCTAssertEqual(try resolved(first), try resolved(waiting))
        XCTAssertEqual(StubServer.requests.count, 2)
    }

    // MARK: - sha256

    func testASha256MismatchLeavesNothingBehind() throws {
        let name = fileName("bad")
        StubServer.enqueue(whole())
        let wrong = String(repeating: "0", count: 64)

        guard case .failure(let error) = settle(try download(name, sha256: wrong)) else {
            return XCTFail("A sha256 mismatch must reject")
        }

        XCTAssertTrue(error.localizedDescription.contains("sha256 mismatch: expected \(wrong), got \(sha256(payload))"),
                      error.localizedDescription)
        XCTAssertNil(size(name))
        XCTAssertNil(size(name, ".tmp"))
        XCTAssertNil(size(name, ".tmp.json"))
        XCTAssertFalse(try store.isCached(fileName: name))
    }

    func testAContinuedDownloadIsHashedFromItsFirstByte() throws {
        let name = fileName("hashed")
        try leavePartial(name, cut: 100 * 1024, sha256: sha256(payload))
        StubServer.enqueue(rest(from: 100 * 1024))

        let path = try resolved(try download(name, sha256: sha256(payload)))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
    }

    func testAContinuationThatStartsOverIsHashedFromItsFirstByte() throws {
        let name = fileName("rehash")
        try leavePartial(name, cut: 100 * 1024, sha256: sha256(payload))
        // The part on disk was hashed before the request; the server ignores the range
        StubServer.enqueue(whole())

        let path = try resolved(try download(name, sha256: sha256(payload)))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
    }

    // MARK: - A cached file and a sha256

    func testACachedFileIsHashedOnceAndTheResultKept() throws {
        let name = fileName("cachedsha")
        try write(name, "", payload)

        XCTAssertEqual(try resolved(try download(name, sha256: sha256(payload))), path(name))

        let kept = try XCTUnwrap(json(name, ".sha256"))
        XCTAssertEqual(kept["sha256"] as? String, sha256(payload))
        XCTAssertEqual((kept["size"] as? NSNumber)?.intValue, payload.count)
        // The next call trusts the kept hash: it doesn't hash the file and write it again
        try age(name, ".sha256", daysAgo: 1)
        let before = modified(name, ".sha256")
        XCTAssertEqual(try resolved(try download(name, sha256: sha256(payload))), path(name))
        XCTAssertEqual(modified(name, ".sha256"), before)
        XCTAssertEqual(StubServer.requests.count, 0)
        // The kept hash is not a cached model of its own
        XCTAssertEqual(try store.listCachedFiles().map(\.fileName).filter { $0.hasPrefix(name) }, [name])
    }

    func testACachedFileOfAnotherRevisionIsDownloadedAgain() throws {
        let name = fileName("revised")
        try write(name, "", Data(repeating: 1, count: 128))
        // The engine would go on using the old revision's weights from these
        for cache in engineCaches(name) { try write(cache, "", payload) }
        StubServer.enqueue(whole())

        let path = try resolved(try download(name, sha256: sha256(payload)))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(StubServer.requests.count, 1)
        XCTAssertEqual(json(name, ".sha256")?["sha256"] as? String, sha256(payload))
        XCTAssertEqual(files(startingWith: name), [name, name + ".sha256"])
    }

    func testADownloadedFileIsNotHashedAgainOnTheNextCall() throws {
        let name = fileName("fresh")
        StubServer.enqueue(whole())
        _ = try resolved(try download(name, sha256: sha256(payload)))
        XCTAssertEqual(json(name, ".sha256")?["sha256"] as? String, sha256(payload))
        try age(name, ".sha256", daysAgo: 1)
        let before = modified(name, ".sha256")

        let path = try resolved(try download(name, sha256: sha256(payload)))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(modified(name, ".sha256"), before)
        XCTAssertEqual(StubServer.requests.count, 1)
    }

    func testAKeptHashDoesNotVouchForAFileChangedSince() throws {
        let name = fileName("rewritten")
        StubServer.enqueue(whole())
        let first = try resolved(try download(name, sha256: sha256(payload)))
        // Something outside the store rewrites the file
        try Data(repeating: 2, count: 256).write(to: URL(fileURLWithPath: first))
        StubServer.enqueue(whole())

        let path = try resolved(try download(name, sha256: sha256(payload)))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(StubServer.requests.count, 2)
    }

    func testAFileInstalledWithoutASha256DropsTheKeptHash() throws {
        let name = fileName("plain")
        // The hash kept for a file that was deleted outside the store
        try write(name, ".sha256", Data(#"{"sha256":"\#(String(repeating: "a", count: 64))","size":1,"modified":1}"#.utf8))
        StubServer.enqueue(whole())

        let path = try resolved(try download(name))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertNil(size(name, ".sha256"))
    }

    func testDeleteFileRemovesTheKeptHash() throws {
        let name = fileName("hashkept")
        StubServer.enqueue(whole())
        _ = try resolved(try download(name, sha256: sha256(payload)))
        XCTAssertNotNil(size(name, ".sha256"))

        try store.deleteFile(fileName: name)

        XCTAssertNil(size(name))
        XCTAssertNil(size(name, ".sha256"))
    }

    // MARK: - The engine's caches of a model

    /// What LiteRT-LM names its caches of a model, by backend and by part.
    private func engineCaches(_ name: String) -> [String] {
        let id = "_1786038878_2588147712"
        return [
            name + id + ".xnnpack_cache",
            name + id + ".static_audio_encoder.xnnpack_cache",
            name + id + "_mldrift_weight_cache.bin",
            name + id + ".mtp_drafter_mldrift_program_cache.bin",
            name + ".vision_encoder" + id + "_mldrift_weight_cache.bin",
        ]
    }

    func testTheEnginesCachesAreNoModelsAndGoWithTheirs() throws {
        let name = fileName("cached"), other = name + "_v2.litertlm"
        for file in [name, other] + engineCaches(name) + engineCaches(other) { try write(file, "", payload) }
        XCTAssertEqual(Set(try store.listCachedFiles().map(\.fileName).filter { $0.hasPrefix(name) }), [name, other])

        try store.deleteFile(fileName: name)

        XCTAssertEqual(files(startingWith: name), Set([other] + engineCaches(other)))
    }

    /// The app bundle, on a device: the engine refuses a cache folder it can't write to.
    func testAModelInAReadOnlyFolderIsCachedInTheStore() throws {
        let bundle = NSTemporaryDirectory() + "bundle-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: bundle, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: bundle) }
        XCTAssertEqual(HybridModelStore.engineCacheDirectory(of: bundle + "/model.litertlm"), bundle)

        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: bundle)
        XCTAssertEqual(HybridModelStore.engineCacheDirectory(of: bundle + "/model.litertlm"), folder)
        XCTAssertTrue(FileManager.default.isWritableFile(atPath: folder))
    }

    // MARK: - Credentials

    func testARedirectTakesTheAuthorizationToTheSameServerOnly() throws {
        var request = URLRequest(url: URL(string: "https://stub.test/gated/model.litertlm")!)
        request.setValue("Bearer token", forHTTPHeaderField: "Authorization")
        let session = URLSession(configuration: .ephemeral)
        let task = session.dataTask(with: request) // never started: only its request counts
        let download = ResumableDownload(url: request.url!, headers: [:], tempPath: "", recordPath: "", expectedSha256: "") { _ in }
        func authorization(at location: String) -> String? {
            var followed: URLRequest?
            // As URLSession hands it over: without the Authorization
            download.urlSession(session, task: task, willPerformHTTPRedirection: HTTPURLResponse(),
                                newRequest: URLRequest(url: URL(string: location)!)) { followed = $0 }
            return followed?.value(forHTTPHeaderField: "Authorization")
        }
        XCTAssertEqual(authorization(at: "https://stub.test/renamed/model.litertlm"), "Bearer token")
        XCTAssertNil(authorization(at: "https://cdn.test/model.litertlm"))
        XCTAssertNil(authorization(at: "https://stub.test:8443/model.litertlm"))
        session.invalidateAndCancel()
    }

    func testAFailedDownloadDoesNotRepeatItsSignature() throws {
        let name = fileName("signed")
        StubServer.enqueue(whole(dropAfter: 0))
        guard case .failure(let error) = settle(try download(name, query: "?X-Signature=secret")) else {
            return XCTFail("A dropped download must reject")
        }
        XCTAssertFalse(String(describing: error).contains("secret"), "\(error)")
    }

    // MARK: - Partial downloads nothing has written to for a week

    private func age(_ name: String, _ suffix: String, daysAgo: Double) throws {
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -daysAgo * 86_400)],
                                              ofItemAtPath: path(name, suffix))
    }

    /// A file in the models dir, last written `daysAgo` days ago.
    private func place(_ name: String, _ suffix: String, daysAgo: Double) throws {
        try FileManager.default.createDirectory(atPath: (path(name) as NSString).deletingLastPathComponent,
                                                withIntermediateDirectories: true)
        XCTAssertTrue(FileManager.default.createFile(atPath: path(name, suffix), contents: Data(repeating: 7, count: 64)))
        try age(name, suffix, daysAgo: daysAgo)
    }

    func testPartialDownloadsNotWrittenForAWeekGoWhenAnotherDownloadStarts() throws {
        let old = fileName("old"), lone = fileName("lone"), record = fileName("record")
        let recent = fileName("recent"), model = fileName("model"), other = fileName("other")
        try place(old, ".tmp", daysAgo: 8)
        try place(old, ".tmp.json", daysAgo: 8)
        try place(lone, ".tmp", daysAgo: 8)
        try place(record, ".tmp.json", daysAgo: 8)
        // A pair is as old as its newer file: the record is written once, the
        // .tmp with every chunk
        try place(recent, ".tmp", daysAgo: 6)
        try place(recent, ".tmp.json", daysAgo: 8)
        // A model is never a partial download, however old
        try place(model, "", daysAgo: 30)
        StubServer.enqueue(whole())

        let path = try resolved(try download(other))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertNil(size(old, ".tmp"))
        XCTAssertNil(size(old, ".tmp.json"))
        XCTAssertNil(size(lone, ".tmp"))
        XCTAssertNil(size(record, ".tmp.json"))
        XCTAssertEqual(size(recent, ".tmp"), 64)
        XCTAssertEqual(size(recent, ".tmp.json"), 64)
        XCTAssertEqual(size(model), 64)
    }

    func testAWeekOldPartialDownloadOfTheFileItselfIsContinued() throws {
        let name = fileName("aged")
        try leavePartial(name, cut: 100 * 1024)
        try age(name, ".tmp", daysAgo: 8)
        try age(name, ".tmp.json", daysAgo: 8)
        StubServer.enqueue(rest(from: 100 * 1024))

        let path = try resolved(try download(name, sha256: sha256(payload)))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(StubServer.requests.first?.value(forHTTPHeaderField: "Range"), "bytes=\(100 * 1024)-")
    }

    func testAWeekOldPartialDownloadWhoseContinuationFailsIsDiscarded() throws {
        let name = fileName("abandoned")
        try leavePartial(name, cut: 100 * 1024)
        try age(name, ".tmp", daysAgo: 8)
        try age(name, ".tmp.json", daysAgo: 8)
        StubServer.enqueue(StubAnswer(status: 503))

        guard case .failure(let error) = settle(try download(name)) else {
            return XCTFail("A 503 must reject")
        }

        XCTAssertTrue(error.localizedDescription.contains("503"), error.localizedDescription)
        XCTAssertNil(size(name, ".tmp"))
        XCTAssertNil(size(name, ".tmp.json"))
    }

    func testAWeekOldPartialDownloadThatIsDownloadingStays() throws {
        let held = fileName("held")
        let other = fileName("other")
        try leavePartial(held, cut: 100 * 1024)
        try age(held, ".tmp", daysAgo: 8)
        try age(held, ".tmp.json", daysAgo: 8)
        // Its download continues it, but the server holds the answer back: the
        // download is running while its partial file is a week old
        let answer = DispatchSemaphore(value: 0)
        var slowRest = rest(from: 100 * 1024)
        slowRest.answerAfter = answer
        StubServer.enqueue(slowRest)
        let running = try download(held)
        waitUntil("the continuation reaches the server") { StubServer.requests.count == 1 }
        StubServer.enqueue(whole())

        let path = try resolved(try download(other))

        XCTAssertEqual(FileManager.default.contents(atPath: path), payload)
        XCTAssertEqual(size(held, ".tmp"), 100 * 1024)
        XCTAssertNotNil(size(held, ".tmp.json"))
        answer.signal()
        // The partial file was still there to continue: the whole file, not just its rest
        XCTAssertEqual(FileManager.default.contents(atPath: try resolved(running)), payload)
    }

    // MARK: - A new download takes a 200 only

    /// The download rejects with `HTTP 206` and leaves nothing in the models dir.
    private func assertRejectedWith206(_ name: String, file: StaticString = #filePath, line: UInt = #line) throws {
        guard case .failure(let error) = settle(try download(name)) else {
            return XCTFail("A 206 to a request without a Range must reject", file: file, line: line)
        }
        XCTAssertTrue(error.localizedDescription.contains("HTTP 206"), "\(error as NSError)", file: file, line: line)
        XCTAssertNil(StubServer.requests.last?.value(forHTTPHeaderField: "Range"), file: file, line: line)
        XCTAssertNil(size(name), file: file, line: line)
        XCTAssertNil(size(name, ".tmp"), file: file, line: line)
        XCTAssertNil(size(name, ".tmp.json"), file: file, line: line)
    }

    func testA206ToARequestWithoutARangeIsRejected() throws {
        let name = fileName("unasked")
        StubServer.enqueue(rest(from: 0))

        try assertRejectedWith206(name)
        XCTAssertEqual(StubServer.requests.count, 1)
    }

    func testA206WithoutAContentRangeIsRejected() throws {
        // What https://httpbin.org/status/206 answers: no Content-Range, no body
        let name = fileName("bare206")
        StubServer.enqueue(StubAnswer(status: 206, headers: ["Content-Length": "0"]))

        try assertRejectedWith206(name)
        XCTAssertEqual(StubServer.requests.count, 1)
    }

    func testAStartOverThatGetsA206IsRejected() throws {
        let name = fileName("over206")
        try leavePartial(name, cut: 100 * 1024)
        StubServer.enqueue(StubAnswer(status: 416, headers: ["Content-Range": "bytes */\(payload.count)"]))
        StubServer.enqueue(rest(from: 0))

        try assertRejectedWith206(name)
        let requests = StubServer.requests
        XCTAssertEqual(requests.count, 2)
        XCTAssertNotNil(requests.first?.value(forHTTPHeaderField: "Range"))
    }
}

/// Where a callback on another thread leaves a promise's result.
private final class ResultBox {
    var result: Result<String, Error>?
}

/// The progress values a download reported, in order (they come from the session's queue).
private final class ProgressLog {
    private let lock = NSLock()
    private var recorded: [Double] = []

    func add(_ value: Double) {
        lock.lock()
        recorded.append(value)
        lock.unlock()
    }

    var values: [Double] {
        lock.lock()
        defer { lock.unlock() }
        return recorded
    }
}

/// One answer of the stub server.
private struct StubAnswer {
    var status = 200
    var headers: [String: String] = [:]
    var body = Data()
    /// After this many bytes of `body` the server waits for `resume` (a slow server).
    var pauseAfter: Int?
    var resume: DispatchSemaphore?
    /// After this many bytes of `body` the connection drops with a network error.
    var dropAfter: Int?
    /// The server waits for this before it answers at all (a server slow to answer).
    var answerAfter: DispatchSemaphore?
}

/// The stub server: answers each request with the next queued answer (599
/// when none is left) and keeps the requests.
private final class StubServer: URLProtocol {
    private static let lock = NSLock()
    private static var answers: [StubAnswer] = []
    private static var received: [URLRequest] = []

    static func reset() {
        lock.lock()
        defer { lock.unlock() }
        answers = []
        received = []
    }

    static func enqueue(_ answer: StubAnswer) {
        lock.lock()
        defer { lock.unlock() }
        answers.append(answer)
    }

    static func forgetRequests() {
        lock.lock()
        defer { lock.unlock() }
        received = []
    }

    static var requests: [URLRequest] {
        lock.lock()
        defer { lock.unlock() }
        return received
    }

    private var clientRunLoop: CFRunLoop!
    private var clientModes: [CFString] = []
    private var stopped = false

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        // The client expects its calls on this thread, in this run loop's mode
        clientRunLoop = CFRunLoopGetCurrent()
        clientModes = [CFRunLoopMode.defaultMode.rawValue]
        if let mode = CFRunLoopCopyCurrentMode(clientRunLoop), mode != CFRunLoopMode.defaultMode {
            clientModes.append(mode.rawValue)
        }
        Self.lock.lock()
        Self.received.append(request)
        let answer = Self.answers.isEmpty ? StubAnswer(status: 599) : Self.answers.removeFirst()
        Self.lock.unlock()
        NSLog("[StubServer] %@ Range=%@ -> %ld with %ld bytes%@", request.url?.lastPathComponent ?? "?",
              request.value(forHTTPHeaderField: "Range") ?? "-", answer.status, answer.body.count,
              answer.dropAfter.map { ", dropped after \($0)" } ?? "")
        // Sent from another thread, as from the network: a pause in it holds up nothing else
        DispatchQueue.global().async { self.send(answer) }
    }

    override func stopLoading() {
        stopped = true
    }

    private func onClientThread(_ block: @escaping () -> Void) {
        CFRunLoopPerformBlock(clientRunLoop, clientModes as CFArray) {
            if !self.stopped { block() }
        }
        CFRunLoopWakeUp(clientRunLoop)
    }

    private func send(_ answer: StubAnswer) {
        answer.answerAfter?.wait()
        let response = HTTPURLResponse(url: request.url!, statusCode: answer.status, httpVersion: "HTTP/1.1",
                                       headerFields: answer.headers)!
        onClientThread { self.client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed) }
        let end = min(answer.dropAfter ?? answer.body.count, answer.body.count)
        let pause = min(answer.pauseAfter ?? end, end)
        sendBody(answer.body, from: 0, to: pause)
        if answer.pauseAfter != nil {
            answer.resume?.wait()
        }
        sendBody(answer.body, from: pause, to: end)
        if answer.dropAfter != nil {
            // With the whole URL in it, as the network's errors have it
            let error = URLError(.networkConnectionLost, userInfo: [NSURLErrorFailingURLStringErrorKey: request.url!.absoluteString])
            onClientThread { self.client?.urlProtocol(self, didFailWithError: error) }
        } else {
            onClientThread { self.client?.urlProtocolDidFinishLoading(self) }
        }
    }

    private func sendBody(_ body: Data, from start: Int, to end: Int) {
        var at = start
        while at < end {
            let chunk = body.subdata(in: at..<min(end, at + 64 * 1024))
            onClientThread { self.client?.urlProtocol(self, didLoad: chunk) }
            at += chunk.count
        }
    }
}
