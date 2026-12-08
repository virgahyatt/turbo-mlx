import Foundation

/// CLIP's tokenizer, read from the `vocab.json` and `merges.txt` a diffusers checkpoint ships in
/// `tokenizer/` and `tokenizer_2/`, as `tokenizers`' CLIP tokenizer runs it: the text NFC-normalized,
/// runs of whitespace made one space and lower-cased; split by CLIP's pattern (only the matches
/// kept); each piece's UTF-8 bytes in GPT-2's alphabet, its last symbol carrying `</w>`; then pairs
/// merged by rank, the lowest first.
public final class CLIPTokenizer {
    public enum TokenizerError: LocalizedError {
        case unreadable(URL)

        public var errorDescription: String? {
            switch self {
            case .unreadable(let url): "Could not read CLIP's tokenizer at \(url.path)."
            }
        }
    }

    public static let maxLength = 77
    public static let bosID = 49406
    public static let eosID = 49407

    private struct Pair: Hashable {
        let left: String
        let right: String
    }

    private let vocab: [String: Int]
    private let ranks: [Pair: Int]
    /// The id that fills a sequence up to 77: `<|endoftext|>` for the first SDXL tokenizer, "!" (0)
    /// for the second.
    public let padID: Int
    private let byteSymbols: [String]
    private let pattern: NSRegularExpression
    /// Added tokens matched in the raw text, the longest first.
    private var rawAdded: [(String, Int)] = []
    private var cache: [String: [Int]] = [:]

    public init(folder: URL) throws {
        let vocabURL = folder.appending(path: "vocab.json")
        let mergesURL = folder.appending(path: "merges.txt")
        guard let vocabData = try? Data(contentsOf: vocabURL),
              let vocab = try? JSONSerialization.jsonObject(with: vocabData) as? [String: Int]
        else { throw TokenizerError.unreadable(vocabURL) }
        guard let mergesText = try? String(contentsOf: mergesURL, encoding: .utf8) else { throw TokenizerError.unreadable(mergesURL) }
        self.vocab = vocab
        var ranks: [Pair: Int] = [:]
        var rank = 0
        for line in mergesText.components(separatedBy: .newlines) where !line.isEmpty {
            if line.hasPrefix("#version") { continue }
            let parts = line.split(separator: " ")
            guard parts.count == 2 else { continue }
            let pair = Pair(left: String(parts[0]), right: String(parts[1]))
            if ranks[pair] == nil { ranks[pair] = rank }
            rank += 1
        }
        self.ranks = ranks

        // The pad token the tokenizer's config names ("!" or `<|endoftext|>`).
        var pad = Self.eosID
        var rawAdded: [(String, Int)] = []
        let configURL = folder.appending(path: "tokenizer_config.json")
        if let data = try? Data(contentsOf: configURL),
           let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            let token = (config["pad_token"] as? String) ?? ((config["pad_token"] as? [String: Any])?["content"] as? String)
            if let token, let id = vocab[token] { pad = id }
            // Added tokens matched in the raw text ("normalized": false): the second SDXL
            // tokenizer's "!" (0), so every "!" a prompt holds is that token, not BPE's.
            for (id, entry) in (config["added_tokens_decoder"] as? [String: [String: Any]]) ?? [:] {
                guard entry["normalized"] as? Bool == false, let content = entry["content"] as? String, let id = Int(id) else { continue }
                rawAdded.append((content, id))
            }
            rawAdded.sort { $0.0.count > $1.0.count }
        }
        padID = pad
        byteSymbols = Self.gpt2Alphabet()
        pattern = try NSRegularExpression(
            pattern: #"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"#
        )
        self.rawAdded = rawAdded
    }

    /// The text's tokens, without BOS, EOS or padding: the raw added tokens cut out first, each
    /// stretch between them tokenized on its own.
    public func tokens(_ text: String) -> [Int] {
        guard !rawAdded.isEmpty else { return normalizedTokens(text) }
        var ids: [Int] = []
        var rest = Substring(text)
        while !rest.isEmpty {
            let next = rawAdded.compactMap { token, id in rest.range(of: token).map { ($0, id) } }
                .min { $0.0.lowerBound < $1.0.lowerBound }
            guard let (range, id) = next else { break }
            ids += normalizedTokens(String(rest[..<range.lowerBound]))
            ids.append(id)
            rest = rest[range.upperBound...]
        }
        return ids + normalizedTokens(String(rest))
    }

    private func normalizedTokens(_ text: String) -> [Int] {
        var normalized = text.precomposedStringWithCanonicalMapping
        normalized = normalized.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
        normalized = normalized.lowercased()
        let ns = normalized as NSString
        var ids: [Int] = []
        for match in pattern.matches(in: normalized, range: NSRange(location: 0, length: ns.length)) {
            let piece = ns.substring(with: match.range)
            // The special tokens written in the text are those tokens.
            if piece == "<|startoftext|>" { ids.append(Self.bosID); continue }
            if piece == "<|endoftext|>" { ids.append(Self.eosID); continue }
            if let cached = cache[piece] { ids += cached; continue }
            let encoded = bpe(piece)
            cache[piece] = encoded
            ids += encoded
        }
        return ids
    }

    /// One window as the encoders read it: BOS, at most 75 tokens, EOS, then padding to 77.
    public func window(_ tokens: some Collection<Int>) -> [Int] {
        var ids = [Self.bosID] + tokens.prefix(Self.maxLength - 2) + [Self.eosID]
        ids += Array(repeating: padID, count: Self.maxLength - ids.count)
        return ids
    }

    /// The prompt as diffusers' SDXL pipeline tokenizes it: one window, longer prompts truncated.
    public func encode(_ text: String) -> [Int] {
        window(tokens(text))
    }

    /// The prompt in windows of 75 tokens each (at least one), as A1111 and ComfyUI read prompts
    /// longer than CLIP's 77 positions.
    public func windows(_ text: String) -> [[Int]] {
        let ids = tokens(text)
        let size = Self.maxLength - 2
        guard ids.count > size else { return [window(ids)] }
        return stride(from: 0, to: ids.count, by: size).map { window(ids[$0 ..< min($0 + size, ids.count)]) }
    }

    private func bpe(_ piece: String) -> [Int] {
        var symbols = Array(piece.utf8).map { byteSymbols[Int($0)] }
        guard !symbols.isEmpty else { return [] }
        symbols[symbols.count - 1] += "</w>"
        while symbols.count > 1 {
            var best: (rank: Int, index: Int)?
            for i in 0 ..< symbols.count - 1 {
                if let rank = ranks[Pair(left: symbols[i], right: symbols[i + 1])], rank < (best?.rank ?? .max) {
                    best = (rank, i)
                }
            }
            guard let best else { break }
            let left = symbols[best.index], right = symbols[best.index + 1]
            // Every occurrence of the pair, left to right, as the reference merges a word.
            var merged: [String] = []
            var i = 0
            while i < symbols.count {
                if i < symbols.count - 1, symbols[i] == left, symbols[i + 1] == right {
                    merged.append(left + right)
                    i += 2
                } else {
                    merged.append(symbols[i])
                    i += 1
                }
            }
            symbols = merged
        }
        return symbols.map { vocab[$0] ?? Self.eosID }
    }

    /// GPT-2's printable stand-ins for the 256 byte values.
    private static func gpt2Alphabet() -> [String] {
        var printable = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255)
        var codes = printable
        var extra = 0
        for byte in 0 ..< 256 where !printable.contains(byte) {
            printable.append(byte)
            codes.append(256 + extra)
            extra += 1
        }
        var table = [String](repeating: "", count: 256)
        for (byte, code) in zip(printable, codes) { table[byte] = String(UnicodeScalar(UInt32(code))!) }
        return table
    }
}
