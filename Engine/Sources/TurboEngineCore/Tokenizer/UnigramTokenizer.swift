import Foundation

/// A SentencePiece Unigram tokenizer read from Hugging Face's `tokenizer.json`, as `tokenizers` encodes with it: the
/// kind umT5 uses (Wan's text encoder). Added tokens are cut out of the raw text first; each stretch between them is
/// normalized (umT5's only normalizer: runs of two or more spaces made one), pre-tokenized by `Metaspace` (spaces
/// become "▁", a "▁" is put in front when the stretch does not start with one, then the text splits before every
/// "▁"), and each piece is segmented by the Viterbi path over the vocabulary's log-probabilities: pieces matched by
/// their exact UTF-8 bytes, a character no piece starts with scored as unknown (the lowest score minus 10), runs of
/// unknowns fused into one. Ties go to the path `tokenizers`' lattice keeps (the first predecessor found, pieces
/// tried shortest first). The post-processor's `</s>` is appended by `encode(_:addSpecialTokens:)`.
public final class UnigramTokenizer {
    public enum TokenizerError: LocalizedError {
        case unreadable(URL)
        case unsupported(String)

        public var errorDescription: String? {
            switch self {
            case .unreadable(let url): "Could not read the tokenizer at \(url.path)."
            case .unsupported(let what): "The tokenizer uses \(what), which Turbo MLX does not implement."
            }
        }
    }

    private typealias Key = [UInt8]

    /// Piece (UTF-8 bytes) → id; a piece listed twice keeps its last id, as `token_to_ids` is built.
    private let ids: [Key: Int]
    private let scores: [Double]
    /// The longest piece, in bytes: the lattice looks no further ahead.
    private let longestPiece: Int
    private let unkID: Int
    private let unknownScore: Double
    /// Added tokens (`<pad>`, `</s>`, `<extra_id_0>`, …): matched in the raw text, longest first.
    private let addedTokens: [(bytes: Key, id: Int)]
    /// The id the post-processor appends (`</s>`), if any.
    public let endOfSequenceID: Int?
    private let collapsesSpaces: Bool

    private static let metaspace: Key = Array("▁".utf8)
    static let unknownPenalty = 10.0

    public convenience init(folder: URL) throws {
        try self.init(file: folder.appending(path: "tokenizer.json"))
    }

    public init(file: URL) throws {
        guard let data = try? Data(contentsOf: file),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = json["model"] as? [String: Any]
        else { throw TokenizerError.unreadable(file) }
        guard model["type"] as? String == "Unigram" else { throw TokenizerError.unsupported("a \(model["type"] ?? "?") model") }
        if model["byte_fallback"] as? Bool == true { throw TokenizerError.unsupported("byte fallback") }
        guard let vocab = model["vocab"] as? [[Any]] else { throw TokenizerError.unreadable(file) }

        var ids: [Key: Int] = [:]
        var scores: [Double] = []
        ids.reserveCapacity(vocab.count)
        scores.reserveCapacity(vocab.count)
        var longest = 1
        for (id, entry) in vocab.enumerated() {
            guard entry.count == 2, let piece = entry[0] as? String, let score = (entry[1] as? NSNumber)?.doubleValue
            else { throw TokenizerError.unreadable(file) }
            let key = Array(piece.utf8)
            ids[key] = id
            scores.append(score)
            longest = max(longest, key.count)
        }
        self.ids = ids
        self.scores = scores
        longestPiece = longest
        unkID = model["unk_id"] as? Int ?? 0
        unknownScore = (scores.min() ?? 0) - Self.unknownPenalty

        addedTokens = ((json["added_tokens"] as? [[String: Any]]) ?? [])
            .compactMap { token -> (Key, Int)? in
                guard let content = token["content"] as? String, let id = token["id"] as? Int, !content.isEmpty else { return nil }
                return (Array(content.utf8), id)
            }
            .sorted { $0.0.count > $1.0.count }

        // The normalizer: umT5's is a single `Replace` of " {2,}" by " " (inside a `Sequence`); nothing else is
        // implemented, so any other is refused rather than ignored.
        var collapses = false
        if let normalizer = json["normalizer"] as? [String: Any] {
            let steps = normalizer["type"] as? String == "Sequence" ? (normalizer["normalizers"] as? [[String: Any]] ?? []) : [normalizer]
            for step in steps {
                guard step["type"] as? String == "Replace",
                      (step["pattern"] as? [String: Any])?["Regex"] as? String == " {2,}",
                      step["content"] as? String == " "
                else { throw TokenizerError.unsupported("the normalizer \(step["type"] ?? "?")") }
                collapses = true
            }
        }
        collapsesSpaces = collapses
        if let pre = json["pre_tokenizer"] as? [String: Any] {
            guard pre["type"] as? String == "Metaspace", pre["replacement"] as? String == "▁",
                  (pre["prepend_scheme"] as? String ?? "always") == "always", pre["split"] as? Bool ?? true
            else { throw TokenizerError.unsupported("the pre-tokenizer \(pre["type"] ?? "?")") }
        }
        // `TemplateProcessing` with `$A </s>`: the end-of-sequence token after the text.
        var eos: Int?
        if let post = json["post_processor"] as? [String: Any],
           let special = post["special_tokens"] as? [String: Any],
           let entry = special["</s>"] as? [String: Any], let list = entry["ids"] as? [Int] {
            eos = list.first
        }
        endOfSequenceID = eos
    }

    /// The ids of `text`, with `</s>` after them when `addSpecialTokens`; at most `maxLength` ids in all (the text cut
    /// to leave room for `</s>`, as `truncation=True` does).
    public func encode(_ text: String, addSpecialTokens: Bool = true, maxLength: Int? = nil) -> [Int] {
        var result: [Int] = []
        for segment in splitAddedTokens(Array(text.utf8)) {
            switch segment {
            case .added(let id): result.append(id)
            case .text(let bytes): result += encodeStretch(bytes)
            }
        }
        let eos = addSpecialTokens ? endOfSequenceID : nil
        if let maxLength {
            result = Array(result.prefix(max(0, maxLength - (eos == nil ? 0 : 1))))
        }
        if let eos { result.append(eos) }
        return result
    }

    private enum Segment {
        case added(Int)
        case text(Key)
    }

    /// The text cut at every added token (the longest that matches at a position wins).
    private func splitAddedTokens(_ bytes: Key) -> [Segment] {
        guard !addedTokens.isEmpty else { return [.text(bytes)] }
        var segments: [Segment] = []
        var pending: Key = []
        var index = 0
        outer: while index < bytes.count {
            for (token, id) in addedTokens where token.count <= bytes.count - index && token.first == bytes[index] {
                if bytes[index ..< index + token.count].elementsEqual(token) {
                    if !pending.isEmpty { segments.append(.text(pending)); pending = [] }
                    segments.append(.added(id))
                    index += token.count
                    continue outer
                }
            }
            pending.append(bytes[index])
            index += 1
        }
        if !pending.isEmpty { segments.append(.text(pending)) }
        return segments
    }

    /// Normalizer, `Metaspace`, then the Viterbi segmentation of each piece.
    private func encodeStretch(_ bytes: Key) -> [Int] {
        var text: Key = []
        text.reserveCapacity(bytes.count + 3)
        var previousSpace = false
        for byte in bytes {
            if byte == 0x20 {
                if collapsesSpaces, previousSpace { continue }
                previousSpace = true
                text += Self.metaspace
            } else {
                previousSpace = false
                text.append(byte)
            }
        }
        if !text.starts(with: Self.metaspace) { text = Self.metaspace + text }
        // `split(replacement, MergedWithNext)`: a new piece starts at every "▁" but the first byte.
        var pieces: [ArraySlice<UInt8>] = []
        var start = 0
        var index = Self.metaspace.count
        while index < text.count {
            if text[index] == Self.metaspace[0], index + 2 < text.count,
               text[index + 1] == Self.metaspace[1], text[index + 2] == Self.metaspace[2] {
                pieces.append(text[start ..< index])
                start = index
                index += Self.metaspace.count
            } else {
                index += 1
            }
        }
        pieces.append(text[start ..< text.count])
        return pieces.flatMap { segment(Array($0)) }
    }

    /// The length in bytes of the UTF-8 character that starts with `lead`.
    private static func characterLength(_ lead: UInt8) -> Int {
        switch lead {
        case 0xF0...: 4
        case 0xE0...: 3
        case 0xC0...: 2
        default: 1
        }
    }

    /// The best-scoring segmentation of one piece (the lattice's Viterbi path), unknowns fused.
    private func segment(_ piece: Key) -> [Int] {
        let length = piece.count
        guard length > 0 else { return [] }
        // best[p]: the best score of a path covering bytes 0..<p, and the node that ends it.
        var best = [Double](repeating: -.infinity, count: length + 1)
        var reached = [Bool](repeating: false, count: length + 1)
        var back = [(start: Int, id: Int)](repeating: (0, 0), count: length + 1)
        best[0] = 0
        reached[0] = true
        func consider(begin: Int, end: Int, id: Int, score: Double) {
            let total = best[begin] + score
            // Strictly better only: the first node found keeps a tie, as the lattice keeps it.
            if !reached[end] || total > best[end] {
                best[end] = total
                reached[end] = true
                back[end] = (begin, id)
            }
        }
        var begin = 0
        while begin < length {
            let characterLength = min(Self.characterLength(piece[begin]), length - begin)
            if reached[begin] {
                var hasSingleCharacter = false
                var end = begin + 1
                while end <= min(length, begin + longestPiece) {
                    if let id = ids[Array(piece[begin ..< end])] {
                        consider(begin: begin, end: end, id: id, score: scores[id])
                        if end - begin == characterLength { hasSingleCharacter = true }
                    }
                    end += 1
                }
                if !hasSingleCharacter {
                    consider(begin: begin, end: begin + characterLength, id: unkID, score: unknownScore)
                }
            }
            begin += characterLength
        }


        var path: [Int] = []
        var position = length
        while position > 0 {
            let node = back[position]
            path.append(node.id)
            position = node.start
        }
        path.reverse()
        // `fuse_unk`: consecutive unknowns become one.
        var fused: [Int] = []
        for id in path where !(id == unkID && fused.last == unkID) { fused.append(id) }
        return fused
    }
}
