import Foundation
import PDFKit

guard CommandLine.arguments.count >= 3 else {
    fputs("usage: search_pdf.swift PDF TERM [TERM...]\n", stderr)
    exit(2)
}

let path = CommandLine.arguments[1]
let terms = CommandLine.arguments.dropFirst(2).map { $0.lowercased() }
guard let document = PDFDocument(url: URL(fileURLWithPath: path)) else {
    fputs("could not open \(path)\n", stderr)
    exit(1)
}

for index in 0..<document.pageCount {
    let text = document.page(at: index)?.string ?? ""
    let folded = text.lowercased()
    if terms.contains(where: { folded.contains($0) }) {
        print("--- PAGE \(index + 1) OF \(document.pageCount) ---")
        print(text)
    }
}
