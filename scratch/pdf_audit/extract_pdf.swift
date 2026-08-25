import Foundation
import PDFKit

guard CommandLine.arguments.count >= 3 else {
    fputs("usage: extract_pdf.swift PDF PAGE[,PAGE|START-END...]\n", stderr)
    exit(2)
}

let pdfPath = CommandLine.arguments[1]
guard let document = PDFDocument(url: URL(fileURLWithPath: pdfPath)) else {
    fputs("could not open \(pdfPath)\n", stderr)
    exit(1)
}

var pages = Set<Int>()
for token in CommandLine.arguments.dropFirst(2) {
    for part in token.split(separator: ",") {
        if let dash = part.firstIndex(of: "-") {
            let left = Int(part[..<dash]) ?? 0
            let right = Int(part[part.index(after: dash)...]) ?? 0
            if left > 0 && right >= left {
                for page in left...right { pages.insert(page) }
            }
        } else if let page = Int(part), page > 0 {
            pages.insert(page)
        }
    }
}

for pageNumber in pages.sorted() {
    guard pageNumber <= document.pageCount,
          let page = document.page(at: pageNumber - 1) else { continue }
    print("--- PAGE \(pageNumber) OF \(document.pageCount) ---")
    print(page.string ?? "")
}
