import AppKit
import Foundation
import PDFKit

guard CommandLine.arguments.count == 5,
      let pageNumber = Int(CommandLine.arguments[2]),
      let width = Int(CommandLine.arguments[3]) else {
    fputs("usage: render_pdf.swift PDF PAGE WIDTH OUTPUT.png\n", stderr)
    exit(2)
}

let input = CommandLine.arguments[1]
let output = CommandLine.arguments[4]
guard let document = PDFDocument(url: URL(fileURLWithPath: input)),
      pageNumber > 0,
      pageNumber <= document.pageCount,
      let page = document.page(at: pageNumber - 1) else {
    fputs("could not open requested PDF page\n", stderr)
    exit(1)
}

let bounds = page.bounds(for: .mediaBox)
let scale = CGFloat(width) / bounds.width
let height = Int((bounds.height * scale).rounded())
let colorSpace = CGColorSpaceCreateDeviceRGB()
guard let context = CGContext(
    data: nil,
    width: width,
    height: height,
    bitsPerComponent: 8,
    bytesPerRow: 0,
    space: colorSpace,
    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
) else {
    fputs("could not create bitmap context\n", stderr)
    exit(1)
}

context.setFillColor(NSColor.white.cgColor)
context.fill(CGRect(x: 0, y: 0, width: width, height: height))
context.scaleBy(x: scale, y: scale)
page.draw(with: .mediaBox, to: context)

guard let image = context.makeImage() else {
    fputs("could not create rendered image\n", stderr)
    exit(1)
}
let representation = NSBitmapImageRep(cgImage: image)
guard let data = representation.representation(using: .png, properties: [:]) else {
    fputs("could not encode PNG\n", stderr)
    exit(1)
}
try data.write(to: URL(fileURLWithPath: output), options: .atomic)
print("rendered page \(pageNumber) to \(output) at \(width)x\(height)")
