import { PresentationFile } from "@oai/artifact-tool";
import { mkdir, readFile, writeFile } from "node:fs/promises";

const pptxPath = process.argv[2] ?? "output/output.pptx";
const outDir = process.argv[3] ?? "scratch/pptx_renders";

await mkdir(outDir, { recursive: true });
await mkdir(`${outDir}/layouts`, { recursive: true });

const bytes = await readFile(pptxPath);
const presentation = await PresentationFile.importPptx(bytes);

for (let i = 0; i < presentation.slides.count; i += 1) {
  const slide = presentation.slides.getItem(i);
  const stem = `slide-${String(i + 1).padStart(2, "0")}`;
  const png = await slide.export({ format: "png", scale: 1 });
  await writeFile(`${outDir}/${stem}.png`, new Uint8Array(await png.arrayBuffer()));
  const layout = await slide.export({ format: "layout" });
  await writeFile(`${outDir}/layouts/${stem}.layout.json`, new Uint8Array(await layout.arrayBuffer()));
}

const inspection = await presentation.inspect({
  kind: "deck,slide,textbox,shape,table,chart,image,notes",
  include: "name,title,text,bbox,bboxUnit,chartType,rows,cols,alt",
  maxChars: 200000,
});
await writeFile(`${outDir}/inspection.ndjson`, `${inspection.ndjson}\n`, "utf8");

console.log(`Rendered ${presentation.slides.count} saved-PPTX slides to ${outDir}`);

