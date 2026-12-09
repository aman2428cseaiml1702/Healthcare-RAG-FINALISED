import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const runtime = process.env.CODEX_ARTIFACT_NODE_MODULES;
const requireArtifact = createRequire(join(runtime, "phase2.cjs"));
const { Workbook, SpreadsheetFile } = await import(
  pathToFileURL(requireArtifact.resolve("@oai/artifact-tool")).href
);
const directory = new URL("./phase2/", import.meta.url);
const tables = JSON.parse(await readFile(new URL("all_experimental_results.json", directory), "utf8"));
const workbook = Workbook.create();
for (const name of ["verified_model_comparison", "legacy_diagnostic_comparison", "language_wise_results",
                    "computational_efficiency", "leakage_analysis", "dataset_composition",
                    "dataset_statistics", "individual_predictions", "qualitative_error_examples"]) {
  const records = tables[name];
  if (!records?.length) continue;
  const sheet = workbook.worksheets.add(name);
  const columns = Object.keys(records[0]);
  const header = sheet.getRangeByIndexes(0, 0, 1, columns.length);
  const values = sheet.getRangeByIndexes(1, 0, records.length, columns.length);
  header.values = [columns];
  values.values = records.map(row => columns.map(column => row[column] ?? null));
  header.format.fill = "#22577A";
  header.format.font.color = "#FFFFFF";
  header.format.font.bold = true;
  header.format.columnWidth = 23;
  sheet.freezePanes.freezeRows(1);
}
const file = await SpreadsheetFile.exportXlsx(workbook);
await file.save(fileURLToPath(new URL("all_experimental_results.xlsx", directory)));


