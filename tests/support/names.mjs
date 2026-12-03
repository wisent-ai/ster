

// The product's and its authority's names the tests spell, read from the
// checkout's names file when a test runs.
import { readFileSync as readNamesFile } from "node:fs";
const namesRecord = JSON.parse(readNamesFile(new URL("../../wisent-names.json", import.meta.url), "utf8"));
export const ID = namesRecord.own.id;
export const PROGRAM = namesRecord.own.program;
export const ENVIRONMENT_PREFIX = namesRecord.own.environment_prefix;
/** The variable naming the built binary a test runs: the prefix without its separator. */
export const BINARY_VARIABLE = ENVIRONMENT_PREFIX.slice(0, -1);
