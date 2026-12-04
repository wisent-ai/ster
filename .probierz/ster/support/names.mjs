// The product's names as its catalog record decides them, read from the
// wisent-names.json `stado product name sync` writes at the root of this
// checkout, so a rename reaches the journeys with no edit.
import { createRequire } from 'node:module';

const names = createRequire(import.meta.url)('../../../wisent-names.json');

/** The names of the product the journeys run. */
export const own = Object.freeze({ ...names.own });
