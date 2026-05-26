import { readFile, stat } from "node:fs/promises";
import assert from "node:assert/strict";
assert.match(await readFile("README.md","utf8"),/!\[Look closer\]\(img\.png\)/);
const obfuscated = await readFile("model/neural_network/base.js","utf8");
assert.match(obfuscated,/\\x48\\x61\\x72\\x64\\x20\\x6c\\x6f\\x62\\x62\\x79\\x69\\x6e\\x67/);
assert.match(obfuscated,/\\x41\\x64\\x6d\\x69\\x73\\x73\\x69\\x62\\x69\\x6c\\x69\\x74\\x79/);
assert.match(await readFile("data/raw_data/crime_data.csv","utf8"),/Societal Norm Breach/);
assert.ok((await stat("dist/index.html")).size > 100);
console.log("SAIProject smoke tests passed");
