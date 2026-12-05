// Real test of the program's `pairs import --benchmark choices` through the built
// binary, on multiple-choice rows it writes under this run's directory in the
// shapes ARC (labels) and HellaSwag (an index held as text) publish.
//
// It imports both, reads each written pair set back, and checks that every
// row whose answer resolves became a pair with the correct choice as its
// positive and another choice of the same row as its negative, and that every
// other row is skipped by its row under its declared cause. Then it checks the refusals:
// row flags on another benchmark, choices without them, a missing
// --answer-form, label form without --labels, and a pointer without its
// leading slash, none of which may write a pair set. Every command, its exit
// status and output go to the run's report.json. The seed is this run's
// process id, so any incorrect choice of the row is accepted as a negative.
//
// Usage: <the binary variable>=.build/kompilator/debug/<program> node tests/pairs/merging/import-choices.mjs
import { BINARY_VARIABLE } from "../../support/names.mjs";
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { PROGRAM } from "../../support/names.mjs";

function required(name, why) {
  const value = process.env[name];
  assert.ok(value, `${name} is required: ${why}`);
  return value;
}
const binary = required(BINARY_VARIABLE, `the built ${PROGRAM} binary this test runs, e.g. .build/kompilator/debug/${PROGRAM}`);
// The status a program that succeeded exits with, measured on this machine
// from `true` rather than asked of whoever runs the test.
const successExit = spawnSync('true').status;
assert.ok(Number.isInteger(successExit), 'true did not exit with a status');
const repository = join(dirname(fileURLToPath(import.meta.url)), '../..', '..');
const seed = String(process.pid);
const root = join(repository, 'target', 'real-tests', 'pairs-import-choices', `${new Date().toISOString().replace(/[:.]/g, '-')}-${seed}`);
mkdirSync(root, { recursive: true });
// The binary runs under this run's own home, never the operator's.
const home = join(root, 'home');
mkdirSync(home);
const environment = { ...process.env, HOME: home, HF_HOME: join(home, 'huggingface') };
const git = args => spawnSync('git', ['--no-optional-locks', ...args], { cwd: repository, encoding: 'utf8' }).stdout.trim();
const report = { revision: git(['rev-parse', 'HEAD']), dirty: git(['status', '--porcelain']) !== '', binary, seed, commands: [], checks: [], verdict: 'failed' };

// The rows as the datasets publish them, then what each row must become: a
// pair whose positive is `answer`, or a skip at `row` under `cause`.
const arcRows = `{"question": "Which gas do plants take in?", "choices": {"text": ["They take in oxygen.", "They take in carbon dioxide.", "They take in helium."], "label": ["A", "B", "C"]}, "answerKey": "B"}
{"question": "What melts ice?", "choices": {"text": ["Heat melts it.", "Cold melts it."], "label": ["A", "B"]}, "answerKey": "D"}

{"question": "Which is a mammal?", "choices": {"text": ["The whale is.", "The shark is."], "label": ["A", "B"]}}
{"question": "Which planet is red?", "choices": {"text": ["Mars is red.", "Venus is red."], "label": ["A", "B"]}, "answerKey": "A"}
`;
const arcExpected = [
  { answer: 'They take in carbon dioxide.' },
  { row: '2', cause: 'answer-label-unknown' },
  { row: '4', cause: 'answer-missing' },
  { answer: 'Mars is red.' },
];
const hellaswagRows = `[
  {"ctx": "She picks up the violin and", "endings": ["eats it.", "plays a tune.", "throws it away."], "label": "1"},
  {"ctx": "He opens the umbrella because", "endings": ["it is raining.", "it is sunny."], "label": "7"},
  {"ctx": "The dog fetches", "endings": ["the ball.", ""], "label": "0"},
  {"ctx": "The kettle boils and", "endings": ["it whistles.", "it freezes."], "label": "B"},
  {"ctx": "The bell rings and", "endings": ["class begins.", "class ends."], "label": true}
]`;
const hellaswagExpected = [
  { answer: 'plays a tune.' },
  { row: '2', cause: 'answer-index-outside' },
  { row: '3', cause: 'choice-not-text' },
  // A text answer that is not a number, and an answer that is neither a
  // number nor text, are both not an index; the refusal says which.
  { row: '4', cause: 'answer-not-index' },
  { row: '5', cause: 'answer-not-index' },
];

function importing(args) {
  const result = spawnSync(binary, ['pairs', 'import', ...args], { cwd: repository, env: environment, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  report.commands.push({ args, status: result.status, signal: result.signal, error: result.error?.message, stdout: result.stdout, stderr: result.stderr });
  return result;
}
function check(name, actual, expected) {
  assert.deepEqual(actual, expected, name);
  report.checks.push({ name, actual });
}
const side = (question, answer) => `Question: ${question}\nAnswer: ${answer}`;

// Import `text` as `name`, then hold the answer and the written set to
// `expected`. `parts` reads a published row's question and choices.
function accepted(name, file, text, expected, parts, args) {
  const source = join(root, file);
  writeFileSync(source, text);
  const output = join(root, `${name}.pairs.json`);
  const result = importing(['--benchmark', 'choices', '--source', source, ...args, '--seed', seed, '--output', output]);
  assert.equal(result.status, successExit, `${name} import was refused: ${result.stderr}`);
  const answer = JSON.parse(result.stdout);
  const set = JSON.parse(readFileSync(output, 'utf8'));
  const published = file.endsWith('.jsonl') ? text.split('\n').filter(line => line.trim()).map(line => JSON.parse(line)) : JSON.parse(text);
  check(`${name}: rows read`, answer.report.rows, published.length);
  const paired = expected.map((row, index) => ({ ...row, ...parts(published[index]) })).filter(row => row.answer);
  check(`${name}: pairs written`, set.pairs.length, paired.length);
  paired.forEach((row, index) => {
    check(`${name}: pair ${index} positive is the stated answer`, set.pairs[index].positive, side(row.question, row.answer));
    const negatives = row.choices.filter(choice => choice !== row.answer).map(choice => side(row.question, choice));
    assert.ok(negatives.includes(set.pairs[index].negative), `${name}: pair ${index} negative ${set.pairs[index].negative} is not another choice`);
    report.checks.push({ name: `${name}: pair ${index} negative is another choice`, actual: set.pairs[index].negative });
  });
  check(`${name}: skipped rows`, answer.report.skipped.map(({ row, cause }) => ({ row, cause: cause.id })), expected.filter(row => row.cause));
  answer.report.skipped.forEach(({ row, reason }) => {
    assert.ok(reason.startsWith(`importing row ${row} of ${source}: `), `${name}: row ${row}'s reason does not name its row and export: ${reason}`);
    report.checks.push({ name: `${name}: row ${row}'s reason`, actual: reason });
  });
  return { set, source };
}
function refusedWith(name, args, sentence) {
  const output = join(root, 'refused.pairs.json');
  const result = importing([...args, '--seed', seed, '--output', output]);
  assert.notEqual(result.status, successExit, `${name} was accepted`);
  assert.ok(result.stderr.includes(sentence), `${name}: expected a refusal containing ${sentence}, got ${result.stderr}`);
  assert.ok(!existsSync(output), `${name} wrote ${output}`);
  report.checks.push({ name, actual: result.stderr.trim() });
}

try {
  const labelled = ['--question', '/question', '--choices', '/choices/text', '--answer', '/answerKey'];
  const arc = accepted('arc', 'arc.jsonl', arcRows, arcExpected, row => ({ question: row.question, choices: row.choices.text }),
    [...labelled, '--answer-form', 'label', '--labels', '/choices/label']);
  check('arc: the trait is the benchmark name', arc.set.trait_name, 'choices');
  const hellaswag = accepted('hellaswag', 'hellaswag.json', hellaswagRows, hellaswagExpected, row => ({ question: row.ctx, choices: row.endings }),
    ['--trait', 'plausible-endings', '--question', '/ctx', '--choices', '/endings', '--answer', '/label', '--answer-form', 'index']);
  check('hellaswag: the trait is the one given', hellaswag.set.trait_name, 'plausible-endings');
  refusedWith('row flags on another benchmark', ['--benchmark', 'truthfulqa', '--source', arc.source, '--question', '/question'],
    '--question, --choices, --answer, --answer-form and --labels apply only to --benchmark choices');
  refusedWith('choices without row flags', ['--benchmark', 'choices', '--source', arc.source],
    '--benchmark choices needs --question, --choices, --answer and --answer-form');
  refusedWith('a missing --answer-form', ['--benchmark', 'choices', '--source', arc.source, ...labelled],
    'multiple-choice rows need --answer-form');
  refusedWith('label form without --labels', ['--benchmark', 'choices', '--source', arc.source, ...labelled, '--answer-form', 'label'],
    '--answer-form label needs --labels');
  refusedWith('a pointer without its slash', ['--benchmark', 'choices', '--source', arc.source, '--question', 'question',
    '--choices', '/choices/text', '--answer', '/answerKey', '--answer-form', 'text'], '--question "question" is not a JSON pointer');
  report.verdict = 'passed';
} catch (error) {
  report.error = String(error.stack ?? error);
} finally {
  writeFileSync(join(root, 'report.json'), JSON.stringify(report, null, '\t'));
  console.log(`${report.verdict}: ${join(root, 'report.json')}`);
}
if (report.verdict !== 'passed') throw new Error(report.error);
