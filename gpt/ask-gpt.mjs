// Puts the questions to GPT-5.4 and keeps its answers next to this file. The key stays in memory and is never written or shown.
//   node ask-gpt-2.mjs          starts, or goes on where it stopped
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url)),
  { heads, schemas, questions } = JSON.parse(readFileSync(join(here, `gpt-questions-${process.argv[2] || 2}.json`), 'utf8')),
  out = join(here, `gpt-answers-${process.argv[2] || 2}.json`),
  LIMIT = Number(process.argv[3]) || 30, // dollars; it stops here
  PRICE = { in: 2.75 / 1e6, out: 16.5 / 1e6 }, // the dearer of the published rates
  AT_ONCE = Number(process.argv[4]) || 6;

const { stdin } = process,
  lines = [];
let line = '',
  hide = false,
  waiting = null;
stdin.setRawMode?.(true);
stdin.setEncoding('utf8');
stdin.on('data', c => {
  for (const x of c) {
    if (x === '\u0003') process.exit(1);
    if (x === '\r' || x === '\n') {
      if (line.trim()) lines.push(line.trim());
      line = '';
      if (waiting && lines.length) {
        const go = waiting;
        waiting = null;
        process.stdout.write('\n');
        go(lines.shift());
      }
    } else if (x === '\u007f') line = line.slice(0, -1);
    else {
      line += x;
      if (waiting && !hide) process.stdout.write(x);
    }
  }
});
const type = (text, hidden = false) =>
  new Promise(done => {
    process.stdout.write(text);
    hide = hidden;
    if (lines.length) {
      process.stdout.write('\n');
      return done(lines.shift());
    }
    waiting = done;
  });
const clean = s => s.replace(/^[A-Z_]+=/, '').replace(/^["']|["']$/g, '').trim();
const saved = existsSync(out) ? JSON.parse(readFileSync(out, 'utf8')) : { spent: 0, answers: {} };
const left = questions.filter(q => !saved.answers[q.id]);
console.log(`${questions.length} questions, ${left.length} still to ask. Spent so far: $${saved.spent.toFixed(2)}. It stops at $${LIMIT}.`);
if (!left.length) process.exit(0);
/* the address and the key come from a file that the owner of the key has saved, or are typed in */
const file = join(homedir(), '.shot-paper.env'),
  env = existsSync(file) ? Object.fromEntries(readFileSync(file, 'utf8').split('\n').filter(l => l.includes('=')).map(l => [l.slice(0, l.indexOf('=')).trim(), clean(l.slice(l.indexOf('=') + 1))])) : {};
let end = (env.AZURE_OPENAI_ENDPOINT || clean(await type('Endpoint (paste the AZURE_OPENAI_ENDPOINT address): '))).replace(/\/+$/, '');
if (!/\/openai\/v1$/.test(end)) end = end.replace(/\/openai.*$/, '') + '/openai/v1';
const key = env.AZURE_OPENAI_API_KEY || clean(await type('Key (nothing shows while you paste, then press Enter): ', true)),
  model = 'gpt-5.4';
stdin.setRawMode?.(false);
stdin.pause();

async function ask(q) {
  const body = {
    model,
    instructions: heads[q.kind],
    input: q.text,
    store: false,
    reasoning: { effort: q.effort || 'low' },
    max_output_tokens: q.room || (q.effort ? 12000 : 3000),
    text: { format: { type: 'json_schema', name: 'answer', strict: true, schema: schemas[q.kind] } },
  };
  for (let n = 0; n < 7; n++) {
    let r;
    try {
      r = await fetch(`${end}/responses`, { method: 'POST', headers: { 'content-type': 'application/json', 'api-key': key }, body: JSON.stringify(body) });
    } catch (e) {
      await new Promise(d => setTimeout(d, 2000 * 2 ** n));
      if (n === 6) throw new Error('no connection: ' + (e.cause?.code || e.message));
      continue;
    }
    if (r.ok) {
      const j = await r.json(),
        text = j.output?.flatMap(o => o.content || []).find(c => c.type === 'output_text')?.text;
      saved.spent += (j.usage?.input_tokens || 0) * PRICE.in + (j.usage?.output_tokens || 0) * PRICE.out;
      if (text) return { ...JSON.parse(text), tokens: [j.usage?.input_tokens, j.usage?.output_tokens], model: j.model };
      return { failed: j.status || 'empty' };
    }
    const why = (await r.text()).slice(0, 300).replaceAll(key, '…');
    if (r.status !== 429 && r.status < 500) throw new Error(`${r.status}: ${why}`);
    await new Promise(d => setTimeout(d, (Number(r.headers.get('retry-after')) || 2 ** n * 2) * 1000));
  }
  throw new Error('too busy');
}
const keep = () => writeFileSync(out, JSON.stringify(saved));
let i = 0,
  done = 0,
  stop = '';
const one = async () => {
  while (i < left.length && !stop) {
    const q = left[i++];
    if (saved.spent > LIMIT) return void (stop = 'the limit is reached');
    try {
      saved.answers[q.id] = await ask(q);
      if (++done % 20 === 0 || done === 1) {
        keep();
        console.log(`${done} of ${left.length} answered, $${saved.spent.toFixed(2)}`);
      }
    } catch (e) {
      stop = e.message;
    }
  }
};
/* one alone first, so that a wrong key or address shows at once */
saved.answers[left[0].id] = await ask(left[0]).catch(e => {
  console.log('That did not work:', e.message);
  process.exit(1);
});
i = done = 1;
console.log('The first answer is in. Asking the rest, a while.');
await Promise.all(Array.from({ length: AT_ONCE }, one));
keep();
console.log(stop ? `Stopped: ${stop}. Start it again to go on.` : `Done. ${Object.keys(saved.answers).length} answers, $${saved.spent.toFixed(2)}.`);
process.exit(0);
