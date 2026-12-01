/**
 * Every element the dashboard's code looks up by id is on the page.
 *
 * The learning meter was mounted on `#learning-meter` from the first commit
 * of the dashboard, and no page ever had that element: it never rendered.
 * Releases fixed it, documented it and tested it — the tests built the
 * element themselves — and no user could have seen any of it. A lookup that
 * finds nothing is silent, so this reads the sources: each id passed to
 * getElementById must be in index.html, or be created by the code itself
 * (a template's `id="…"`, or `el.id = '…'`).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, it, expect } from 'vitest';

const FRONTEND = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const SRC = path.join(FRONTEND, 'src');

function sources(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) return e.name === 'tests' ? [] : sources(p);
    return e.name.endsWith('.js') ? [p] : [];
  });
}

const files = sources(SRC).map((p) => ({ name: path.relative(FRONTEND, p), text: fs.readFileSync(p, 'utf8') }));
const page = fs.readFileSync(path.join(FRONTEND, 'index.html'), 'utf8');
const code = files.map((f) => f.text).join('\n');

const escape = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

function onPage(id) {
  const e = escape(id);
  return new RegExp(`id="${e}"`).test(page)
    || new RegExp(`id="${e}"|\\.id\\s*=\\s*['"]${e}['"]`).test(code);
}

const lookups = files.flatMap((f) =>
  [...f.text.matchAll(/getElementById\(\s*'([^']{1,80})'\s*\)/g)].map((m) => ({ id: m[1], in: f.name })));

describe('the dashboard page', () => {
  it('has the lookups this test checks', () => {
    // Guard: a pattern that matched nothing would pass every check below.
    expect(lookups.length).toBeGreaterThan(40);
    expect(lookups.map((l) => l.id)).toContain('accuracy-chart');
  });

  it('has every element the code looks up by id', () => {
    const missing = lookups.filter((l) => !onPage(l.id)).map((l) => `#${l.id} (${l.in})`);
    expect(missing).toEqual([]);
  });
});
