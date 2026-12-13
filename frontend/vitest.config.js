import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    // jsdom gives us window, location, WebSocket stub, etc.
    environment: 'jsdom',
    globals: true,
    coverage: {
      provider: 'v8',
      // All of it: a file no test imports is what the measurement is for.
      // The generated tables are data, written by scripts/gen_ts_engine_tables.py.
      include: ['src/**/*.js'],
      exclude: ['src/tests/**', 'src/**/*.generated.js'],
      // The floor, set just under the first measurement of the whole tree
      // (2026-12-12: 51.38% of statements, 46.2% of branches, 61% of
      // functions, 52.54% of lines), so it catches a drop and nothing else.
      // What nothing executes is listed in the test-frontend job's summary.
      thresholds: {
        statements: 51,
        branches: 46,
        functions: 60,
        lines: 52,
      },
      // `json` is coverage-final.json, read by scripts/coverage_summary.py.
      reporter: ['text', 'json', 'lcov'],
    },
  },
});
