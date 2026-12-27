import test from 'node:test';
import assert from 'node:assert/strict';
import { RolloutDBClient, RolloutDBError } from '../dist/index.js';

const BASE_URL = process.env.ROLLOUTDB_URL ?? 'http://127.0.0.1:8788';

test('RolloutDB TypeScript SDK full CRUD, search, forensics, redact, fork & exports', async () => {
  const client = new RolloutDBClient({ baseUrl: BASE_URL });
  assert.equal(client.openaiBaseUrl, `${BASE_URL}/v1`);

  const health = await client.health();
  assert.equal(health.status, 'ok');
  assert.equal(health.service, 'rolloutdb');

  const created = [];
  const runId = `ts_sdk_${Date.now()}`;
  const failId = `${runId}_fail`;
  created.push(runId, failId);

  try {
    const fakeEmail = 'ts-sdk-user@example.net';
    await client.ingest(
      {
        run_id: runId,
        project: 'ts-sdk-test',
        dataset: 'ts_bench',
        task_id: 'task_ts_1',
        name: 'ts_sdk_run',
        model: 'claude-sonnet-4',
        status: 'RUNNING',
        reward: 0.5,
        steps: [
          {
            step_index: 0,
            kind: 'LLM',
            name: 'llm.turn_0',
            status: 'OK',
            model: 'claude-sonnet-4',
            input_messages: [
              { role: 'system', content: 'You are a TypeScript SWE agent.' },
              { role: 'user', content: `Fix OAuth token expiry for ${fakeEmail}` },
            ],
            output_text: 'Refreshing expired JWT credential and running vitest.',
            input_tokens: 90,
            output_tokens: 20,
            cached_tokens: 60,
          },
        ],
      },
      'redact'
    );

    const appRes = await client.appendStep(runId, {
      project: 'ts-sdk-test',
      step_index: 1,
      kind: 'TOOL',
      name: 'vitest',
      tool_name: 'vitest',
      status: 'OK',
      output_text: '10 passed',
    });
    assert.ok(appRes.span_id);

    await client.updateRun(runId, { status: 'OK', reward: 1.0 });
    await client.addEval(runId, { name: 'ts_pass', score: 1.0, passed: true, reason: 'clean' });

    await client.ingest({
      run_id: failId,
      project: 'ts-sdk-test',
      dataset: 'ts_bench',
      task_id: 'task_ts_1',
      name: 'ts_sdk_fail',
      model: 'claude-sonnet-4',
      status: 'ERROR',
      reward: 0.0,
      steps: [
        {
          step_index: 0,
          kind: 'TOOL',
          name: 'vitest',
          tool_name: 'vitest',
          status: 'ERROR',
          error_message: 'AssertionError: expected 200 got 401',
        },
      ],
    });

    const detail = await client.getRun(runId);
    assert.equal(detail.steps.length, 2);
    assert.ok(!detail.steps[0].input_messages[1].content.includes(fakeEmail));
    assert.ok(detail.steps[0].input_messages[1].content.includes('<PII:EMAIL_1>'));

    const listed = await client.listRuns({ project: 'ts-sdk-test', min_reward: 0.8, max_reward: 1.0 });
    assert.equal(listed.count, 1);

    const red = await client.redactions({ run_id: runId });
    assert.ok(red.total_matches >= 1);

    const emptyHyb = await client.hybridSearch({});
    assert.equal(emptyHyb.count, 0);

    const hyb = await client.hybridSearch({ query: 'login credential rejected', limit: 10 });
    assert.ok(hyb.count >= 1);

    const fts = await client.searchFts('vitest', 10);
    assert.ok(fts.count >= 1);

    await client.upsertEmbedding(appRes.span_id, [1, 0, 0, 0], 'ts_ext_4d');
    const ext = await client.hybridSearch({ embedding: [1, 0, 0, 0], source: 'ts_ext_4d', limit: 5 });
    assert.equal(ext.hits[0].span_id, appRes.span_id);

    const sql = await client.query(`SELECT run_id FROM runs WHERE run_id = '${runId}'`);
    assert.equal(sql.row_count, 1);

    const seq = await client.seqMatch('LLM -> TOOL(vitest, OK)', 20);
    assert.ok(seq.count >= 1);

    const cache = await client.analyzeCache(runId);
    assert.equal(cache.run_id, runId);
    const cacheSum = await client.cacheSummary();
    assert.ok('analyzed_runs' in cacheSum);

    const diff = await client.diff(runId, failId);
    assert.notEqual(diff.first_divergence_row, null);
    const div = await client.diverge(runId, failId);
    assert.equal(div.pass_run_id, runId);

    const errs = await client.topErrors({ dataset: 'ts_bench', limit: 10 });
    assert.ok(errs.count >= 1);

    const fork = await client.fork(runId, 0);
    const childId = fork.fork.child_run_id;
    created.push(childId);
    assert.ok(childId);

    const grpo = await client.exportGrpo({ dataset: 'ts_bench', nonzero_variance_only: true });
    assert.equal(grpo.length, 2);
    const dpo = await client.exportDpo({ dataset: 'ts_bench', min_margin: 0.5 });
    assert.ok(dpo.length >= 1);

    const pqPreview = await client.exportPreview({ format: 'parquet_runs', dataset: 'ts_bench' });
    assert.ok(pqPreview.runs_count >= 2);
    const pqBytes = await client.exportBytes({ format: 'parquet_runs', dataset: 'ts_bench' });
    assert.equal(new TextDecoder().decode(pqBytes.slice(0, 4)), 'PAR1');

    await assert.rejects(() => client.getRun('nonexistent_ts_run_999'), (err) => {
      assert.ok(err instanceof RolloutDBError);
      assert.equal(err.status, 404);
      return true;
    });
  } finally {
    for (const rid of created.reverse()) {
      await client.deleteRun(rid).catch(() => {});
    }
  }
});

test('RolloutDB TS SDK streamEvents handles CRLF frames, multi-line data, lagged & timeoutMs', async () => {
  const enc = new TextEncoder();
  const chunks = [
    'event: lagged\r\ndata: {"skipped":3}\r\n\r\n',
    'event: run_ingested\r\ndata: {"kind":"run_ingested",\r',
    '\ndata: "run_id":"r_crlf","summary":"ok","timestamp":"2026-12-27T00:00:00Z"}\r\n\r\n',
  ];
  const mockFetch = async () =>
    new Response(
      new ReadableStream({
        start(ctrl) {
          for (const c of chunks) ctrl.enqueue(enc.encode(c));
          ctrl.close();
        },
      }),
      { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
    );

  const client = new RolloutDBClient({ baseUrl: 'http://mock.local', fetch: mockFetch });
  const received = [];
  let lagged = 0;
  await client.streamEvents((ev) => received.push(ev), {
    onLagged: (n) => {
      lagged = n;
    },
  });
  assert.equal(lagged, 3);
  assert.equal(received.length, 1);
  assert.equal(received[0].run_id, 'r_crlf');

  // Verify timeoutMs fires on stalled response body
  const stallFetch = async (_url, init) =>
    new Response(
      new ReadableStream({
        start(_ctrl) {
          init?.signal?.addEventListener('abort', () => {
            /* aborted */
          });
        },
      }),
      { status: 200 }
    );
  const slowClient = new RolloutDBClient({
    baseUrl: 'http://mock.local',
    timeoutMs: 50,
    fetch: stallFetch,
  });
  await assert.rejects(() => slowClient.health(), (err) => {
    assert.ok(err instanceof RolloutDBError);
    assert.equal(err.status, 0);
    return true;
  });
});
