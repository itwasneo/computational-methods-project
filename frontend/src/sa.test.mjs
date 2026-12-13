import assert from 'node:assert/strict';
import test from 'node:test';
import { saDefaults, saWork, restoreSa } from './experiments/sa.ts';

test('zero, time-only and combined SA budgets retain ordered chains and checkpoint interval', () => {
  const fields = {
    ...saDefaults,
    chains: 'second, first',
    proposals: 0,
    time_check_interval_proposals: 7,
  };
  for (const [proposalLimit, seconds, budget] of [
    [true, null, { max_proposals: 0 }],
    [false, 0.1, { time_limit_s: 0.1, time_check_interval_proposals: 7 }],
    [true, 0.1, { max_proposals: 0, time_limit_s: 0.1, time_check_interval_proposals: 7 }],
  ]) {
    const work = saWork({ ...fields, proposalLimit }, seconds, 2);
    assert.deepEqual(work.budget, budget);
    assert.deepEqual(work.logical_search_ids, ['second', 'first']);
    assert.deepEqual(saWork(restoreSa(work), seconds, 2), work);
  }
});

test('invalid SA work fails rather than silently changing the search', () => {
  for (const changes of [
    { chains: '' },
    { chains: 'a,a' },
    { chains: 'a,b,c' },
    { chains: 'a b' },
    { chains: 'a'.repeat(129) },
    { initial_temperature: 0 },
    { initial_temperature: Infinity },
    { cooling_factor: 0 },
    { cooling_factor: 1.01 },
    { minimum_temperature: 2 },
    { cost_check_interval: 0 },
    { proposals: -1 },
    { proposals: Number.MAX_SAFE_INTEGER + 1 },
    { time_check_interval_proposals: 0 },
    { proposalLimit: false },
  ])
    assert.throws(() => saWork({ ...saDefaults, ...changes }, null, 2));
});
