import assert from 'node:assert/strict';
import test from 'node:test';

import { MetricHistory } from '../src/diagnostics/MetricHistory.js';

function frame(step, prey = 2) {
  return {
    step,
    prey: { position: Array.from({ length: prey }) },
    predators: { position: [{}] },
    food: { position: [{}, {}, {}] },
    metrics: {
      prey_alive: prey,
      predators_alive: 1,
      captures: step,
      prey_births: step + 1,
      predator_births: step + 2,
    },
  };
}

test('history remains bounded and preserves the newest samples', () => {
  const history = new MetricHistory(2);
  history.push(frame(1));
  history.push(frame(2));
  history.push(frame(3));

  assert.deepEqual(history.samples.map(sample => sample.step), [2, 3]);
  assert.equal(history.samples[1].food, 3);
  assert.equal(history.samples[1].captures, 3);
  assert.equal(history.samples[1].preyBirths, 4);
  assert.equal(history.samples[1].predatorBirths, 5);
});

test('step rollback starts a new live episode or replay loop', () => {
  const history = new MetricHistory(4);
  history.push(frame(10));
  history.push(frame(11));
  history.push(frame(0, 1));

  assert.deepEqual(history.samples, [
    {
      step: 0,
      prey: 1,
      predators: 1,
      food: 3,
      captures: 0,
      preyBirths: 1,
      predatorBirths: 2,
    },
  ]);
});

test('paused duplicate frames replace rather than grow history', () => {
  const history = new MetricHistory(4);
  history.push(frame(5, 2));
  history.push(frame(5, 1));

  assert.equal(history.samples.length, 1);
  assert.equal(history.samples[0].prey, 1);
});

test('invalid capacities are rejected', () => {
  assert.throws(() => new MetricHistory(1), RangeError);
});
