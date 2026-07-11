export class MetricHistory {
  constructor(capacity = 180) {
    if (!Number.isInteger(capacity) || capacity <= 1) {
      throw new RangeError('metric history capacity must be an integer greater than one');
    }
    this.capacity = capacity;
    this.samples = [];
    this.lastStep = -1;
  }

  push(frame) {
    if (frame.step < this.lastStep) this.clear();
    if (frame.step === this.lastStep && this.samples.length) this.samples.pop();
    this.lastStep = frame.step;
    this.samples.push({
      step: frame.step,
      prey: frame.metrics.prey_alive ?? frame.prey.position.length,
      predators: frame.metrics.predators_alive ?? frame.predators.position.length,
      food: frame.food.position.length,
      captures: frame.metrics.captures ?? 0,
      preyBirths: frame.metrics.prey_births ?? 0,
      predatorBirths: frame.metrics.predator_births ?? 0,
    });
    if (this.samples.length > this.capacity) {
      this.samples.splice(0, this.samples.length - this.capacity);
    }
  }

  clear() {
    this.samples.length = 0;
    this.lastStep = -1;
  }
}
