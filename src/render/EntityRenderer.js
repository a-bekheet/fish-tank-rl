import * as THREE from 'three';

const pointVertexShader = `
  attribute vec3 color;
  attribute float sizeMultiplier;
  varying vec3 vColor;
  uniform float pointSize;
  void main() {
    vColor = color;
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = pointSize * sizeMultiplier * (180.0 / -viewPosition.z);
    gl_Position = projectionMatrix * viewPosition;
  }
`;

const pointFragmentShader = `
  varying vec3 vColor;
  void main() {
    vec2 centered = gl_PointCoord - vec2(0.5);
    if (dot(centered, centered) > 0.25) discard;
    float glow = 1.0 - smoothstep(0.1, 0.5, length(centered));
    gl_FragColor = vec4(vColor + glow * 0.22, 1.0);
  }
`;

function createPointBatch(capacity, pointSize) {
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array(capacity * 3);
  const colors = new Float32Array(capacity * 3);
  const sizes = new Float32Array(capacity);
  sizes.fill(1);
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('sizeMultiplier', new THREE.BufferAttribute(sizes, 1).setUsage(THREE.DynamicDrawUsage));
  geometry.setDrawRange(0, 0);
  const material = new THREE.ShaderMaterial({
    vertexShader: pointVertexShader,
    fragmentShader: pointFragmentShader,
    uniforms: { pointSize: { value: pointSize } },
    transparent: true,
    depthWrite: false,
  });
  return new THREE.Points(geometry, material);
}

function createTailBatch(capacity, color) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    'position',
    new THREE.BufferAttribute(new Float32Array(capacity * 2 * 3), 3).setUsage(THREE.DynamicDrawUsage),
  );
  geometry.setDrawRange(0, 0);
  return new THREE.LineSegments(
    geometry,
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.82 }),
  );
}

export class EntityRenderer {
  constructor(scene, { maxPrey = 128, maxPredators = 32, maxFood = 120 } = {}) {
    this.food = createPointBatch(maxFood, 2.8);
    this.prey = createPointBatch(maxPrey, 4.8);
    this.predators = createPointBatch(maxPredators, 7.2);
    this.preyTails = createTailBatch(maxPrey, 0x51c6ff);
    this.predatorTails = createTailBatch(maxPredators, 0xff667a);
    this.preyIds = [];
    this.predatorIds = [];
    this.selection = new THREE.Mesh(
      new THREE.SphereGeometry(1.45, 14, 9),
      new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, transparent: true, opacity: 0.82 }),
    );
    this.selection.visible = false;
    scene.add(
      this.food,
      this.preyTails,
      this.predatorTails,
      this.prey,
      this.predators,
      this.selection,
    );
  }

  update(frame) {
    this.updateFood(frame.food);
    this.updateFish(this.prey, this.preyTails, frame.prey, [0.18, 0.68, 1.0]);
    this.updateFish(this.predators, this.predatorTails, frame.predators, [1.0, 0.22, 0.33]);
    this.preyIds = frame.prey.id ?? frame.prey.position.map((_, index) => index);
    this.predatorIds = frame.predators.id ?? frame.predators.position.map((_, index) => index);
    this.updateSelection(frame.inspection);
  }

  pick(raycaster) {
    const candidates = [
      ...raycaster.intersectObject(this.prey, false).map(hit => ({
        distance: hit.distance,
        type: 'prey',
        id: this.preyIds[hit.index],
      })),
      ...raycaster.intersectObject(this.predators, false).map(hit => ({
        distance: hit.distance,
        type: 'predator',
        id: this.predatorIds[hit.index],
      })),
    ].filter(candidate => candidate.id !== undefined);
    candidates.sort((left, right) => left.distance - right.distance);
    return candidates[0] ?? null;
  }

  updateSelection(inspection) {
    const visible = inspection?.alive && Array.isArray(inspection.position);
    this.selection.visible = Boolean(visible);
    if (!visible) return;
    this.selection.position.fromArray(inspection.position);
    const predator = inspection.type === 'predator';
    const radiusMultiplier = inspection.traits?.radius_multiplier ?? 1;
    this.selection.scale.setScalar((predator ? 1.45 : 1.0) * radiusMultiplier);
    this.selection.material.color.setHex(predator ? 0xffa1ad : 0xa6e6ff);
  }

  updateFood(food) {
    const count = food.position.length;
    const positions = this.food.geometry.attributes.position;
    const colors = this.food.geometry.attributes.color;
    for (let index = 0; index < count; index += 1) {
      positions.array.set(food.position[index], index * 3);
      colors.array.set([0.45, 1.0, 0.38], index * 3);
    }
    positions.needsUpdate = true;
    colors.needsUpdate = true;
    this.food.geometry.setDrawRange(0, count);
  }

  updateFish(points, tails, fish, baseColor) {
    const count = fish.position.length;
    const positions = points.geometry.attributes.position;
    const colors = points.geometry.attributes.color;
    const sizes = points.geometry.attributes.sizeMultiplier;
    const tailPositions = tails.geometry.attributes.position;
    for (let index = 0; index < count; index += 1) {
      const offset = index * 3;
      const tailOffset = index * 6;
      const position = fish.position[index];
      const velocity = fish.velocity[index];
      const energy = Math.max(0.2, fish.energy[index]);
      positions.array.set(position, offset);
      colors.array.set(baseColor.map(channel => channel * (0.45 + energy * 0.55)), offset);
      sizes.array[index] = fish.radius_multiplier?.[index] ?? 1;
      tailPositions.array.set(position, tailOffset);
      // A longer tail means greater current speed; its direction is exact velocity.
      tailPositions.array.set([
        position[0] - velocity[0] * 0.32,
        position[1] - velocity[1] * 0.32,
        position[2] - velocity[2] * 0.32,
      ], tailOffset + 3);
    }
    positions.needsUpdate = true;
    colors.needsUpdate = true;
    sizes.needsUpdate = true;
    tailPositions.needsUpdate = true;
    points.geometry.setDrawRange(0, count);
    tails.geometry.setDrawRange(0, count * 2);
  }
}
