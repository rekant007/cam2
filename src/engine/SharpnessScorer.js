/**
 * SharpnessScorer.js
 * Fast downsampled Laplacian variance check on a 256x256 canvas
 * to auto-select the sharpest frame from a 5-frame burst as baseFrame (index 0).
 */

const SCORE_SIZE = 256;

export class SharpnessScorer {
  constructor() {
    this.canvas =
      typeof OffscreenCanvas !== 'undefined'
        ? new OffscreenCanvas(SCORE_SIZE, SCORE_SIZE)
        : document.createElement('canvas');
    this.canvas.width = SCORE_SIZE;
    this.canvas.height = SCORE_SIZE;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true, alpha: false });
    if (!this.ctx && typeof document !== 'undefined') {
      this.canvas = document.createElement('canvas');
      this.canvas.width = SCORE_SIZE;
      this.canvas.height = SCORE_SIZE;
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true, alpha: false });
    }
    this.lumaBuf = new Float32Array(SCORE_SIZE * SCORE_SIZE);
  }

  /**
   * Compute discrete 3x3 Laplacian variance on a 256x256 grayscale downsample.
   * Higher variance = crisper edges and lower motion blur.
   * @param {ImageBitmap|HTMLCanvasElement|HTMLVideoElement} frame
   * @returns {number}
   */
  scoreFrame(frame) {
    if (!this.ctx) return 0;
    try {
      const S = SCORE_SIZE;
      this.ctx.drawImage(frame, 0, 0, S, S);
      const data = this.ctx.getImageData(0, 0, S, S).data;
      const luma = this.lumaBuf;

      for (let i = 0; i < S * S; i++) {
        const p = i * 4;
        luma[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      }

      let sum = 0;
      let sumSq = 0;
      let count = 0;

      // Interior 3x3 4-neighbor Laplacian: 4*c - u - d - l - r
      for (let y = 1; y < S - 1; y++) {
        const row = y * S;
        for (let x = 1; x < S - 1; x++) {
          const idx = row + x;
          const lap = 4.0 * luma[idx] - luma[idx - S] - luma[idx + S] - luma[idx - 1] - luma[idx + 1];
          sum += lap;
          sumSq += lap * lap;
          count++;
        }
      }

      const mean = sum / count;
      return sumSq / count - mean * mean;
    } catch {
      return 0;
    }
  }

  /**
   * Score all burst frames and return reordered frames with sharpest at index 0.
   * @param {ImageBitmap[]} frames
   * @returns {{ orderedFrames: ImageBitmap[], bestIndex: number, scores: number[] }}
   */
  selectSharpestFirst(frames) {
    if (!frames || frames.length <= 1) {
      return { orderedFrames: frames || [], bestIndex: 0, scores: frames?.length ? [this.scoreFrame(frames[0])] : [] };
    }

    let bestIndex = 0;
    let bestScore = -Infinity;
    const scores = new Array(frames.length);

    for (let i = 0; i < frames.length; i++) {
      const s = this.scoreFrame(frames[i]);
      scores[i] = s;
      if (s > bestScore) {
        bestScore = s;
        bestIndex = i;
      }
    }

    if (bestIndex === 0) {
      return { orderedFrames: frames, bestIndex: 0, scores };
    }

    const orderedFrames = [frames[bestIndex]];
    for (let i = 0; i < frames.length; i++) {
      if (i !== bestIndex) orderedFrames.push(frames[i]);
    }
    return { orderedFrames, bestIndex, scores };
  }
}
