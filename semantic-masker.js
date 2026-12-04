/**
 * Lumora / Lumina SteadyCore — Lightweight On-Device Semantic Masker
 * Generates soft-feathered Subject/Person (R), Face/Skin (G), and Sky/Highlight (B)
 * semantic masks on a fast downscaled 256x256 buffer (<150ms, zero memory leak).
 *
 * Uses @mediapipe/tasks-vision (SelfieSegmenter + FaceDetector) via CDN when online,
 * with instant automatic mathematical skin-hue/luminance/spatial heuristic fallback
 * when offline or on constrained CPUs.
 */

const MEDIAPIPE_ESM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm';
const MEDIAPIPE_WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const SELFIE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite';
const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite';

const MASK_SIZE = 256;
const SCAN_SIZE = 128;

export class SemanticMasker {
  constructor() {
    this.segmenter = null;
    this.mpFaceDetector = null;
    this.nativeFaceDetector =
      'FaceDetector' in window ? new window.FaceDetector({ fastMode: true, maxDetectedFaces: 4 }) : null;
    this.mpReady = false;
    this.mpLoading = false;
    this.mpTooSlow = false;

    // Reusable low-RAM scratch buffers
    this.scanCanvas = document.createElement('canvas');
    this.scanCanvas.width = SCAN_SIZE;
    this.scanCanvas.height = SCAN_SIZE;
    this.scanCtx = this.scanCanvas.getContext('2d', { willReadFrequently: true, alpha: false });

    this.rawMaskCanvas = document.createElement('canvas');
    this.rawMaskCanvas.width = SCAN_SIZE;
    this.rawMaskCanvas.height = SCAN_SIZE;
    this.rawMaskCtx = this.rawMaskCanvas.getContext('2d', { alpha: false });

    // Kick off non-blocking background warm-up if online
    if (navigator.onLine) {
      setTimeout(() => this.warmUpMediaPipe(), 1200);
    }
  }

  async warmUpMediaPipe() {
    if (this.mpReady || this.mpLoading || !navigator.onLine) return;
    this.mpLoading = true;
    try {
      const vision = await import(/* @vite-ignore */ MEDIAPIPE_ESM_URL);
      const { FilesetResolver, ImageSegmenter, FaceDetector } = vision;
      const fileset = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

      const [segmenter, faceDetector] = await Promise.all([
        ImageSegmenter.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: SELFIE_MODEL_URL, delegate: 'GPU' },
          runningMode: 'IMAGE',
          outputCategoryMask: false,
          outputConfidenceMasks: true
        }).catch(() =>
          ImageSegmenter.createFromOptions(fileset, {
            baseOptions: { modelAssetPath: SELFIE_MODEL_URL, delegate: 'CPU' },
            runningMode: 'IMAGE',
            outputCategoryMask: false,
            outputConfidenceMasks: true
          })
        ),
        this.nativeFaceDetector
          ? Promise.resolve(null)
          : FaceDetector.createFromOptions(fileset, {
              baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: 'CPU' },
              runningMode: 'IMAGE',
              minDetectionConfidence: 0.45
            }).catch(() => null)
      ]);

      this.segmenter = segmenter;
      this.mpFaceDetector = faceDetector;
      this.mpReady = Boolean(segmenter);

      // Silent 1-frame warmup so TFLite shader/XNNPACK init never stalls a shutter click
      if (this.segmenter) {
        const w0 = performance.now();
        const warmRes = this.segmenter.segment(this.scanCanvas);
        warmRes?.close?.();
        if (performance.now() - w0 > 350) {
          this.mpTooSlow = true;
        }
      }
    } catch {
      // Offline, blocked CDN, or unsupported WebGL/WASM delegate — heuristic fallback handles seamlessly
      this.mpReady = false;
    } finally {
      this.mpLoading = false;
    }
  }

  /**
   * Generate a soft-feathered 256x256 RGBA semantic mask canvas:
   *   R = Subject / Person Mask
   *   G = Face / Skin Mask
   *   B = Sky / Upper Highlight Mask
   *   A = 255
   */
  async generateMasks(sourceCanvas, options = {}) {
    const t0 = performance.now();
    const focusX = options.focusX ?? 0.5;
    const focusY = options.focusY ?? 0.42;

    // Downscale input to 128x128 for ultra-fast CPU/WASM processing
    this.scanCtx.drawImage(sourceCanvas, 0, 0, SCAN_SIZE, SCAN_SIZE);
    const imgData = this.scanCtx.getImageData(0, 0, SCAN_SIZE, SCAN_SIZE);
    const pixels = imgData.data;

    let personConf = null;
    let faceBoxes = Array.isArray(options.preDetectedFaces) ? options.preDetectedFaces.slice(0, 4) : [];
    let engineUsed = 'heuristic';

    // Run MediaPipe SelfieSegmenter + FaceDetector if warmed up and fast on this device
    if (this.mpReady && !this.mpTooSlow && this.segmenter) {
      const mpT0 = performance.now();
      try {
        const segResult = this.segmenter.segment(this.scanCanvas);
        if (segResult && segResult.confidenceMasks && segResult.confidenceMasks.length > 0) {
          const confMask = segResult.confidenceMasks[segResult.confidenceMasks.length - 1];
          const floatArr = confMask.getAsFloat32Array();
          personConf = new Float32Array(floatArr);
          engineUsed = 'mediapipe';
        }
        segResult?.close?.();

        if (this.mpFaceDetector && performance.now() - t0 < 110) {
          const faceRes = this.mpFaceDetector.detect(this.scanCanvas);
          if (faceRes && faceRes.detections && faceRes.detections.length > 0) {
            faceBoxes = faceRes.detections.slice(0, 4).map((d) => {
              const bb = d.boundingBox;
              return {
                cx: (bb.originX + bb.width * 0.5) / SCAN_SIZE,
                cy: (bb.originY + bb.height * 0.5) / SCAN_SIZE,
                rx: (bb.width * 0.5) / SCAN_SIZE,
                ry: (bb.height * 0.5) / SCAN_SIZE
              };
            });
          }
        }
        if (performance.now() - mpT0 > 220) {
          this.mpTooSlow = true;
        }
      } catch {
        personConf = null;
      }
    }

    // Native browser FaceDetector fallback if MediaPipe face detector didn't provide boxes
    if (faceBoxes.length === 0 && this.nativeFaceDetector && performance.now() - t0 < 95) {
      try {
        const nativeFaces = await this.nativeFaceDetector.detect(this.scanCanvas);
        if (nativeFaces && nativeFaces.length > 0) {
          faceBoxes = nativeFaces.slice(0, 4).map((f) => {
            const b = f.boundingBox;
            return {
              cx: (b.x + b.width * 0.5) / SCAN_SIZE,
              cy: (b.y + b.height * 0.5) / SCAN_SIZE,
              rx: (b.width * 0.5) / SCAN_SIZE,
              ry: (b.height * 0.5) / SCAN_SIZE
            };
          });
        }
      } catch {
        // Ignore if native detector fails
      }
    }

    const maskOut = this.rawMaskCtx.createImageData(SCAN_SIZE, SCAN_SIZE);
    const out = maskOut.data;

    let skinPixelCount = 0;
    let faceLumaSum = 0;
    let skyPixelCount = 0;
    let subjectPixelCount = 0;

    for (let y = 0; y < SCAN_SIZE; y++) {
      const ny = y / SCAN_SIZE;
      // Upper-frame prior for sky/highlights
      const upperPrior = 1.0 - smoothstep(0.32, 0.72, ny);

      for (let x = 0; x < SCAN_SIZE; x++) {
        const nx = x / SCAN_SIZE;
        const idx = y * SCAN_SIZE + x;
        const p = idx * 4;

        const r = pixels[p] / 255;
        const g = pixels[p + 1] / 255;
        const b = pixels[p + 2] / 255;
        const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

        // BT.709 Cb/Cr for fast skin & sky hue classification
        const cb = (b - luma) / 1.8556;
        const cr = (r - luma) / 1.5748;

        // 1. Face / Skin Heuristic (covers golden-brown Indian, fair, olive, and deep skin tones)
        const isSkinHue =
          r > 0.16 &&
          r > g &&
          g > b * 0.85 &&
          cr > 0.015 &&
          cr < 0.26 &&
          cb > -0.16 &&
          cb < 0.025 &&
          luma > 0.08 &&
          luma < 0.92;

        let faceBoxWeight = 0.0;
        if (faceBoxes.length > 0) {
          for (let f = 0; f < faceBoxes.length; f++) {
            const box = faceBoxes[f];
            const dx = (nx - box.cx) / Math.max(box.rx * 1.25, 0.08);
            const dy = (ny - box.cy) / Math.max(box.ry * 1.35, 0.10);
            const d = Math.hypot(dx, dy);
            faceBoxWeight = Math.max(faceBoxWeight, 1.0 - smoothstep(0.65, 1.25, d));
          }
        } else {
          // Focus/portrait prior around tap-point or upper-center
          const dx = (nx - focusX) / 0.34;
          const dy = (ny - focusY) / 0.38;
          faceBoxWeight = 1.0 - smoothstep(0.65, 1.45, Math.hypot(dx, dy));
        }

        let faceMask = 0.0;
        if (faceBoxes.length > 0) {
          faceMask = Math.max(faceBoxWeight * 0.85, isSkinHue ? faceBoxWeight * 1.0 + 0.28 : 0.0);
        } else if (isSkinHue) {
          faceMask = 0.45 + 0.55 * faceBoxWeight;
        }
        faceMask = Math.max(0.0, Math.min(1.0, faceMask));

        // 2. Sky & Upper Highlight Mask
        const blueSkyScore = smoothstep(0.015, 0.09, cb) * smoothstep(0.28, 0.65, luma);
        const brightCloudScore = smoothstep(0.66, 0.88, luma) * (1.0 - smoothstep(0.05, 0.16, Math.abs(cr)));
        let skyMask = upperPrior * Math.max(blueSkyScore, brightCloudScore * 0.92);
        // Never treat detected faces/skin as sky
        skyMask *= 1.0 - faceMask * 0.9;
        if (personConf) {
          skyMask *= 1.0 - smoothstep(0.35, 0.75, personConf[idx]);
        }
        skyMask = Math.max(0.0, Math.min(1.0, skyMask));

        // 3. Subject / Person Mask
        let subjectMask = 0.0;
        if (personConf) {
          subjectMask = personConf[idx];
        } else {
          // Lightweight center-torso + face heuristic fallback
          let subjFallback = 0.0;
          if (faceBoxes.length > 0) {
            for (let f = 0; f < faceBoxes.length; f++) {
              const box = faceBoxes[f];
              const dx = (nx - box.cx) / Math.max(box.rx * 1.65, 0.14);
              const dy = (ny - (box.cy + box.ry * 0.65)) / Math.max(box.ry * 2.4, 0.26);
              subjFallback = Math.max(subjFallback, 1.0 - smoothstep(0.75, 1.45, Math.hypot(dx, dy)));
            }
          } else {
            const dx = (nx - focusX) / 0.28;
            const dy = (ny - (focusY + 0.08)) / 0.42;
            subjFallback = 1.0 - smoothstep(0.72, 1.45, Math.hypot(dx, dy));
          }
          subjectMask = Math.max(subjFallback, faceMask) * (1.0 - skyMask * 0.85);
        }
        subjectMask = Math.max(0.0, Math.min(1.0, subjectMask));

        if (faceMask > 0.38) {
          skinPixelCount++;
          faceLumaSum += luma;
        }
        if (skyMask > 0.35) skyPixelCount++;
        if (subjectMask > 0.45) subjectPixelCount++;

        out[p] = Math.round(subjectMask * 255);
        out[p + 1] = Math.round(faceMask * 255);
        out[p + 2] = Math.round(skyMask * 255);
        out[p + 3] = 255;
      }
    }

    this.rawMaskCtx.putImageData(maskOut, 0, 0);

    // Upscale and softly feather onto a 256x256 output canvas (tight feather prevents halo bleed)
    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = MASK_SIZE;
    maskCanvas.height = MASK_SIZE;
    const mCtx = maskCanvas.getContext('2d', { alpha: false });
    mCtx.filter = 'blur(2.5px)';
    mCtx.drawImage(this.rawMaskCanvas, 0, 0, MASK_SIZE, MASK_SIZE);
    mCtx.filter = 'none';

    const totalPixels = SCAN_SIZE * SCAN_SIZE;
    const faceCoverage = skinPixelCount / totalPixels;
    const skyCoverage = skyPixelCount / totalPixels;
    const subjectCoverage = subjectPixelCount / totalPixels;

    const hasFace = faceBoxes.length > 0 || faceCoverage > 0.018;
    const hasSky = skyCoverage > 0.035;
    const hasSubject = subjectCoverage > 0.06;
    const faceMeanLuma = skinPixelCount > 0 ? faceLumaSum / skinPixelCount : 0.45;

    return {
      maskCanvas,
      stats: {
        engine: engineUsed,
        hasFace,
        hasSky,
        hasSubject,
        faceMeanLuma,
        skyCoverage,
        faceBoxes,
        durationMs: Math.round(performance.now() - t0)
      }
    };
  }
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}
