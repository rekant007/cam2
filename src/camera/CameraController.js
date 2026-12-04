/**
 * CameraController.js
 * Manages rear/front getUserMedia camera stream, torch, tap-to-focus/exposure,
 * digital zoom state (1.0x - 5.0x), and 5-frame rapid ImageBitmap burst capture.
 */

import { computeCapped8MPSize, isLowMemoryDevice } from '../engine/LuminaPipelineRunner.js';

export class CameraController {
  constructor(videoElement) {
    this.video = videoElement;
    this.stream = null;
    this.track = null;
    this.facingMode = 'environment';
    this.zoom = 1.0;
    this.torchOn = false;
    this.ready = false;
  }

  async start(facingMode = this.facingMode) {
    this.stop();
    this.facingMode = facingMode;

    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const err = new Error('Camera access requires HTTPS or localhost.');
      err.name = 'InsecureContextError';
      err.code = 'INSECURE_CONTEXT';
      throw err;
    }

    const lowMem = isLowMemoryDevice();
    const attempts = [
      ...(lowMem
        ? []
        : [
            {
              audio: false,
              video: {
                facingMode: { ideal: this.facingMode },
                width: { ideal: 3264 },
                height: { ideal: 2448 }
              }
            }
          ]),
      {
        audio: false,
        video: {
          facingMode: { ideal: this.facingMode },
          width: { ideal: 1920 },
          height: { ideal: 1440 },
          frameRate: { ideal: 30, max: 30 }
        }
      },
      {
        audio: false,
        video: { facingMode: { ideal: this.facingMode } }
      },
      {
        audio: false,
        video: true
      }
    ];

    const fatalErrors = new Set([
      'NotAllowedError',
      'PermissionDeniedError',
      'SecurityError',
      'NotFoundError',
      'DevicesNotFoundError'
    ]);

    let lastErr = null;
    for (let i = 0; i < attempts.length; i++) {
      try {
        this.stream = await navigator.mediaDevices.getUserMedia(attempts[i]);
        lastErr = null;
        break;
      } catch (err) {
        lastErr = err;
        if (fatalErrors.has(err?.name) || i === attempts.length - 1) {
          throw err;
        }
        // Brief pause allows mobile Camera2/AVCapture HAL to release before fallback attempt
        await new Promise((r) => setTimeout(r, 100));
      }
    }

    if (lastErr || !this.stream) {
      throw lastErr || new Error('Unable to acquire camera stream.');
    }

    try {
      this.video.playsInline = true;
      this.video.muted = true;
      this.video.autoplay = true;
      this.video.setAttribute('playsinline', '');
      this.video.setAttribute('muted', '');
      this.video.srcObject = this.stream;

      await this._waitForVideoReady();

      this.track = this.stream.getVideoTracks()[0] || null;
      this.ready = true;

      if (this.torchOn && this.facingMode === 'environment') {
        await this.setTorch(true).catch(() => {});
      }

      return {
        width: this.video.videoWidth,
        height: this.video.videoHeight,
        facingMode: this.facingMode
      };
    } catch (err) {
      this.stop();
      throw err;
    }
  }

  async _waitForVideoReady() {
    if (this.video.readyState < 1) {
      await new Promise((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          this.video.removeEventListener('loadedmetadata', finish);
          this.video.removeEventListener('canplay', finish);
          clearTimeout(timer);
          resolve();
        };
        const timer = setTimeout(finish, 2500);
        this.video.addEventListener('loadedmetadata', finish, { once: true });
        this.video.addEventListener('canplay', finish, { once: true });
      });
    }

    await this.video.play();

    // Some mobile browsers resolve play() slightly before videoWidth/videoHeight populate
    if (this.video.videoWidth === 0) {
      await new Promise((resolve) => {
        let tries = 0;
        const poll = () => {
          if (this.video.videoWidth > 0 || tries++ >= 20) {
            resolve();
            return;
          }
          setTimeout(poll, 50);
        };
        poll();
      });
    }
  }

  stop() {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.video) {
      this.video.pause();
      this.video.srcObject = null;
    }
    this.track = null;
    this.ready = false;
  }

  async switchCamera() {
    const next = this.facingMode === 'environment' ? 'user' : 'environment';
    this.torchOn = false;
    return this.start(next);
  }

  setZoom(zoomValue) {
    this.zoom = Math.max(1.0, Math.min(5.0, zoomValue));
    return this.zoom;
  }

  async setTorch(enabled) {
    this.torchOn = Boolean(enabled);
    if (!this.track || this.facingMode !== 'environment') return false;

    const caps = typeof this.track.getCapabilities === 'function' ? this.track.getCapabilities() : {};
    if (!caps.torch) {
      this.torchOn = false;
      return false;
    }

    await this.track.applyConstraints({ advanced: [{ torch: this.torchOn }] });
    return true;
  }

  /**
   * Best-effort hardware tap-to-focus & exposure point.
   */
  async setFocusAndExposure(nx, ny, ev = 0) {
    if (!this.track || typeof this.track.applyConstraints !== 'function') return;
    const caps = typeof this.track.getCapabilities === 'function' ? this.track.getCapabilities() : {};
    const advanced = [];

    if (caps.focusMode && caps.focusMode.includes('single-shot')) {
      advanced.push({ focusMode: 'single-shot', pointsOfInterest: [{ x: nx, y: ny }] });
    } else if (caps.pointsOfInterest) {
      advanced.push({ pointsOfInterest: [{ x: nx, y: ny }] });
    }

    if (caps.exposureCompensation && typeof caps.exposureCompensation.min === 'number') {
      const clampedEv = Math.max(
        caps.exposureCompensation.min,
        Math.min(caps.exposureCompensation.max, ev)
      );
      advanced.push({ exposureCompensation: clampedEv });
    }

    if (advanced.length > 0) {
      await this.track.applyConstraints({ advanced }).catch(() => {});
    }
  }

  async _grabVideoFrame(width, height, needsResize) {
    if (needsResize) {
      try {
        return await createImageBitmap(this.video, { resizeWidth: width, resizeHeight: height, resizeQuality: 'high' });
      } catch {
        // Fallback if resize options on HTMLVideoElement are rejected
      }
    }

    try {
      return await createImageBitmap(this.video);
    } catch {
      // Fallback for mobile browsers/WebViews that reject createImageBitmap(HTMLVideoElement)
      const c = document.createElement('canvas');
      c.width = width;
      c.height = height;
      const ctx = c.getContext('2d', { alpha: false });
      ctx.drawImage(this.video, 0, 0, width, height);
      try {
        const bmp = await createImageBitmap(c);
        c.width = 0;
        c.height = 0;
        return bmp;
      } catch {
        return c;
      }
    }
  }

  /**
   * Capture consecutive ImageBitmaps (~50ms apart), capped at 8MP (or 1920x1440 on 4GB phones).
   * @param {number} count
   * @param {number} intervalMs
   * @param {(step: number, total: number) => void} onProgress
   * @returns {Promise<(ImageBitmap|HTMLCanvasElement)[]>}
   */
  async captureBurst(count = 5, intervalMs = 50, onProgress = null) {
    if (!this.ready) {
      throw new Error('Camera is not active.');
    }

    if (this.video.readyState < 2 || this.video.videoWidth === 0) {
      await new Promise((resolve) => {
        let tries = 0;
        const poll = () => {
          if ((this.video.readyState >= 2 && this.video.videoWidth > 0) || tries++ >= 12) {
            resolve();
            return;
          }
          setTimeout(poll, 45);
        };
        poll();
      });
    }

    if (this.video.readyState < 2 || this.video.videoWidth === 0) {
      throw new Error('Camera video stream is not ready.');
    }

    const vw = this.video.videoWidth;
    const vh = this.video.videoHeight;
    const { width, height } = computeCapped8MPSize(vw, vh);
    const needsResize = vw !== width || vh !== height;

    const bitmaps = [];
    try {
      for (let i = 0; i < count; i++) {
        try {
          const frame = await this._grabVideoFrame(width, height, needsResize);
          bitmaps.push(frame);
        } catch (frameErr) {
          // If at least one frame succeeded, proceed with what was captured instead of failing the shot
          if (bitmaps.length > 0) break;
          throw frameErr;
        }

        if (onProgress) onProgress(i + 1, count);
        if (i < count - 1) {
          await new Promise((resolve) => setTimeout(resolve, intervalMs));
        }
      }
      return bitmaps;
    } catch (err) {
      for (const b of bitmaps) {
        if (b && typeof b.close === 'function') b.close();
        else if (b && 'width' in b) { b.width = 0; b.height = 0; }
      }
      throw err;
    }
  }
}
