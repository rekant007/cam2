import { LuminaPreviewEngine, LuminaSteadyCoreEngine } from './lumina-steadycore.js';
import { SemanticMasker } from './semantic-masker.js';

const MODES = ['PHOTO', 'PORTRAIT', 'NIGHT', 'PRO', 'DOC'];
const MODE_META = {
  PHOTO: { label: 'LUMINA STEADYCORE OIS', burst: 2, intervalMs: 35 },
  PORTRAIT: { label: 'ZEISS BOKEH OIS', burst: 1, intervalMs: 0 },
  NIGHT: { label: 'NIGHT STEADYCORE 3x', burst: 3, intervalMs: 55 },
  PRO: { label: 'PRO MANUAL OIS', burst: 1, intervalMs: 0 },
  DOC: { label: 'DOC SCAN OIS', burst: 1, intervalMs: 0 }
};

const PROFILES = ['LUMINA TRUE', 'VIVID HDR', 'CINE PORTRAIT'];
const TIMER_OPTIONS = [0, 3, 10];
const MAX_CAPTURE_DIM = 1920;

class LuminaCameraApp {
  constructor() {
    this.video = document.getElementById('cameraVideo');
    this.previewCanvas = document.getElementById('previewCanvas');
    this.viewfinderStage = document.getElementById('viewfinderStage');
    this.gridOverlay = document.getElementById('gridOverlay');
    this.focusReticle = document.getElementById('focusReticle');
    this.sunSliderWrap = document.getElementById('sunSliderWrap');
    this.sunHandle = document.getElementById('sunHandle');
    this.evReadout = document.getElementById('evReadout');
    this.portraitBadge = document.getElementById('portraitBadge');
    this.portraitBadgeText = document.getElementById('portraitBadgeText');
    this.countdownOverlay = document.getElementById('countdownOverlay');
    this.countdownNumber = document.getElementById('countdownNumber');
    this.processingOverlay = document.getElementById('processingOverlay');
    this.processingLabel = document.getElementById('processingLabel');
    this.screenFlash = document.getElementById('screenFlash');
    this.cameraFallback = document.getElementById('cameraFallback');
    this.fallbackMsg = document.getElementById('fallbackMsg');

    this.btnFlash = document.getElementById('btnFlash');
    this.flashBadge = document.getElementById('flashBadge');
    this.statusText = document.getElementById('statusText');
    this.btnGrid = document.getElementById('btnGrid');
    this.btnTimer = document.getElementById('btnTimer');
    this.timerBadge = document.getElementById('timerBadge');

    this.proPanel = document.getElementById('proPanel');
    this.proEv = document.getElementById('proEv');
    this.proWb = document.getElementById('proWb');
    this.proCtr = document.getElementById('proCtr');
    this.proShp = document.getElementById('proShp');
    this.valProEv = document.getElementById('valProEv');
    this.valProWb = document.getElementById('valProWb');
    this.valProCtr = document.getElementById('valProCtr');
    this.valProShp = document.getElementById('valProShp');
    this.btnProReset = document.getElementById('btnProReset');

    this.profileBar = document.getElementById('profileBar');
    this.profileButtons = Array.from(this.profileBar.querySelectorAll('.profile-pill'));

    this.modeWheel = document.getElementById('modeWheel');
    this.modeTrack = document.getElementById('modeTrack');
    this.modeButtons = Array.from(this.modeTrack.querySelectorAll('.mode-item'));

    this.btnGallery = document.getElementById('btnGallery');
    this.thumbImg = document.getElementById('thumbImg');
    this.thumbPlaceholder = document.getElementById('thumbPlaceholder');
    this.btnShutter = document.getElementById('btnShutter');
    this.shutterRingCircle = document.getElementById('shutterRingCircle');
    this.btnSwitchCam = document.getElementById('btnSwitchCam');
    this.fileInput = document.getElementById('fileInput');
    this.btnRetryCamera = document.getElementById('btnRetryCamera');
    this.btnFallbackImport = document.getElementById('btnFallbackImport');

    // Review Modal
    this.reviewModal = document.getElementById('reviewModal');
    this.btnRetake = document.getElementById('btnRetake');
    this.btnShare = document.getElementById('btnShare');
    this.reviewMeta = document.getElementById('reviewMeta');
    this.tagAfter = document.getElementById('tagAfter');
    this.compareStage = document.getElementById('compareStage');
    this.compareViewport = document.getElementById('compareViewport');
    this.imgBefore = document.getElementById('imgBefore');
    this.imgAfter = document.getElementById('imgAfter');
    this.splitDivider = document.getElementById('splitDivider');
    this.splitHandle = document.getElementById('splitHandle');
    this.btnSaveHD = document.getElementById('btnSaveHD');
    this.toastEl = document.getElementById('toast');

    // State
    this.modeIndex = 0;
    this.profileIndex = 0; // 0=LUMINA TRUE, 1=VIVID HDR, 2=CINE PORTRAIT
    this.facingMode = 'environment';
    this.stream = null;
    this.videoTrack = null;
    this.flashOn = false;
    this.gridOn = false;
    this.timerIdx = 0;
    this.isCapturing = false;
    this.cameraReady = false;

    this.focusX = 0.5;
    this.focusY = 0.42;
    this.evOffset = 0.0;
    this.proParams = { ev: 0.0, wb: 0.0, contrast: 1.0, sharpness: 1.0 };
    this.focusFadeTimer = null;

    // Engines
    this.semanticMasker = new SemanticMasker();
    this.detectedFaces = [];
    this.lastFaceCheck = 0;
    this.faceCanvas = document.createElement('canvas');

    this.previewEngine = new LuminaPreviewEngine(this.previewCanvas);
    this.steadyCoreEngine = new LuminaSteadyCoreEngine();
    this.rafId = null;

    this.currentReview = null;
    this.lastThumbUrl = null;
    this.splitPercent = 50;
    this.toastTimer = null;

    this._init();
  }

  _init() {
    this._bindEvents();
    this._updateModeUI(0, false);
    this._setProfile(0);
    this._registerServiceWorker();
    this.startCamera();
  }

  async _registerServiceWorker() {
    if ('serviceWorker' in navigator) {
      try {
        await navigator.serviceWorker.register('./sw.js');
      } catch (err) {
        console.warn('Service worker registration skipped:', err);
      }
    }
  }

  async startCamera() {
    this.stopCamera();
    this.cameraFallback.classList.add('hidden');

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this._showCameraFallback('Camera API requires HTTPS or localhost. You can still test Lumina SteadyCore on any gallery photo.');
      return;
    }

    const constraints = {
      audio: false,
      video: {
        facingMode: { ideal: this.facingMode },
        width: { ideal: 1920 },
        height: { ideal: 1440 }
      }
    };

    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
      this.video.srcObject = this.stream;
      await this.video.play();

      this.videoTrack = this.stream.getVideoTracks()[0] || null;
      this.cameraReady = true;
      this._syncFlashCapability();
      this._startPreviewLoop();
    } catch (err) {
      console.warn('Camera start error:', err);
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: this.facingMode }
        });
        this.video.srcObject = this.stream;
        await this.video.play();
        this.videoTrack = this.stream.getVideoTracks()[0] || null;
        this.cameraReady = true;
        this._syncFlashCapability();
        this._startPreviewLoop();
      } catch (fallbackErr) {
        this.cameraReady = false;
        this._showCameraFallback(
          fallbackErr.name === 'NotAllowedError'
            ? 'Camera permission was denied. Enable it in browser settings or enhance a photo from your gallery.'
            : 'No live camera detected. You can test Lumina SteadyCore Semantic HDR on any gallery photo.'
        );
      }
    }
  }

  stopCamera() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.videoTrack = null;
    this.cameraReady = false;
  }

  _showCameraFallback(msg) {
    this.fallbackMsg.textContent = msg;
    this.cameraFallback.classList.remove('hidden');
  }

  _syncFlashCapability() {
    if (!this.videoTrack) return;
    const caps = typeof this.videoTrack.getCapabilities === 'function' ? this.videoTrack.getCapabilities() : {};
    if (this.facingMode === 'environment' && caps.torch && this.flashOn) {
      this.videoTrack.applyConstraints({ advanced: [{ torch: true }] }).catch(() => {});
    }
  }

  _startPreviewLoop() {
    const tick = (now) => {
      if (!this.cameraReady) return;
      if (this.reviewModal.classList.contains('hidden')) {
        const isPro = this.modeIndex === 3;
        const effectiveEv = isPro ? this.proParams.ev : this.evOffset;
        this.previewEngine.renderFrame(this.video, {
          modeIndex: this.modeIndex,
          profileIndex: this.profileIndex,
          ev: effectiveEv,
          wb: isPro ? this.proParams.wb : 0.0,
          contrast: isPro ? this.proParams.contrast : 1.0,
          sharpness: isPro ? this.proParams.sharpness : 1.0,
          mirror: this.facingMode === 'user',
          focusX: this.focusX,
          focusY: this.focusY
        });

        if (this.modeIndex === 1 && this.semanticMasker.nativeFaceDetector && now - this.lastFaceCheck > 450) {
          this.lastFaceCheck = now;
          this._detectFacesLightweight();
        }
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  async _detectFacesLightweight() {
    const detector = this.semanticMasker.nativeFaceDetector;
    if (!detector || this.video.readyState < 2 || this.video.videoWidth === 0) return;
    const vw = this.video.videoWidth;
    const vh = this.video.videoHeight;
    const w = 240;
    const h = Math.max(2, Math.round((vh / vw) * w));
    if (this.faceCanvas.width !== w || this.faceCanvas.height !== h) {
      this.faceCanvas.width = w;
      this.faceCanvas.height = h;
    }
    const ctx = this.faceCanvas.getContext('2d', { willReadFrequently: false });
    ctx.save();
    if (this.facingMode === 'user') {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(this.video, 0, 0, w, h);
    ctx.restore();

    try {
      const faces = await detector.detect(this.faceCanvas);
      this.detectedFaces = faces.slice(0, 4).map((f) => {
        const b = f.boundingBox;
        return {
          cx: (b.x + b.width * 0.5) / w,
          cy: (b.y + b.height * 0.5) / h,
          rx: (b.width * 0.5) / w,
          ry: (b.height * 0.5) / h
        };
      });
      this.portraitBadgeText.textContent =
        this.detectedFaces.length > 0 ? `ZEISS PORTRAIT • ${this.detectedFaces.length} FACE LOCKED` : 'NATURAL LIGHT • TAP SUBJECT';
    } catch {
      // Ignore transient face errors
    }
  }

  _bindEvents() {
    this.btnFlash.addEventListener('click', () => this._toggleFlash());
    this.btnGrid.addEventListener('click', () => this._toggleGrid());
    this.btnTimer.addEventListener('click', () => this._cycleTimer());

    this.btnShutter.addEventListener('click', () => this._handleShutterPress());
    this.btnSwitchCam.addEventListener('click', () => this._switchCamera());

    this.btnGallery.addEventListener('click', () => {
      if (this.currentReview) {
        this.reviewModal.classList.remove('hidden');
      } else {
        this.fileInput.click();
      }
    });
    this.btnFallbackImport.addEventListener('click', () => this.fileInput.click());
    this.btnRetryCamera.addEventListener('click', () => this.startCamera());
    this.fileInput.addEventListener('change', (e) => this._handleImportedFile(e));

    this.profileButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.profile);
        this._setProfile(idx);
        navigator.vibrate?.(6);
      });
    });

    this.modeButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.index);
        this._setMode(idx);
      });
    });

    this._bindModeWheelSwipe();
    this._bindViewfinderGestures();
    this._bindProSliders();
    this._bindReviewModal();
  }

  _setProfile(idx) {
    this.profileIndex = idx;
    this.profileButtons.forEach((btn, i) => {
      const active = i === idx;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-checked', String(active));
    });
  }

  _bindModeWheelSwipe() {
    let startX = 0;
    let dragging = false;
    this.modeWheel.addEventListener('pointerdown', (e) => {
      startX = e.clientX;
      dragging = true;
    });
    this.modeWheel.addEventListener('pointerup', (e) => {
      if (!dragging) return;
      dragging = false;
      const dx = e.clientX - startX;
      if (Math.abs(dx) > 28) {
        const next = dx < 0 ? this.modeIndex + 1 : this.modeIndex - 1;
        this._setMode(Math.max(0, Math.min(MODES.length - 1, next)));
      }
    });
  }

  _bindViewfinderGestures() {
    let startX = 0;
    let startY = 0;
    let startEv = 0;
    let mode = null;

    this.viewfinderStage.addEventListener('pointerdown', (e) => {
      if (!this.cameraReady || this.isCapturing) return;
      if (e.target.closest('.camera-fallback')) return;

      startX = e.clientX;
      startY = e.clientY;
      startEv = this.modeIndex === 3 ? this.proParams.ev : this.evOffset;
      mode = e.target.closest('#sunSliderWrap') ? 'ev' : null;
    });

    this.viewfinderStage.addEventListener('pointermove', (e) => {
      if (!this.cameraReady || startX === 0) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;

      if (!mode && (Math.abs(dx) > 12 || Math.abs(dy) > 12)) {
        if (Math.abs(dy) > Math.abs(dx) * 1.15 && !this.focusReticle.classList.contains('hidden')) {
          mode = 'ev';
        } else if (Math.abs(dx) > Math.abs(dy) * 1.35) {
          mode = 'swipe';
        }
      }

      if (mode === 'ev') {
        const deltaEv = (-dy / 140) * 2.0;
        const clamped = Math.max(-2.0, Math.min(2.0, Math.round((startEv + deltaEv) * 10) / 10));
        this._setEV(clamped);
        this._refreshFocusFade();
      }
    });

    const onPointerEnd = (e) => {
      if (startX === 0) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;

      if (mode === 'swipe' && Math.abs(dx) > 46) {
        const next = dx < 0 ? this.modeIndex + 1 : this.modeIndex - 1;
        this._setMode(Math.max(0, Math.min(MODES.length - 1, next)));
      } else if (!mode && Math.hypot(dx, dy) < 12) {
        this._triggerTapToFocus(e.clientX, e.clientY);
      }

      startX = 0;
      startY = 0;
      mode = null;
    };

    this.viewfinderStage.addEventListener('pointerup', onPointerEnd);
    this.viewfinderStage.addEventListener('pointercancel', onPointerEnd);
  }

  _triggerTapToFocus(clientX, clientY) {
    const rect = this.viewfinderStage.getBoundingClientRect();
    const localX = Math.max(38, Math.min(rect.width - 38, clientX - rect.left));
    const localY = Math.max(38, Math.min(rect.height - 38, clientY - rect.top));

    this.focusReticle.style.left = `${localX}px`;
    this.focusReticle.style.top = `${localY}px`;
    this.focusReticle.classList.toggle('flip-sun', localX > rect.width - 125);
    this.focusReticle.classList.remove('hidden', 'dimmed');

    const box = this.focusReticle.querySelector('.focus-box');
    box.style.animation = 'none';
    void box.offsetWidth;
    box.style.animation = '';

    const uv = this._clientToVideoUV(clientX, clientY);
    this.focusX = uv.x;
    this.focusY = uv.y;

    if (this.videoTrack && typeof this.videoTrack.applyConstraints === 'function') {
      const caps = typeof this.videoTrack.getCapabilities === 'function' ? this.videoTrack.getCapabilities() : {};
      if (caps.focusMode && caps.focusMode.includes('single-shot')) {
        this.videoTrack
          .applyConstraints({
            advanced: [{ focusMode: 'single-shot', pointsOfInterest: [{ x: uv.x, y: uv.y }] }]
          })
          .catch(() => {});
      }
    }

    this._setEV(this.modeIndex === 3 ? this.proParams.ev : this.evOffset);
    this._refreshFocusFade();
    navigator.vibrate?.(6);
  }

  _clientToVideoUV(clientX, clientY) {
    const rect = this.previewCanvas.getBoundingClientRect();
    const vw = this.previewCanvas.width || rect.width;
    const vh = this.previewCanvas.height || rect.height;
    const viewRatio = rect.width / rect.height;
    const videoRatio = vw / vh;

    let nx = (clientX - rect.left) / rect.width;
    let ny = (clientY - rect.top) / rect.height;

    if (videoRatio > viewRatio) {
      const visibleFrac = viewRatio / videoRatio;
      nx = (nx - 0.5) * visibleFrac + 0.5;
    } else {
      const visibleFrac = videoRatio / viewRatio;
      ny = (ny - 0.5) * visibleFrac + 0.5;
    }

    return {
      x: Math.max(0.05, Math.min(0.95, nx)),
      y: Math.max(0.05, Math.min(0.95, ny))
    };
  }

  _setEV(ev) {
    this.evOffset = ev;
    if (this.modeIndex === 3) {
      this.proParams.ev = ev;
      this.proEv.value = String(ev);
      this.valProEv.textContent = (ev > 0 ? '+' : '') + ev.toFixed(1);
    }
    const pct = ((2.0 - ev) / 4.0) * 100;
    this.sunHandle.style.top = `${pct}%`;
    this.evReadout.textContent = `${ev > 0 ? '+' : ''}${ev.toFixed(1)} EV`;
  }

  _refreshFocusFade() {
    clearTimeout(this.focusFadeTimer);
    this.focusReticle.classList.remove('dimmed');
    this.focusFadeTimer = setTimeout(() => {
      this.focusReticle.classList.add('dimmed');
    }, 2400);
  }

  _bindProSliders() {
    const syncPro = () => {
      this.proParams.ev = parseFloat(this.proEv.value);
      this.proParams.wb = parseFloat(this.proWb.value);
      this.proParams.contrast = parseFloat(this.proCtr.value);
      this.proParams.sharpness = parseFloat(this.proShp.value);

      this.valProEv.textContent = (this.proParams.ev > 0 ? '+' : '') + this.proParams.ev.toFixed(1);
      this.valProWb.textContent = (this.proParams.wb > 0 ? '+' : '') + this.proParams.wb.toFixed(2);
      this.valProCtr.textContent = this.proParams.contrast.toFixed(2);
      this.valProShp.textContent = this.proParams.sharpness.toFixed(2);

      const pct = ((2.0 - this.proParams.ev) / 4.0) * 100;
      this.sunHandle.style.top = `${pct}%`;
      this.evReadout.textContent = `${this.proParams.ev > 0 ? '+' : ''}${this.proParams.ev.toFixed(1)} EV`;
    };

    [this.proEv, this.proWb, this.proCtr, this.proShp].forEach((el) => {
      el.addEventListener('input', syncPro);
    });

    this.btnProReset.addEventListener('click', () => {
      this.proEv.value = '0';
      this.proWb.value = '0';
      this.proCtr.value = '1.0';
      this.proShp.value = '1.0';
      this.evOffset = 0;
      syncPro();
    });
  }

  _setMode(idx) {
    if (idx === this.modeIndex) return;
    navigator.vibrate?.(8);
    this._updateModeUI(idx, true);
  }

  _updateModeUI(idx, animate = true) {
    this.modeIndex = idx;
    const modeName = MODES[idx];
    const meta = MODE_META[modeName];

    this.statusText.textContent = meta.label;
    this.proPanel.classList.toggle('hidden', modeName !== 'PRO');
    this.portraitBadge.classList.toggle('hidden', modeName !== 'PORTRAIT');

    this.modeButtons.forEach((btn, i) => {
      btn.classList.toggle('active', i === idx);
    });

    const offsetPx = (2 - idx) * 72;
    this.modeTrack.style.transition = animate ? '' : 'none';
    this.modeTrack.style.transform = `translateX(${offsetPx}px)`;
    if (!animate) {
      void this.modeTrack.offsetWidth;
      this.modeTrack.style.transition = '';
    }
  }

  _toggleFlash() {
    this.flashOn = !this.flashOn;
    this.btnFlash.classList.toggle('active', this.flashOn);
    this.flashBadge.textContent = this.flashOn ? 'ON' : 'OFF';

    if (this.videoTrack && this.facingMode === 'environment') {
      this.videoTrack.applyConstraints({ advanced: [{ torch: this.flashOn }] }).catch(() => {
        if (this.flashOn) this._showToast('Torch not supported on this lens');
      });
    }
  }

  _toggleGrid() {
    this.gridOn = !this.gridOn;
    this.btnGrid.classList.toggle('active', this.gridOn);
    this.btnGrid.setAttribute('aria-pressed', String(this.gridOn));
    this.gridOverlay.classList.toggle('hidden', !this.gridOn);
  }

  _cycleTimer() {
    this.timerIdx = (this.timerIdx + 1) % TIMER_OPTIONS.length;
    const sec = TIMER_OPTIONS[this.timerIdx];
    this.btnTimer.classList.toggle('active', sec > 0);
    this.timerBadge.textContent = sec > 0 ? `${sec}s` : 'OFF';
  }

  async _switchCamera() {
    if (this.isCapturing) return;
    this.btnSwitchCam.classList.add('spinning');
    setTimeout(() => this.btnSwitchCam.classList.remove('spinning'), 380);
    this.facingMode = this.facingMode === 'environment' ? 'user' : 'environment';
    this.detectedFaces = [];
    await this.startCamera();
  }

  async _handleShutterPress() {
    if (this.isCapturing) return;
    if (!this.cameraReady) {
      this.fileInput.click();
      return;
    }

    const timerSec = TIMER_OPTIONS[this.timerIdx];
    if (timerSec > 0) {
      await this._runCountdown(timerSec);
    }

    await this._captureAndProcess();
  }

  _runCountdown(seconds) {
    return new Promise((resolve) => {
      let remaining = seconds;
      this.countdownOverlay.classList.remove('hidden');

      const step = () => {
        this.countdownNumber.textContent = String(remaining);
        this.countdownNumber.style.animation = 'none';
        void this.countdownNumber.offsetWidth;
        this.countdownNumber.style.animation = '';
        navigator.vibrate?.(10);

        if (remaining <= 1) {
          setTimeout(() => {
            this.countdownOverlay.classList.add('hidden');
            resolve();
          }, 900);
        } else {
          remaining -= 1;
          setTimeout(step, 1000);
        }
      };
      step();
    });
  }

  _setShutterProgress(fraction) {
    const circumference = 238.76;
    this.shutterRingCircle.style.strokeDashoffset = String(circumference * (1 - fraction));
  }

  async _captureAndProcess() {
    this.isCapturing = true;
    this.btnShutter.classList.add('capturing');
    navigator.vibrate?.(15);

    const modeName = MODES[this.modeIndex];
    const meta = MODE_META[modeName];
    const burstCanvases = [];
    let semanticResult = null;

    try {
      if (this.flashOn && this.facingMode === 'user') {
        this.screenFlash.classList.remove('hidden');
        await new Promise((r) => setTimeout(r, 90));
      }

      this.processingOverlay.classList.remove('hidden');
      this.processingLabel.textContent =
        meta.burst === 3 ? 'Night SteadyCore 3x...' : meta.burst === 2 ? 'SteadyCore OIS Burst...' : 'Semantic Masking...';

      const vw = this.video.videoWidth;
      const vh = this.video.videoHeight;
      const scale = Math.min(1, MAX_CAPTURE_DIM / Math.max(vw, vh));
      const targetW = Math.max(2, Math.round(vw * scale) & ~1);
      const targetH = Math.max(2, Math.round(vh * scale) & ~1);

      for (let i = 0; i < meta.burst; i++) {
        this._setShutterProgress((i + 1) / meta.burst);
        const frameCanvas = document.createElement('canvas');
        frameCanvas.width = targetW;
        frameCanvas.height = targetH;
        const ctx = frameCanvas.getContext('2d', { alpha: false });

        ctx.save();
        if (this.facingMode === 'user') {
          ctx.translate(targetW, 0);
          ctx.scale(-1, 1);
        }
        ctx.drawImage(this.video, 0, 0, targetW, targetH);
        ctx.restore();
        burstCanvases.push(frameCanvas);

        if (i < meta.burst - 1 && meta.intervalMs > 0) {
          await new Promise((r) => setTimeout(r, meta.intervalMs));
        }
      }

      this.screenFlash.classList.add('hidden');
      this.processingLabel.textContent = 'Multi-Layer WebGL2...';

      // Fast 256x256 Semantic Masking (Face/Skin + Subject + Sky)
      semanticResult = await this.semanticMasker.generateMasks(burstCanvases[0], {
        focusX: this.focusX,
        focusY: this.focusY,
        preDetectedFaces: this.detectedFaces
      });

      const rawBlob = await new Promise((resolve) =>
        burstCanvases[0].toBlob((b) => resolve(b), 'image/jpeg', 0.92)
      );

      const isPro = this.modeIndex === 3;
      const result = await this.steadyCoreEngine.processShot(burstCanvases, semanticResult, {
        modeIndex: this.modeIndex,
        profileIndex: this.profileIndex,
        ev: isPro ? this.proParams.ev : this.evOffset,
        wb: isPro ? this.proParams.wb : 0.0,
        contrast: isPro ? this.proParams.contrast : 1.0,
        sharpness: isPro ? this.proParams.sharpness : 1.0,
        focusX: this.focusX,
        focusY: this.focusY,
        faceBoxes: this.detectedFaces
      });

      this._openReviewModal(rawBlob, result);
    } catch (err) {
      console.error('Capture failed:', err);
      this._showToast('Processing error — please try again');
    } finally {
      // Immediate low-RAM cleanup of burst canvases & 256x256 mask buffer
      for (const c of burstCanvases) {
        c.width = 0;
        c.height = 0;
      }
      burstCanvases.length = 0;
      if (semanticResult?.maskCanvas) {
        semanticResult.maskCanvas.width = 0;
        semanticResult.maskCanvas.height = 0;
      }
      this.screenFlash.classList.add('hidden');
      this.processingOverlay.classList.add('hidden');
      this.btnShutter.classList.remove('capturing');
      this._setShutterProgress(0);
      this.isCapturing = false;
    }
  }

  async _handleImportedFile(e) {
    const file = e.target.files?.[0];
    this.fileInput.value = '';
    if (!file) return;

    this.processingOverlay.classList.remove('hidden');
    this.processingLabel.textContent = 'Semantic Analysis...';

    let bitmap = null;
    let semanticResult = null;
    const tempCanvas = document.createElement('canvas');

    try {
      bitmap = await createImageBitmap(file);
      const scale = Math.min(1, MAX_CAPTURE_DIM / Math.max(bitmap.width, bitmap.height));
      const w = Math.max(2, Math.round(bitmap.width * scale) & ~1);
      const h = Math.max(2, Math.round(bitmap.height * scale) & ~1);

      tempCanvas.width = w;
      tempCanvas.height = h;
      const ctx = tempCanvas.getContext('2d', { alpha: false });
      ctx.drawImage(bitmap, 0, 0, w, h);
      bitmap.close();
      bitmap = null;

      semanticResult = await this.semanticMasker.generateMasks(tempCanvas, {
        focusX: 0.5,
        focusY: 0.42
      });

      this.processingLabel.textContent = 'SteadyCore WebGL2...';
      const rawBlob = await new Promise((resolve) => tempCanvas.toBlob((b) => resolve(b), 'image/jpeg', 0.92));

      const isPro = this.modeIndex === 3;
      const result = await this.steadyCoreEngine.processShot([tempCanvas], semanticResult, {
        modeIndex: this.modeIndex,
        profileIndex: this.profileIndex,
        ev: isPro ? this.proParams.ev : this.evOffset,
        wb: isPro ? this.proParams.wb : 0.0,
        contrast: isPro ? this.proParams.contrast : 1.0,
        sharpness: isPro ? this.proParams.sharpness : 1.0,
        focusX: 0.5,
        focusY: 0.42,
        faceBoxes: semanticResult.stats.faceBoxes
      });

      this._openReviewModal(rawBlob, result);
    } catch (err) {
      console.error('Import enhance failed:', err);
      this._showToast('Could not load that image');
    } finally {
      if (bitmap) bitmap.close();
      tempCanvas.width = 0;
      tempCanvas.height = 0;
      if (semanticResult?.maskCanvas) {
        semanticResult.maskCanvas.width = 0;
        semanticResult.maskCanvas.height = 0;
      }
      this.processingOverlay.classList.add('hidden');
    }
  }

  _formatSemanticTelemetry(result) {
    const stats = result.semanticStats || {};
    const layers = [];
    if (stats.hasFace) layers.push('Face');
    else if (stats.hasSubject) layers.push('Subject');
    if (stats.hasSky) layers.push('Sky');

    const maskLabel =
      layers.length > 0 ? `${layers.join(' + ')} ${layers.length > 1 ? 'Masks' : 'Mask'} Active` : 'Scene Clarity Active';

    const oisLabel = `OIS Lock: ${(result.oisLockPx ?? 0).toFixed(1)}px`;
    return `${oisLabel} • ${maskLabel} • ${result.durationMs}ms`;
  }

  _openReviewModal(rawBlob, result) {
    this._disposeReviewUrls();

    const rawUrl = URL.createObjectURL(rawBlob);
    const enhancedUrl = URL.createObjectURL(result.blob);

    this.currentReview = {
      rawUrl,
      enhancedUrl,
      blob: result.blob,
      width: result.width,
      height: result.height
    };

    if (this.lastThumbUrl) URL.revokeObjectURL(this.lastThumbUrl);
    this.lastThumbUrl = URL.createObjectURL(result.blob);
    this.thumbImg.src = this.lastThumbUrl;
    this.thumbImg.classList.remove('hidden');
    this.thumbPlaceholder.classList.add('hidden');

    this.imgBefore.src = rawUrl;
    this.imgAfter.src = enhancedUrl;
    this.tagAfter.textContent = PROFILES[this.profileIndex];
    this.reviewMeta.textContent = this._formatSemanticTelemetry(result);

    this.btnShare.classList.toggle('hidden', !navigator.canShare);

    this._setSplitPercent(50);
    this.reviewModal.classList.remove('hidden');
  }

  _disposeReviewUrls() {
    if (this.currentReview) {
      URL.revokeObjectURL(this.currentReview.rawUrl);
      URL.revokeObjectURL(this.currentReview.enhancedUrl);
      this.imgBefore.removeAttribute('src');
      this.imgAfter.removeAttribute('src');
      this.currentReview = null;
    }
  }

  _bindReviewModal() {
    this.btnRetake.addEventListener('click', () => {
      this.reviewModal.classList.add('hidden');
      this._disposeReviewUrls();
    });

    this.btnSaveHD.addEventListener('click', () => this._downloadPhoto());
    this.btnShare.addEventListener('click', () => this._sharePhoto());

    let dragging = false;
    const updateFromClientX = (clientX) => {
      const rect = this.compareStage.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
      this._setSplitPercent(pct);
    };

    this.compareViewport.addEventListener('pointerdown', (e) => {
      dragging = true;
      updateFromClientX(e.clientX);
    });
    window.addEventListener('pointermove', (e) => {
      if (dragging) updateFromClientX(e.clientX);
    });
    window.addEventListener('pointerup', () => {
      dragging = false;
    });
    window.addEventListener('pointercancel', () => {
      dragging = false;
    });
  }

  _setSplitPercent(pct) {
    this.splitPercent = pct;
    const clip = `inset(0 0 0 ${pct}%)`;
    this.imgAfter.style.clipPath = clip;
    this.imgAfter.style.webkitClipPath = clip;
    this.splitDivider.style.left = `${pct}%`;
    this.splitHandle.setAttribute('aria-valuenow', String(Math.round(pct)));
  }

  _buildFilename() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
    return `LUMINA_${stamp}.jpg`;
  }

  _downloadPhoto() {
    if (!this.currentReview) return;
    const link = document.createElement('a');
    link.href = this.currentReview.enhancedUrl;
    link.download = this._buildFilename();
    document.body.appendChild(link);
    link.click();
    link.remove();
    this._showToast('Saved HD Photo');
  }

  async _sharePhoto() {
    if (!this.currentReview || !navigator.share) return;
    try {
      const file = new File([this.currentReview.blob], this._buildFilename(), { type: 'image/jpeg' });
      if (navigator.canShare && navigator.canShare({ files: [file] })) {
        await navigator.share({
          files: [file],
          title: 'Lumina SteadyCore Photo'
        });
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        this._downloadPhoto();
      }
    }
  }

  _showToast(message) {
    clearTimeout(this.toastTimer);
    this.toastEl.textContent = message;
    this.toastEl.classList.remove('hidden');
    this.toastTimer = setTimeout(() => {
      this.toastEl.classList.add('hidden');
    }, 2300);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  new LuminaCameraApp();
});
