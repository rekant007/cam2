/**
 * src/ui/App.js
 * LuminaCam Pro Camera UI & 60 FPS WebGL2 Live Viewfinder Orchestrator.
 * Unifies 5 Camera Modes (PHOTO, PORTRAIT, NIGHT, PRO, DOC) +
 * 4 Color Science Profiles (NATURAL, IPHONE, LEICA, ZEISS).
 */

import { CameraController } from '../camera/CameraController.js';
import { SharpnessScorer } from '../engine/SharpnessScorer.js';
import { LuminaPipelineRunner, computeCapped8MPSize, isLowMemoryDevice } from '../engine/LuminaPipelineRunner.js';

const MODES = [
  { id: 0, name: 'PHOTO', burstCount: 5 },
  { id: 1, name: 'PORTRAIT', burstCount: 3 },
  { id: 2, name: 'NIGHT', burstCount: 5 },
  { id: 3, name: 'PRO', burstCount: 3 },
  { id: 4, name: 'DOC', burstCount: 3 }
];

const PROFILES = [
  { id: 0, short: 'NATURAL', full: 'NATURAL' },
  { id: 1, short: 'IPHONE', full: 'IPHONE PHOTONIC' },
  { id: 2, short: 'LEICA', full: 'LEICA AUTHENTIC' },
  { id: 3, short: 'ZEISS', full: 'VIVO ZEISS' }
];

const TIMER_OPTIONS = [0, 3, 10];

class LivePreviewRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = null;
    this.program = null;
    this.vao = null;
    this.videoTex = null;
    this.uniforms = null;
    this.texW = 0;
    this.texH = 0;
    this.contextLost = false;
    this.sources = null;

    this.canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.contextLost = true;
      this.program = null;
      this.videoTex = null;
    });

    this.canvas.addEventListener('webglcontextrestored', () => {
      this.contextLost = false;
      if (this.sources) this.init(this.sources.vert, this.sources.preview);
    });
  }

  init(vertSrc, fragSrc) {
    this.sources = { vert: vertSrc, preview: fragSrc };
    this.gl =
      this.canvas.getContext('webgl2', {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: false
      }) ||
      this.canvas.getContext('webgl2', {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false
      });
    if (!this.gl) throw new Error('WebGL2 is required for live viewfinder.');

    const gl = this.gl;
    const vs = this._compile(gl.VERTEX_SHADER, vertSrc);
    const fs = this._compile(gl.FRAGMENT_SHADER, fragSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`Preview shader link error: ${gl.getProgramInfoLog(prog)}`);
    }

    this.program = prog;
    this.vao = gl.createVertexArray();
    this.videoTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.texW = 0;
    this.texH = 0;

    this.uniforms = {
      u_videoTex: gl.getUniformLocation(prog, 'u_videoTex'),
      u_profile: gl.getUniformLocation(prog, 'u_profile'),
      u_mode: gl.getUniformLocation(prog, 'u_mode'),
      u_intensity: gl.getUniformLocation(prog, 'u_intensity'),
      u_zoom: gl.getUniformLocation(prog, 'u_zoom'),
      u_ev: gl.getUniformLocation(prog, 'u_ev'),
      u_wb: gl.getUniformLocation(prog, 'u_wb'),
      u_contrast: gl.getUniformLocation(prog, 'u_contrast'),
      u_cropScale: gl.getUniformLocation(prog, 'u_cropScale'),
      u_aspect: gl.getUniformLocation(prog, 'u_aspect'),
      u_mirror: gl.getUniformLocation(prog, 'u_mirror'),
      u_zebra: gl.getUniformLocation(prog, 'u_zebra'),
      u_time: gl.getUniformLocation(prog, 'u_time'),
      u_focusPoint: gl.getUniformLocation(prog, 'u_focusPoint')
    };
  }

  _compile(type, src) {
    const gl = this.gl;
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const msg = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error(`Preview shader error: ${msg}`);
    }
    return s;
  }

  render(video, state, timeSec) {
    if (this.contextLost || !this.program || !video || video.readyState < 2 || video.videoWidth === 0) return;
    if (!this.gl || this.gl.isContextLost()) return;

    const gl = this.gl;
    const vw = video.videoWidth;
    const vh = video.videoHeight;

    const srcAspect = vw / vh;
    const isPortrait = vh > vw;
    const targetAspect = state.aspectMode === '16:9' ? (isPortrait ? 9 / 16 : 16 / 9) : isPortrait ? 3 / 4 : 4 / 3;

    let cropX = 1.0;
    let cropY = 1.0;
    let outW = vw;
    let outH = vh;
    if (Math.abs(srcAspect - targetAspect) > 0.01) {
      if (srcAspect > targetAspect) {
        cropX = targetAspect / srcAspect;
        outW = Math.round(vw * cropX);
      } else {
        cropY = srcAspect / targetAspect;
        outH = Math.round(vh * cropY);
      }
    }

    const maxPreviewDim = isLowMemoryDevice() ? 640 : 720;
    const scale = Math.min(1, maxPreviewDim / Math.max(outW, outH));
    const pw = Math.max(2, Math.round(outW * scale) & ~1);
    const ph = Math.max(2, Math.round(outH * scale) & ~1);

    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }

    gl.viewport(0, 0, pw, ph);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
    if (this.texW !== vw || this.texH !== vh) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
      this.texW = vw;
      this.texH = vh;
    } else {
      try {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, video);
      } catch {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
      }
    }

    const isPro = state.mode === 3;
    gl.useProgram(this.program);
    gl.uniform1i(this.uniforms.u_videoTex, 0);
    gl.uniform1i(this.uniforms.u_profile, state.profile);
    gl.uniform1i(this.uniforms.u_mode, state.mode);
    gl.uniform1f(this.uniforms.u_intensity, state.intensity);
    gl.uniform1f(this.uniforms.u_zoom, state.zoom);
    gl.uniform1f(this.uniforms.u_ev, isPro ? state.pro.ev : state.ev);
    gl.uniform1f(this.uniforms.u_wb, isPro ? state.pro.wb : 0.0);
    gl.uniform1f(this.uniforms.u_contrast, isPro ? state.pro.contrast : 1.0);
    gl.uniform2f(this.uniforms.u_cropScale, cropX, cropY);
    gl.uniform1f(this.uniforms.u_aspect, pw / ph);
    gl.uniform1f(this.uniforms.u_mirror, state.mirror ? 1.0 : 0.0);
    gl.uniform1i(this.uniforms.u_zebra, state.zebra ? 1 : 0);
    gl.uniform1f(this.uniforms.u_time, timeSec);
    gl.uniform2f(this.uniforms.u_focusPoint, state.focusX, 1.0 - state.focusY);

    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }
}

class LuminaCamApp {
  constructor() {
    this.video = document.getElementById('cameraVideo');
    this.fileInput = document.getElementById('fileInput');
    this.viewfinderStage = document.getElementById('viewfinderStage');
    this.aspectFrame = document.getElementById('aspectFrame');
    this.previewCanvas = document.getElementById('previewCanvas');
    this.gridOverlay = document.getElementById('gridOverlay');
    this.focusReticle = document.getElementById('focusReticle');
    this.sunSliderWrap = document.getElementById('sunSliderWrap');
    this.sunHandle = document.getElementById('sunHandle');
    this.evReadout = document.getElementById('evReadout');

    this.btnTorch = document.getElementById('btnTorch');
    this.torchLabel = document.getElementById('torchLabel');
    this.btnZebra = document.getElementById('btnZebra');
    this.btnHistogram = document.getElementById('btnHistogram');
    this.btnGrid = document.getElementById('btnGrid');
    this.btnTimer = document.getElementById('btnTimer');
    this.timerLabel = document.getElementById('timerLabel');
    this.btnAspect = document.getElementById('btnAspect');
    this.aspectLabel = document.getElementById('aspectLabel');

    this.histogramWidget = document.getElementById('histogramWidget');
    this.histogramCanvas = document.getElementById('histogramCanvas');
    this.histCtx = this.histogramCanvas.getContext('2d');
    this.clipWarnBadge = document.getElementById('clipWarnBadge');

    this.zoomPillsWrap = document.getElementById('zoomPills');
    this.zoomButtons = Array.from(this.zoomPillsWrap.querySelectorAll('.zoom-pill'));

    this.countdownOverlay = document.getElementById('countdownOverlay');
    this.countdownNumber = document.getElementById('countdownNumber');
    this.shutterFlash = document.getElementById('shutterFlash');
    this.burstProgressPill = document.getElementById('burstProgressPill');
    this.burstProgressText = document.getElementById('burstProgressText');
    this.cameraFallback = document.getElementById('cameraFallback');
    this.fallbackMsg = document.getElementById('fallbackMsg');
    this.btnRetryCamera = document.getElementById('btnRetryCamera');
    this.btnImportFallback = document.getElementById('btnImportFallback');

    // PRO Manual Drawer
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

    // Color Profile Pills + 5-Mode Carousel
    this.intensitySlider = document.getElementById('intensitySlider');
    this.intensityValue = document.getElementById('intensityValue');
    this.profileCarousel = document.getElementById('profileCarousel');
    this.profileButtons = Array.from(this.profileCarousel.querySelectorAll('.profile-item'));
    this.modeCarousel = document.getElementById('modeCarousel');
    this.modeTrack = document.getElementById('modeTrack');
    this.modeButtons = Array.from(this.modeTrack.querySelectorAll('.mode-item'));

    this.btnThumbnail = document.getElementById('btnThumbnail');
    this.thumbPreview = document.getElementById('thumbPreview');
    this.thumbEmptyIcon = document.getElementById('thumbEmptyIcon');
    this.btnShutter = document.getElementById('btnShutter');
    this.shutterRingArc = document.getElementById('shutterRingArc');
    this.btnSwitchCam = document.getElementById('btnSwitchCam');

    // Comparison Viewer Modal
    this.compareModal = document.getElementById('compareModal');
    this.btnCloseCompare = document.getElementById('btnCloseCompare');
    this.compareTelemetry = document.getElementById('compareTelemetry');
    this.btnShare = document.getElementById('btnShare');
    this.compareViewport = document.getElementById('compareViewport');
    this.compareStage = document.getElementById('compareStage');
    this.imgBefore = document.getElementById('imgBefore');
    this.imgAfter = document.getElementById('imgAfter');
    this.pillAfter = document.getElementById('pillAfter');
    this.splitLine = document.getElementById('splitLine');
    this.splitKnob = document.getElementById('splitKnob');
    this.btnImportNew = document.getElementById('btnImportNew');
    this.btnDownload = document.getElementById('btnDownload');
    this.toastEl = document.getElementById('toast');

    // Core Engines
    this.camera = new CameraController(this.video);
    this.scorer = new SharpnessScorer();
    this.pipeline = new LuminaPipelineRunner();
    this.preview = new LivePreviewRenderer(this.previewCanvas);

    // Lightweight native FaceDetector for Portrait mode (optional, zero network/VRAM bloat)
    this.faceDetector = 'FaceDetector' in window ? new window.FaceDetector({ fastMode: true, maxDetectedFaces: 4 }) : null;
    this.faceCanvas = document.createElement('canvas');
    this.detectedFaces = [];
    this.lastFaceCheck = 0;

    // Scratch canvas for 64x48 histogram sampling
    this.histSampleCanvas = document.createElement('canvas');
    this.histSampleCanvas.width = 64;
    this.histSampleCanvas.height = 48;
    this.histSampleCtx = this.histSampleCanvas.getContext('2d', { willReadFrequently: true, alpha: false });
    this.histBins = new Uint16Array(64);
    this.lastHistTime = 0;

    this.state = {
      mode: 0,    // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
      profile: 1, // 0=NATURAL, 1=IPHONE, 2=LEICA, 3=ZEISS
      intensity: 0.85,
      zoom: 1.0,
      ev: 0.0,
      focusX: 0.5,
      focusY: 0.42,
      pro: { ev: 0.0, wb: 0.0, contrast: 1.0, sharpness: 1.0 },
      zebra: false,
      histogram: true,
      grid: false,
      timerIdx: 0,
      aspectMode: '4:3',
      torch: false,
      mirror: false
    };

    this.isCapturing = false;
    this.useVideoFallback = false;
    this.lowMem = isLowMemoryDevice();
    this.rafId = null;
    this.vfcId = null;
    this.videoFrameSeq = 0;
    this.lastRenderedSeq = -1;
    this.lastPreviewTime = 0;
    this.previewDirty = true;
    this.focusFadeTimer = null;
    this.toastTimer = null;
    this.currentCompare = null;
    this.lastThumbUrl = null;

    this._init();
  }

  async _init() {
    this._bindEvents();
    this._updateProfileUI(this.state.profile);
    this._updateModeUI(this.state.mode, false);
    this._registerSW();

    await this._initGraphics();
    await this._startCamera();
  }

  async _initGraphics() {
    if (this.preview.program && this.pipeline.programs) return;

    try {
      const sources = await this.pipeline.loadShaderSources();
      if (!this.preview.program) {
        this.preview.init(sources.vert, sources.preview);
      }
      this.useVideoFallback = false;
      this.previewCanvas.classList.remove('hidden');
      this.video.classList.remove('video-direct-preview');
    } catch (err) {
      console.warn('WebGL2 live preview unavailable, using direct video fallback:', err);
      this.useVideoFallback = true;
      this.previewCanvas.classList.add('hidden');
      this.video.classList.add('video-direct-preview');
    }

    if (!this.pipeline.programs) {
      this.pipeline.init().catch((err) => {
        console.warn('WebGL2 capture pipeline deferred/unavailable:', err);
      });
    }
  }

  async _registerSW() {
    if ('serviceWorker' in navigator) {
      try {
        await navigator.serviceWorker.register('./sw.js');
      } catch {
        // Ignore SW errors
      }
    }
  }

  _formatCameraError(err) {
    const name = err?.name || '';
    const msg = err?.message || '';
    if (err?.code === 'INSECURE_CONTEXT' || name === 'InsecureContextError') {
      return 'Camera requires HTTPS or localhost. Open this app over HTTPS (not plain HTTP LAN IP) to use your phone camera, or process a gallery photo below.';
    }
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
      return 'Camera permission was denied. Enable camera access in your phone browser settings, then tap Enable Camera.';
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return 'No camera detected on this device. You can still enhance an existing photo from your gallery.';
    }
    if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') {
      return `Phone camera is busy or could not start (${name}). Close other camera apps and tap Enable Camera.`;
    }
    if (name === 'OverconstrainedError') {
      return `Camera resolution/lens constraint unsupported (${err.constraint || name}). Tap Enable Camera to retry.`;
    }
    return `Camera unavailable (${name || 'Error'}${msg ? `: ${msg}` : ''}). Test LuminaCam on a gallery photo below.`;
  }

  async _startCamera(facingMode) {
    this.cameraFallback.classList.add('hidden');
    this._stopRenderLoop();

    if (!this.preview.program && !this.useVideoFallback) {
      await this._initGraphics();
    }

    try {
      const info = await this.camera.start(facingMode);
      this.state.mirror = info.facingMode === 'user';
      this.video.classList.toggle('mirrored', this.useVideoFallback && this.state.mirror);

      if (this.camera.track) {
        this.camera.track.addEventListener(
          'ended',
          () => {
            if (document.visibilityState === 'visible' && this.camera.ready) {
              this.camera.ready = false;
              this._showCameraFallback('Camera stream stopped unexpectedly. Tap Enable Camera to reconnect.');
            }
          },
          { once: true }
        );
      }

      if (!this.useVideoFallback) {
        this._startRenderLoop();
      }
    } catch (err) {
      console.warn('Camera unavailable:', err);
      this._showCameraFallback(this._formatCameraError(err));
    }
  }

  _showCameraFallback(msg) {
    this.fallbackMsg.textContent = msg;
    this.cameraFallback.classList.remove('hidden');
  }

  _stopRenderLoop() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.vfcId && typeof this.video.cancelVideoFrameCallback === 'function') {
      this.video.cancelVideoFrameCallback(this.vfcId);
      this.vfcId = null;
    }
  }

  _startRenderLoop() {
    this._stopRenderLoop();
    this.lastRenderedSeq = -1;
    this.previewDirty = true;

    const hasVFC = typeof this.video.requestVideoFrameCallback === 'function';
    if (hasVFC) {
      const onVideoFrame = () => {
        if (!this.camera.ready) return;
        this.videoFrameSeq++;
        this.vfcId = this.video.requestVideoFrameCallback(onVideoFrame);
      };
      this.vfcId = this.video.requestVideoFrameCallback(onVideoFrame);
    }

    const loop = (now) => {
      if (!this.camera.ready) return;
      if (!this.isCapturing && this.compareModal.classList.contains('hidden')) {
        const hasNewFrame = hasVFC ? this.videoFrameSeq !== this.lastRenderedSeq : now - this.lastPreviewTime >= 32;
        if (hasNewFrame || this.previewDirty || this.state.zebra) {
          this.lastRenderedSeq = this.videoFrameSeq;
          this.lastPreviewTime = now;
          this.previewDirty = false;
          this.preview.render(this.video, this.state, now * 0.001);
        }
        if (this.state.histogram && now - this.lastHistTime > 200) {
          this.lastHistTime = now;
          this._updateHistogram();
        }
        if (this.state.mode === 1 && this.faceDetector && now - this.lastFaceCheck > 550) {
          this.lastFaceCheck = now;
          this._detectFacesLightweight();
        }
      }
      this.rafId = requestAnimationFrame(loop);
    };
    this.rafId = requestAnimationFrame(loop);
  }

  async _detectFacesLightweight() {
    if (!this.faceDetector || this.video.readyState < 2 || this.video.videoWidth === 0) return;
    const vw = this.video.videoWidth;
    const vh = this.video.videoHeight;
    const w = 240;
    const h = Math.max(2, Math.round((vh / vw) * w));
    if (this.faceCanvas.width !== w || this.faceCanvas.height !== h) {
      this.faceCanvas.width = w;
      this.faceCanvas.height = h;
    }
    const ctx = this.faceCanvas.getContext('2d', { alpha: false });
    ctx.drawImage(this.video, 0, 0, w, h);

    try {
      const faces = await this.faceDetector.detect(this.faceCanvas);
      this.detectedFaces = faces.slice(0, 4).map((f) => {
        const b = f.boundingBox;
        return {
          cx: (b.x + b.width * 0.5) / w,
          cy: (b.y + b.height * 0.5) / h,
          rx: (b.width * 0.5) / w,
          ry: (b.height * 0.5) / h
        };
      });
    } catch {
      // Ignore transient detector errors
    }
  }

  _updateHistogram() {
    if (this.previewCanvas.width < 2 || this.previewCanvas.height < 2) return;
    const sw = 64;
    const sh = 48;
    this.histSampleCtx.drawImage(this.previewCanvas, 0, 0, sw, sh);
    const data = this.histSampleCtx.getImageData(0, 0, sw, sh).data;

    const bins = this.histBins;
    bins.fill(0);
    let clipped = 0;
    const total = sw * sh;

    for (let i = 0; i < total; i++) {
      const p = i * 4;
      const y = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      if (y > 245) clipped++;
      const b = Math.min(63, Math.max(0, (y * 63 / 255) | 0));
      bins[b]++;
    }

    let maxCount = 1;
    for (let i = 0; i < 64; i++) {
      if (bins[i] > maxCount) maxCount = bins[i];
    }

    const cw = this.histogramCanvas.width;
    const ch = this.histogramCanvas.height;
    const ctx = this.histCtx;
    ctx.clearRect(0, 0, cw, ch);

    ctx.beginPath();
    ctx.moveTo(0, ch);
    for (let i = 0; i < 64; i++) {
      const x = (i / 63) * cw;
      const h = (bins[i] / maxCount) * (ch - 4);
      ctx.lineTo(x, ch - h);
    }
    ctx.lineTo(cw, ch);
    ctx.closePath();

    const grad = ctx.createLinearGradient(0, 0, cw, 0);
    grad.addColorStop(0, 'rgba(130, 145, 175, 0.55)');
    grad.addColorStop(0.55, 'rgba(255, 255, 255, 0.72)');
    grad.addColorStop(1, 'rgba(255, 214, 10, 0.85)');
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    this.clipWarnBadge.classList.toggle('hidden', clipped / total < 0.015);
  }

  _bindEvents() {
    const markDirty = () => {
      this.previewDirty = true;
    };
    document.querySelector('.top-bar')?.addEventListener('click', markDirty);
    document.querySelector('.control-deck')?.addEventListener('click', markDirty);
    document.querySelector('.control-deck')?.addEventListener('input', markDirty);
    this.viewfinderStage.addEventListener('pointermove', markDirty);
    this.viewfinderStage.addEventListener('pointerup', markDirty);

    this.btnTorch.addEventListener('click', () => this._toggleTorch());
    this.btnZebra.addEventListener('click', () => this._toggleZebra());
    this.btnHistogram.addEventListener('click', () => this._toggleHistogram());
    this.btnGrid.addEventListener('click', () => this._toggleGrid());
    this.btnTimer.addEventListener('click', () => this._cycleTimer());
    this.btnAspect.addEventListener('click', () => this._toggleAspect());

    this.zoomButtons.forEach((btn) => {
      btn.addEventListener('click', () => this._setZoom(parseFloat(btn.dataset.zoom)));
    });

    this.intensitySlider.addEventListener('input', () => {
      const pct = parseInt(this.intensitySlider.value, 10);
      this.state.intensity = pct / 100;
      this.intensityValue.textContent = `${pct}%`;
    });

    this.profileButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        this._updateProfileUI(parseInt(btn.dataset.profile, 10));
        navigator.vibrate?.(6);
      });
    });

    this.modeButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        this._updateModeUI(parseInt(btn.dataset.mode, 10), true);
        navigator.vibrate?.(8);
      });
    });

    this.btnShutter.addEventListener('click', () => this._handleShutter());
    this.btnSwitchCam.addEventListener('click', () => this._handleSwitchCamera());

    this.btnThumbnail.addEventListener('click', () => {
      if (this.currentCompare) {
        this.compareModal.classList.remove('hidden');
      } else {
        this.fileInput.click();
      }
    });

    this.btnRetryCamera.addEventListener('click', () => this._startCamera());
    this.btnImportFallback.addEventListener('click', () => this.fileInput.click());
    this.btnImportNew.addEventListener('click', () => this.fileInput.click());
    this.fileInput.addEventListener('change', (e) => this._handleImportedFile(e));

    this._bindProSliders();
    this._bindModeSwipe();
    this._bindViewfinderTouch();
    this._bindCompareModal();

    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible') {
        const trackEnded = !this.camera.track || this.camera.track.readyState === 'ended';
        if (this.cameraFallback.classList.contains('hidden') && (!this.camera.ready || trackEnded) && !this.isCapturing) {
          this._startCamera(this.camera.facingMode);
        }
      }
    });
  }

  _bindProSliders() {
    const syncPro = () => {
      this.state.pro.ev = parseFloat(this.proEv.value);
      this.state.pro.wb = parseFloat(this.proWb.value);
      this.state.pro.contrast = parseFloat(this.proCtr.value);
      this.state.pro.sharpness = parseFloat(this.proShp.value);

      this.valProEv.textContent = (this.state.pro.ev > 0 ? '+' : '') + this.state.pro.ev.toFixed(1);
      this.valProWb.textContent = (this.state.pro.wb > 0 ? '+' : '') + this.state.pro.wb.toFixed(2);
      this.valProCtr.textContent = this.state.pro.contrast.toFixed(2);
      this.valProShp.textContent = this.state.pro.sharpness.toFixed(2);

      const pct = ((2.0 - this.state.pro.ev) / 4.0) * 100;
      this.sunHandle.style.top = `${pct}%`;
      this.evReadout.textContent = `${this.state.pro.ev > 0 ? '+' : ''}${this.state.pro.ev.toFixed(1)} EV`;
    };

    [this.proEv, this.proWb, this.proCtr, this.proShp].forEach((el) => el.addEventListener('input', syncPro));
    this.btnProReset.addEventListener('click', () => {
      this.proEv.value = '0';
      this.proWb.value = '0';
      this.proCtr.value = '1.0';
      this.proShp.value = '1.0';
      this.state.ev = 0;
      syncPro();
    });
  }

  async _toggleTorch() {
    if (this.camera.facingMode !== 'environment') {
      this._showToast('Torch available on rear camera only');
      return;
    }
    const next = !this.state.torch;
    const ok = await this.camera.setTorch(next).catch(() => false);
    if (!ok && next) {
      this._showToast('Torch not supported on this lens');
      return;
    }
    this.state.torch = next;
    this.btnTorch.classList.toggle('active', next);
    this.btnTorch.setAttribute('aria-pressed', String(next));
    this.torchLabel.textContent = next ? 'ON' : 'OFF';
  }

  _toggleZebra() {
    this.state.zebra = !this.state.zebra;
    this.btnZebra.classList.toggle('active', this.state.zebra);
    this.btnZebra.setAttribute('aria-pressed', String(this.state.zebra));
  }

  _toggleHistogram() {
    this.state.histogram = !this.state.histogram;
    this.btnHistogram.classList.toggle('active', this.state.histogram);
    this.btnHistogram.setAttribute('aria-pressed', String(this.state.histogram));
    this.histogramWidget.classList.toggle('hidden', !this.state.histogram);
  }

  _toggleGrid() {
    this.state.grid = !this.state.grid;
    this.btnGrid.classList.toggle('active', this.state.grid);
    this.btnGrid.setAttribute('aria-pressed', String(this.state.grid));
    this.gridOverlay.classList.toggle('hidden', !this.state.grid);
  }

  _cycleTimer() {
    this.state.timerIdx = (this.state.timerIdx + 1) % TIMER_OPTIONS.length;
    const sec = TIMER_OPTIONS[this.state.timerIdx];
    this.btnTimer.classList.toggle('active', sec > 0);
    this.timerLabel.textContent = sec > 0 ? `${sec}s` : 'OFF';
  }

  _toggleAspect() {
    this.state.aspectMode = this.state.aspectMode === '4:3' ? '16:9' : '4:3';
    this.aspectLabel.textContent = this.state.aspectMode;
    this.aspectFrame.classList.toggle('ratio-4-3', this.state.aspectMode === '4:3');
    this.aspectFrame.classList.toggle('ratio-16-9', this.state.aspectMode === '16:9');
  }

  _setZoom(z) {
    const clamped = this.camera.setZoom(z);
    this.state.zoom = Math.round(clamped * 10) / 10;

    let closestBtn = this.zoomButtons[0];
    let minDiff = Infinity;
    for (const btn of this.zoomButtons) {
      const bz = parseFloat(btn.dataset.zoom);
      const diff = Math.abs(bz - this.state.zoom);
      if (diff < minDiff) {
        minDiff = diff;
        closestBtn = btn;
      }
      btn.classList.remove('active');
    }
    closestBtn.classList.add('active');
    closestBtn.textContent = minDiff < 0.25 ? `${closestBtn.dataset.zoom}x` : `${this.state.zoom.toFixed(1)}x`;
    for (const btn of this.zoomButtons) {
      if (btn !== closestBtn) btn.textContent = `${btn.dataset.zoom}x`;
    }
  }

  _updateProfileUI(idx) {
    this.state.profile = Math.max(0, Math.min(PROFILES.length - 1, idx));
    this.profileButtons.forEach((btn, i) => {
      const active = i === this.state.profile;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-checked', String(active));
    });
  }

  _updateModeUI(idx, animate = true) {
    this.state.mode = Math.max(0, Math.min(MODES.length - 1, idx));
    this.modeButtons.forEach((btn, i) => btn.classList.toggle('active', i === this.state.mode));
    this.proPanel.classList.toggle('hidden', this.state.mode !== 3);

    const offset = (2 - this.state.mode) * 72;
    this.modeTrack.style.transition = animate ? '' : 'none';
    this.modeTrack.style.transform = `translateX(${offset}px)`;
    if (!animate) {
      void this.modeTrack.offsetWidth;
      this.modeTrack.style.transition = '';
    }
  }

  _bindModeSwipe() {
    let startX = 0;
    let active = false;
    this.modeCarousel.addEventListener('pointerdown', (e) => {
      startX = e.clientX;
      active = true;
    });
    this.modeCarousel.addEventListener('pointerup', (e) => {
      if (!active) return;
      active = false;
      const dx = e.clientX - startX;
      if (Math.abs(dx) > 26) {
        const next = dx < 0 ? this.state.mode + 1 : this.state.mode - 1;
        this._updateModeUI(next, true);
        navigator.vibrate?.(6);
      }
    });
  }

  _bindViewfinderTouch() {
    const pointers = new Map();
    let pinchStartDist = 0;
    let pinchStartZoom = 1.0;
    let startX = 0;
    let startY = 0;
    let startEv = 0;
    let gesture = null;

    this.viewfinderStage.addEventListener('pointerdown', (e) => {
      if (!this.camera.ready || this.isCapturing) return;
      if (e.target.closest('.zoom-pills, .camera-fallback')) return;

      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (pointers.size === 2) {
        const pts = Array.from(pointers.values());
        pinchStartDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        pinchStartZoom = this.state.zoom;
        gesture = 'pinch';
        return;
      }

      startX = e.clientX;
      startY = e.clientY;
      startEv = this.state.mode === 3 ? this.state.pro.ev : this.state.ev;
      gesture = e.target.closest('#sunSliderWrap') ? 'ev' : null;
    });

    this.viewfinderStage.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (pointers.size === 2 && pinchStartDist > 10) {
        const pts = Array.from(pointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        this._setZoom(pinchStartZoom * (dist / pinchStartDist));
        return;
      }

      if (pointers.size === 1) {
        const dx = e.clientX - startX;
        const dy = e.clientY - startY;

        if (!gesture && (Math.abs(dx) > 12 || Math.abs(dy) > 12)) {
          if (Math.abs(dy) > Math.abs(dx) * 1.15 && !this.focusReticle.classList.contains('hidden')) {
            gesture = 'ev';
          } else if (Math.abs(dx) > Math.abs(dy) * 1.35) {
            gesture = 'swipe';
          }
        }

        if (gesture === 'ev') {
          const ev = Math.max(-2.0, Math.min(2.0, Math.round((startEv + (-dy / 140) * 2.0) * 10) / 10));
          this._setEV(ev);
          this._refreshFocusFade();
        }
      }
    });

    const endPointer = (e) => {
      if (!pointers.has(e.pointerId)) return;
      const wasSingle = pointers.size === 1;
      pointers.delete(e.pointerId);

      if (wasSingle && gesture !== 'pinch') {
        const dx = e.clientX - startX;
        const dy = e.clientY - startY;
        if (gesture === 'swipe' && Math.abs(dx) > 46) {
          const next = dx < 0 ? this.state.mode + 1 : this.state.mode - 1;
          this._updateModeUI(next, true);
        } else if (!gesture && Math.hypot(dx, dy) < 12) {
          this._triggerFocus(e.clientX, e.clientY);
        }
      }

      if (pointers.size === 0) {
        gesture = null;
        pinchStartDist = 0;
      }
    };

    this.viewfinderStage.addEventListener('pointerup', endPointer);
    this.viewfinderStage.addEventListener('pointercancel', endPointer);
  }

  _triggerFocus(clientX, clientY) {
    const rect = this.aspectFrame.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const lx = Math.max(36, Math.min(rect.width - 36, clientX - rect.left));
    const ly = Math.max(36, Math.min(rect.height - 36, clientY - rect.top));

    this.focusReticle.style.left = `${lx}px`;
    this.focusReticle.style.top = `${ly}px`;
    this.focusReticle.classList.toggle('flip-sun', lx > rect.width - 120);
    this.focusReticle.classList.remove('hidden', 'dimmed');

    const box = this.focusReticle.querySelector('.focus-box');
    box.style.animation = 'none';
    void box.offsetWidth;
    box.style.animation = '';

    const nx = lx / rect.width;
    const ny = ly / rect.height;
    this.state.focusX = this.state.mirror ? 1.0 - nx : nx;
    this.state.focusY = ny;

    this.camera.setFocusAndExposure(nx, ny, this.state.ev);
    this._refreshFocusFade();
    navigator.vibrate?.(6);
  }

  _setEV(ev) {
    this.state.ev = ev;
    if (this.state.mode === 3) {
      this.state.pro.ev = ev;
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
    this.focusFadeTimer = setTimeout(() => this.focusReticle.classList.add('dimmed'), 2400);
  }

  async _handleSwitchCamera() {
    if (this.isCapturing) return;
    this.btnSwitchCam.classList.add('spinning');
    setTimeout(() => this.btnSwitchCam.classList.remove('spinning'), 360);
    this.state.torch = false;
    this.btnTorch.classList.remove('active');
    this.torchLabel.textContent = 'OFF';
    this.detectedFaces = [];
    await this._startCamera(this.camera.facingMode === 'environment' ? 'user' : 'environment');
  }

  _runCountdown(seconds) {
    return new Promise((resolve) => {
      let rem = seconds;
      this.countdownOverlay.classList.remove('hidden');
      const tick = () => {
        this.countdownNumber.textContent = String(rem);
        navigator.vibrate?.(10);
        if (rem <= 1) {
          setTimeout(() => {
            this.countdownOverlay.classList.add('hidden');
            resolve();
          }, 900);
        } else {
          rem -= 1;
          setTimeout(tick, 1000);
        }
      };
      tick();
    });
  }

  _setShutterProgress(fraction) {
    const circ = 251.33;
    this.shutterRingArc.style.strokeDashoffset = String(circ * (1 - fraction));
  }

  async _encodeRawPreviewBlob(bitmap, outW, outH, zoom, aspectMode) {
    const scale = Math.min(1, 1280 / Math.max(outW, outH));
    const pw = Math.max(2, Math.round(outW * scale) & ~1);
    const ph = Math.max(2, Math.round(outH * scale) & ~1);
    const c = document.createElement('canvas');
    c.width = pw;
    c.height = ph;
    const ctx = c.getContext('2d', { alpha: false });

    const bw = bitmap.width;
    const bh = bitmap.height;
    const srcAspect = bw / bh;
    const isPortrait = bh > bw;
    const targetAspect = aspectMode === '16:9' ? (isPortrait ? 9 / 16 : 16 / 9) : isPortrait ? 3 / 4 : 4 / 3;

    let cropW = bw;
    let cropH = bh;
    if (Math.abs(srcAspect - targetAspect) > 0.01) {
      if (srcAspect > targetAspect) cropW = bh * targetAspect;
      else cropH = bw / targetAspect;
    }
    cropW /= Math.max(zoom, 1.0);
    cropH /= Math.max(zoom, 1.0);

    const sx = (bw - cropW) * 0.5;
    const sy = (bh - cropH) * 0.5;
    ctx.drawImage(bitmap, sx, sy, cropW, cropH, 0, 0, pw, ph);

    const blob = await new Promise((resolve) => c.toBlob((b) => resolve(b), 'image/jpeg', 0.9));
    if (blob) {
      c.width = 0;
      c.height = 0;
      return blob;
    }
    const dataUrl = c.toDataURL('image/jpeg', 0.9);
    c.width = 0;
    c.height = 0;
    return (await fetch(dataUrl)).blob();
  }

  async _handleShutter() {
    if (this.isCapturing) return;
    if (!this.camera.ready) {
      this.fileInput.click();
      return;
    }

    const timerSec = TIMER_OPTIONS[this.state.timerIdx];
    if (timerSec > 0) {
      await this._runCountdown(timerSec);
    }

    this.isCapturing = true;
    this.btnShutter.classList.add('capturing');
    navigator.vibrate?.(14);

    this.shutterFlash.classList.remove('hidden');
    this.shutterFlash.style.animation = 'none';
    void this.shutterFlash.offsetWidth;
    this.shutterFlash.style.animation = '';
    setTimeout(() => this.shutterFlash.classList.add('hidden'), 230);

    const modeCfg = MODES[this.state.mode];
    const burstCount = this.lowMem ? Math.min(modeCfg.burstCount, 3) : modeCfg.burstCount;
    this.burstProgressPill.classList.remove('hidden');
    this.burstProgressText.textContent =
      modeCfg.name === 'NIGHT' ? `Night ${burstCount}x Burst (Hold Steady)...` : 'Capturing & Merging...';

    let bitmaps = [];
    try {
      bitmaps = await this.camera.captureBurst(burstCount, 50, (step, total) => {
        this._setShutterProgress((step / total) * 0.65);
      });

      this.burstProgressText.textContent = 'Scoring Sharpest Frame...';
      const { orderedFrames, bestIndex } = this.scorer.selectSharpestFirst(bitmaps);
      bitmaps = orderedFrames;

      const capped = computeCapped8MPSize(orderedFrames[0].width, orderedFrames[0].height);
      const rawBlob = await this._encodeRawPreviewBlob(
        orderedFrames[0],
        capped.width,
        capped.height,
        this.state.zoom,
        this.state.aspectMode
      );

      this.burstProgressText.textContent = 'WebGL2 Merging & Grading...';
      this._setShutterProgress(0.88);

      const isPro = this.state.mode === 3;
      let result;
      try {
        result = await this.pipeline.processBurst(orderedFrames, {
          modeIndex: this.state.mode,
          profile: this.state.profile,
          intensity: this.state.intensity,
          zoom: this.state.zoom,
          aspectMode: this.state.aspectMode,
          ev: isPro ? this.state.pro.ev : this.state.ev,
          wb: isPro ? this.state.pro.wb : 0.0,
          contrast: isPro ? this.state.pro.contrast : 1.0,
          proSharpness: isPro ? this.state.pro.sharpness : 1.0,
          focusX: this.state.focusX,
          focusY: this.state.focusY,
          faceBoxes: this.state.mode === 1 ? this.detectedFaces : []
        });
      } catch (gpuErr) {
        console.warn('WebGL2 burst processing failed, falling back to sharpest frame:', gpuErr);
        result = {
          blob: rawBlob,
          width: capped.width,
          height: capped.height,
          durationMs: 0
        };
        this._showToast(`GPU fallback: ${gpuErr?.message || 'saved base frame'}`, 3200);
      }

      this._setShutterProgress(1.0);
      this._openCompareModal(rawBlob, result, bestIndex + 1);
    } catch (err) {
      console.error('Burst capture failed:', err);
      const detail = err?.message || err?.name || 'Please try again';
      this._showToast(`Capture failed: ${detail}`, 3600);
    } finally {
      for (const b of bitmaps) {
        if (b && typeof b.close === 'function') b.close();
        else if (b && 'width' in b) { b.width = 0; b.height = 0; }
      }
      this.burstProgressPill.classList.add('hidden');
      this.btnShutter.classList.remove('capturing');
      this._setShutterProgress(0);
      this.isCapturing = false;
    }
  }

  async _handleImportedFile(e) {
    const file = e.target.files?.[0];
    this.fileInput.value = '';
    if (!file || this.isCapturing) return;

    this.isCapturing = true;
    this.burstProgressPill.classList.remove('hidden');
    this.burstProgressText.textContent = 'Processing WebGL2 Pipeline...';

    let bitmap = null;
    try {
      const tempBmp = await createImageBitmap(file);
      const capped = computeCapped8MPSize(tempBmp.width, tempBmp.height);
      if (tempBmp.width !== capped.width || tempBmp.height !== capped.height) {
        bitmap = await createImageBitmap(tempBmp, {
          resizeWidth: capped.width,
          resizeHeight: capped.height,
          resizeQuality: 'high'
        });
        tempBmp.close();
      } else {
        bitmap = tempBmp;
      }

      const rawBlob = await this._encodeRawPreviewBlob(
        bitmap,
        capped.width,
        capped.height,
        this.state.zoom,
        this.state.aspectMode
      );

      const isPro = this.state.mode === 3;
      const result = await this.pipeline.processBurst([bitmap], {
        modeIndex: this.state.mode,
        profile: this.state.profile,
        intensity: this.state.intensity,
        zoom: this.state.zoom,
        aspectMode: this.state.aspectMode,
        ev: isPro ? this.state.pro.ev : this.state.ev,
        wb: isPro ? this.state.pro.wb : 0.0,
        contrast: isPro ? this.state.pro.contrast : 1.0,
        proSharpness: isPro ? this.state.pro.sharpness : 1.0,
        focusX: 0.5,
        focusY: 0.42,
        faceBoxes: []
      });
      bitmap = null;

      this._openCompareModal(rawBlob, result, 1);
    } catch (err) {
      console.error('File enhancement failed:', err);
      this._showToast('Could not process that image');
    } finally {
      if (bitmap && typeof bitmap.close === 'function') bitmap.close();
      this.burstProgressPill.classList.add('hidden');
      this.isCapturing = false;
    }
  }

  _openCompareModal(rawBlob, result, sharpFrameNum) {
    this._disposeCompare();

    const rawUrl = URL.createObjectURL(rawBlob);
    const afterUrl = URL.createObjectURL(result.blob);
    this.currentCompare = { rawUrl, afterUrl, blob: result.blob };

    if (this.lastThumbUrl) URL.revokeObjectURL(this.lastThumbUrl);
    this.lastThumbUrl = URL.createObjectURL(result.blob);
    this.thumbPreview.src = this.lastThumbUrl;
    this.thumbPreview.classList.remove('hidden');
    this.thumbEmptyIcon.classList.add('hidden');

    const modeCfg = MODES[this.state.mode];
    const prof = PROFILES[this.state.profile];
    this.imgBefore.src = rawUrl;
    this.imgAfter.src = afterUrl;
    this.pillAfter.textContent = modeCfg.name === 'DOC' ? 'DOC SCAN' : prof.full;
    this.compareTelemetry.textContent = `${modeCfg.name} • ${prof.short} • ${result.width}×${result.height} • Ref #${sharpFrameNum} • ${result.durationMs}ms`;

    this.btnShare.classList.toggle('hidden', !navigator.canShare);
    this._setSplit(50);
    this.compareModal.classList.remove('hidden');
  }

  _disposeCompare() {
    if (this.currentCompare) {
      URL.revokeObjectURL(this.currentCompare.rawUrl);
      URL.revokeObjectURL(this.currentCompare.afterUrl);
      this.imgBefore.removeAttribute('src');
      this.imgAfter.removeAttribute('src');
      this.currentCompare = null;
    }
  }

  _bindCompareModal() {
    this.btnCloseCompare.addEventListener('click', () => {
      this.compareModal.classList.add('hidden');
    });

    this.btnDownload.addEventListener('click', () => this._downloadPhoto());
    this.btnShare.addEventListener('click', () => this._sharePhoto());

    let dragging = false;
    const updateSplit = (clientX) => {
      const rect = this.compareStage.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
      this._setSplit(pct);
    };

    this.compareViewport.addEventListener('pointerdown', (e) => {
      dragging = true;
      updateSplit(e.clientX);
    });
    window.addEventListener('pointermove', (e) => {
      if (dragging) updateSplit(e.clientX);
    });
    window.addEventListener('pointerup', () => (dragging = false));
    window.addEventListener('pointercancel', () => (dragging = false));
  }

  _setSplit(pct) {
    const clip = `inset(0 0 0 ${pct}%)`;
    this.imgAfter.style.clipPath = clip;
    this.imgAfter.style.webkitClipPath = clip;
    this.splitLine.style.left = `${pct}%`;
    this.splitKnob.setAttribute('aria-valuenow', String(Math.round(pct)));
  }

  _filename() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, '0');
    return `LUMINACAM_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.jpg`;
  }

  _downloadPhoto() {
    if (!this.currentCompare) return;
    const a = document.createElement('a');
    a.href = this.currentCompare.afterUrl;
    a.download = this._filename();
    document.body.appendChild(a);
    a.click();
    a.remove();
    this._showToast('Saved HD JPEG');
  }

  async _sharePhoto() {
    if (!this.currentCompare || !navigator.share) return;
    try {
      const file = new File([this.currentCompare.blob], this._filename(), { type: 'image/jpeg' });
      if (navigator.canShare && navigator.canShare({ files: [file] })) {
        await navigator.share({ files: [file], title: 'LuminaCam Photo' });
      }
    } catch (err) {
      if (err.name !== 'AbortError') this._downloadPhoto();
    }
  }

  _showToast(msg, durationMs = 2400) {
    clearTimeout(this.toastTimer);
    this.toastEl.textContent = msg;
    this.toastEl.classList.remove('hidden');
    this.toastTimer = setTimeout(() => this.toastEl.classList.add('hidden'), durationMs);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  new LuminaCamApp();
});
