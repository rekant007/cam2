/**
 * LuminaPipelineRunner.js
 * WebGL2 Computational Photography Pipeline Manager (4GB RAM / <150MB VRAM Safe).
 *
 * Fixed Texture Pool (no mipmaps, gl.LINEAR only, overwritten via gl.texSubImage2D):
 *   - base     (RGBA8)   : Reference sharpest burst frame / Pass 2 sharpened output
 *   - incoming (RGBA8)   : Current incoming burst frame (overwritten per frame, bitmap.close() immediately)
 *   - ping     (RGBA16F) : Ping-Pong burst accumulator A
 *   - pong     (RGBA16F) : Ping-Pong burst accumulator B
 *
 * 3-Stage Render Chain:
 *   Pass 1: burstMerge.frag.glsl   (9-tap sub-pixel alignment + ghosting rejection + RGBA16F ping-pong)
 *   Pass 2: smartSharpen.frag.glsl (BT.601 Y-only sharpening + YCbCr skin mask + anti-halo clamp)
 *   Pass 3: colorScience.frag.glsl (Natural / iPhone Photonic / Leica Authentic / Vivo ZEISS -> OffscreenCanvas JPEG 0.95)
 */

const MAX_PIXELS_8MP = 3264 * 2448; // 7,990,272 px (8MP max)
const MAX_WIDTH_8MP = 3264;
const MAX_PIXELS_4GB = 1920 * 1440; // 2,764,800 px (~2.8MP safe cap for 4GB RAM phones)
const MAX_WIDTH_4GB = 1920;

export function isLowMemoryDevice() {
  if (typeof navigator === 'undefined') return false;
  if (typeof navigator.deviceMemory === 'number' && navigator.deviceMemory <= 4) {
    return true;
  }
  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');
  return isMobile && typeof navigator.hardwareConcurrency === 'number' && navigator.hardwareConcurrency <= 4;
}

export function computeCapped8MPSize(srcWidth, srcHeight) {
  const lowMem = isLowMemoryDevice();
  const maxDim = lowMem ? MAX_WIDTH_4GB : MAX_WIDTH_8MP;
  const maxPixels = lowMem ? MAX_PIXELS_4GB : MAX_PIXELS_8MP;

  let scale = 1.0;
  const longSide = Math.max(srcWidth, srcHeight);
  if (longSide > maxDim) {
    scale = Math.min(scale, maxDim / longSide);
  }
  const pixels = srcWidth * srcHeight * scale * scale;
  if (pixels > maxPixels) {
    scale *= Math.sqrt(maxPixels / pixels);
  }
  const width = Math.max(2, Math.round(srcWidth * scale) & ~1);
  const height = Math.max(2, Math.round(srcHeight * scale) & ~1);
  return { width, height };
}

export async function fetchShaderSource(path) {
  const res = await fetch(path);
  if (!res.ok) {
    throw new Error(`Failed to load shader: ${path} (${res.status})`);
  }
  return res.text();
}

export class LuminaPipelineRunner {
  constructor() {
    this.useOffscreen =
      typeof OffscreenCanvas !== 'undefined' && typeof OffscreenCanvas.prototype.convertToBlob === 'function';

    this.canvas = this.useOffscreen ? new OffscreenCanvas(2, 2) : document.createElement('canvas');
    if (!this.useOffscreen) {
      this.canvas.width = 2;
      this.canvas.height = 2;
    }

    this.gl = null;
    this.vao = null;
    this.programs = null;
    this.uniforms = null;
    this.shaderSources = null;

    // Fixed 4-texture pool + associated FBOs
    this.pool = {
      width: 0,
      height: 0,
      base: null,
      incoming: null,
      ping: null,
      pong: null,
      fboBase: null,
      fboPing: null,
      fboPong: null
    };

    this.supportsRGBA16F = false;
    this.contextLost = false;
    this._initPromise = null;

    this._bindContextEvents();
  }

  _bindContextEvents() {
    if (typeof this.canvas.addEventListener !== 'function') return;

    this.canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.contextLost = true;
      this._releasePoolOnly();
      this.programs = null;
      this.vao = null;
      console.warn('LuminaCam WebGL2 context lost — awaiting restore.');
    });

    this.canvas.addEventListener('webglcontextrestored', () => {
      this.contextLost = false;
      this._initPromise = null;
      this.init().catch((err) => console.error('Failed to restore WebGL2 pipeline:', err));
    });
  }

  async loadShaderSources() {
    if (!this.shaderSources) {
      const [vert, burst, sharpen, color, preview] = await Promise.all([
        fetchShaderSource('./src/shaders/quad.vert.glsl'),
        fetchShaderSource('./src/shaders/burstMerge.frag.glsl'),
        fetchShaderSource('./src/shaders/smartSharpen.frag.glsl'),
        fetchShaderSource('./src/shaders/colorScience.frag.glsl'),
        fetchShaderSource('./src/shaders/livePreview.frag.glsl')
      ]);
      this.shaderSources = { vert, burst, sharpen, color, preview };
    }
    return this.shaderSources;
  }

  _acquireWebGL2Context() {
    const attrsHigh = {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true
    };
    const attrsCompat = {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true
    };

    let gl = this.canvas.getContext('webgl2', attrsHigh) || this.canvas.getContext('webgl2', attrsCompat);

    // Fallback to standard HTMLCanvasElement if OffscreenCanvas lacks WebGL2 on this mobile browser
    if (!gl && this.useOffscreen) {
      this.useOffscreen = false;
      this.canvas = document.createElement('canvas');
      this.canvas.width = 2;
      this.canvas.height = 2;
      this._bindContextEvents();
      gl = this.canvas.getContext('webgl2', attrsHigh) || this.canvas.getContext('webgl2', attrsCompat);
    }

    return gl;
  }

  async init() {
    if (this._initPromise && !this.contextLost && this.programs) {
      return this._initPromise;
    }

    this._initPromise = (async () => {
      try {
        await this.loadShaderSources();

        if (!this.gl || this.gl.isContextLost()) {
          this.gl = this._acquireWebGL2Context();
          if (!this.gl) {
            throw new Error('WebGL2 is not supported on this device.');
          }
        }

        const gl = this.gl;
        this.supportsRGBA16F = Boolean(
          gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float')
        );

        this.vao = gl.createVertexArray();
        this.programs = {
          burst: this._createProgram(this.shaderSources.vert, this.shaderSources.burst),
          sharpen: this._createProgram(this.shaderSources.vert, this.shaderSources.sharpen),
          color: this._createProgram(this.shaderSources.vert, this.shaderSources.color)
        };

        this._cacheUniforms();
        this.contextLost = false;
      } catch (err) {
        this._initPromise = null;
        throw err;
      }
    })();

    return this._initPromise;
  }

  getShaderSources() {
    return this.shaderSources;
  }

  _compileShader(type, source) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const msg = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`GLSL compile error: ${msg}`);
    }
    return shader;
  }

  _createProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = this._compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = this._compileShader(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const msg = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error(`GLSL link error: ${msg}`);
    }
    return prog;
  }

  _cacheUniforms() {
    const gl = this.gl;
    const pB = this.programs.burst;
    const pS = this.programs.sharpen;
    const pC = this.programs.color;

    this.uniforms = {
      burst: {
        u_baseTex: gl.getUniformLocation(pB, 'u_baseTex'),
        u_incomingTex: gl.getUniformLocation(pB, 'u_incomingTex'),
        u_accumTex: gl.getUniformLocation(pB, 'u_accumTex'),
        u_texelSize: gl.getUniformLocation(pB, 'u_texelSize'),
        u_passIndex: gl.getUniformLocation(pB, 'u_passIndex'),
        u_finalize: gl.getUniformLocation(pB, 'u_finalize'),
        u_isNight: gl.getUniformLocation(pB, 'u_isNight')
      },
      sharpen: {
        u_tex: gl.getUniformLocation(pS, 'u_tex'),
        u_texelSize: gl.getUniformLocation(pS, 'u_texelSize'),
        u_sharpness: gl.getUniformLocation(pS, 'u_sharpness'),
        u_mode: gl.getUniformLocation(pS, 'u_mode'),
        u_focusPoint: gl.getUniformLocation(pS, 'u_focusPoint'),
        u_faceCount: gl.getUniformLocation(pS, 'u_faceCount')
      },
      color: {
        u_tex: gl.getUniformLocation(pC, 'u_tex'),
        u_texelSize: gl.getUniformLocation(pC, 'u_texelSize'),
        u_profile: gl.getUniformLocation(pC, 'u_profile'),
        u_mode: gl.getUniformLocation(pC, 'u_mode'),
        u_intensity: gl.getUniformLocation(pC, 'u_intensity'),
        u_zoom: gl.getUniformLocation(pC, 'u_zoom'),
        u_ev: gl.getUniformLocation(pC, 'u_ev'),
        u_wb: gl.getUniformLocation(pC, 'u_wb'),
        u_contrast: gl.getUniformLocation(pC, 'u_contrast'),
        u_cropScale: gl.getUniformLocation(pC, 'u_cropScale'),
        u_aspect: gl.getUniformLocation(pC, 'u_aspect')
      }
    };
  }

  _createPoolTexture(width, height, isFloat16) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    // Strict no-mipmaps, gl.LINEAR only
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    if (isFloat16 && this.supportsRGBA16F) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, width, height, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  _createFBOForTexture(tex) {
    const gl = this.gl;
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, complete: status === gl.FRAMEBUFFER_COMPLETE };
  }

  /**
   * Pre-allocate or resize the fixed 4-texture pool (base, incoming, ping, pong).
   */
  ensureTexturePool(width, height) {
    if (
      this.pool.width === width &&
      this.pool.height === height &&
      this.pool.base &&
      this.pool.incoming &&
      this.pool.ping &&
      this.pool.pong
    ) {
      return;
    }

    this._releasePoolOnly();

    this.pool.width = width;
    this.pool.height = height;
    this.pool.base = this._createPoolTexture(width, height, false);     // RGBA8
    this.pool.incoming = this._createPoolTexture(width, height, false); // RGBA8
    this.pool.ping = this._createPoolTexture(width, height, true);      // RGBA16F
    this.pool.pong = this._createPoolTexture(width, height, true);      // RGBA16F

    const resBase = this._createFBOForTexture(this.pool.base);
    let resPing = this._createFBOForTexture(this.pool.ping);
    let resPong = this._createFBOForTexture(this.pool.pong);

    // Graceful fallback if GPU fails RGBA16F framebuffer completeness
    if ((!resPing.complete || !resPong.complete) && this.supportsRGBA16F) {
      console.warn('RGBA16F FBO incomplete on this GPU — falling back safely to RGBA8.');
      const gl = this.gl;
      gl.deleteFramebuffer(resPing.fbo);
      gl.deleteFramebuffer(resPong.fbo);
      gl.deleteTexture(this.pool.ping);
      gl.deleteTexture(this.pool.pong);
      this.supportsRGBA16F = false;

      this.pool.ping = this._createPoolTexture(width, height, false);
      this.pool.pong = this._createPoolTexture(width, height, false);
      resPing = this._createFBOForTexture(this.pool.ping);
      resPong = this._createFBOForTexture(this.pool.pong);
    }

    if (!resBase.complete) {
      throw new Error('Base WebGL2 framebuffer incomplete.');
    }

    this.pool.fboBase = resBase.fbo;
    this.pool.fboPing = resPing.fbo;
    this.pool.fboPong = resPong.fbo;
  }

  _releasePoolOnly() {
    if (!this.gl) return;
    const gl = this.gl;
    if (this.pool.fboBase) gl.deleteFramebuffer(this.pool.fboBase);
    if (this.pool.fboPing) gl.deleteFramebuffer(this.pool.fboPing);
    if (this.pool.fboPong) gl.deleteFramebuffer(this.pool.fboPong);
    if (this.pool.base) gl.deleteTexture(this.pool.base);
    if (this.pool.incoming) gl.deleteTexture(this.pool.incoming);
    if (this.pool.ping) gl.deleteTexture(this.pool.ping);
    if (this.pool.pong) gl.deleteTexture(this.pool.pong);

    this.pool = {
      width: 0,
      height: 0,
      base: null,
      incoming: null,
      ping: null,
      pong: null,
      fboBase: null,
      fboPing: null,
      fboPong: null
    };
  }

  _uploadFrameAndClose(tex, bitmap, targetW, targetH) {
    const gl = this.gl;

    try {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      if (bitmap.width === targetW && bitmap.height === targetH) {
        try {
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
        } catch {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
        }
      } else {
        // Fallback resize path when source dimensions differ from capped pool size
        const tmp = document.createElement('canvas');
        tmp.width = targetW;
        tmp.height = targetH;
        const ctx = tmp.getContext('2d', { alpha: false });
        ctx.drawImage(bitmap, 0, 0, targetW, targetH);
        try {
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, tmp);
        } catch {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tmp);
        }
        tmp.width = 0;
        tmp.height = 0;
      }
      gl.bindTexture(gl.TEXTURE_2D, null);
    } finally {
      if (bitmap && typeof bitmap.close === 'function') {
        bitmap.close();
      } else if (bitmap && 'width' in bitmap) {
        bitmap.width = 0;
        bitmap.height = 0;
      }
    }
  }

  _computeAspectCrop(width, height, aspectMode) {
    const srcAspect = width / height;
    const isPortrait = height > width;
    const targetAspect = aspectMode === '16:9' ? (isPortrait ? 9 / 16 : 16 / 9) : isPortrait ? 3 / 4 : 4 / 3;

    let outW = width;
    let outH = height;
    let cropX = 1.0;
    let cropY = 1.0;

    if (Math.abs(srcAspect - targetAspect) > 0.01) {
      if (srcAspect > targetAspect) {
        // Crop horizontally
        cropX = targetAspect / srcAspect;
        outW = Math.max(2, Math.round(width * cropX) & ~1);
      } else {
        // Crop vertically
        cropY = srcAspect / targetAspect;
        outH = Math.max(2, Math.round(height * cropY) & ~1);
      }
    }

    return { outW, outH, cropX, cropY, outAspect: outW / outH };
  }

  async _encodeCanvasToJpegBlob(w, h) {
    if (this.useOffscreen && typeof this.canvas.convertToBlob === 'function') {
      try {
        const b = await this.canvas.convertToBlob({ type: 'image/jpeg', quality: 0.95 });
        if (b) return b;
      } catch {
        // Fall through to 2D HTMLCanvasElement copy for mobile drivers where OffscreenCanvas WebGL readback fails
      }
    }

    if (!this.useOffscreen && typeof this.canvas.toBlob === 'function') {
      const b = await new Promise((resolve) => this.canvas.toBlob((res) => resolve(res), 'image/jpeg', 0.95));
      if (b) return b;
    }

    const out = document.createElement('canvas');
    out.width = w;
    out.height = h;
    const ctx = out.getContext('2d', { alpha: false });
    ctx.drawImage(this.canvas, 0, 0, w, h);
    const blob = await new Promise((resolve) => out.toBlob((res) => resolve(res), 'image/jpeg', 0.95));
    if (blob) {
      out.width = 0;
      out.height = 0;
      return blob;
    }

    const dataUrl = out.toDataURL('image/jpeg', 0.95);
    out.width = 0;
    out.height = 0;
    return (await fetch(dataUrl)).blob();
  }

  /**
   * Process 1..5 burst ImageBitmaps (index 0 = sharpest frame) through the 3-stage pipeline.
   * Immediately closes all ImageBitmaps after GPU upload.
   * @param {ImageBitmap[]} frames
   * @param {Object} options
   * @returns {Promise<{ blob: Blob, width: number, height: number, durationMs: number }>}
   */
  async processBurst(frames, options = {}) {
    if (!frames || frames.length === 0) {
      throw new Error('No burst frames provided.');
    }

    const t0 = performance.now();
    if (this.gl && this.gl.isContextLost()) {
      this.contextLost = true;
      this.programs = null;
      this._initPromise = null;
    }
    await this.init();
    if (this.contextLost || !this.gl || this.gl.isContextLost()) {
      throw new Error('WebGL2 context lost during processing.');
    }

    const gl = this.gl;
    const { width, height } = computeCapped8MPSize(frames[0].width, frames[0].height);
    this.ensureTexturePool(width, height);

    const profile = options.profile ?? 1;
    const modeIndex = options.modeIndex ?? 0; // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
    const intensity = options.intensity ?? 0.85;
    const zoom = options.zoom ?? 1.0;
    const aspectMode = options.aspectMode ?? '4:3';
    const ev = options.ev ?? 0.0;
    const wb = options.wb ?? 0.0;
    const contrast = options.contrast ?? 1.0;
    const proSharpness = options.proSharpness ?? 1.0;

    // Dynamic sharpness scaling: 0.45 at 1x up to 1.05 at 4x+ (scaled by PRO slider in PRO mode)
    const baseSharpness = 0.45 + 0.60 * Math.min(1.0, Math.max(0.0, (zoom - 1.0) / 3.0));
    const sharpness = modeIndex === 3 ? baseSharpness * proSharpness : baseSharpness;
    const crop = this._computeAspectCrop(width, height, aspectMode);

    try {
      gl.bindVertexArray(this.vao);

      // =========================================================================
      // PASS 1: Burst Merge (Ping-Pong RGBA16F accumulation)
      // =========================================================================
      gl.viewport(0, 0, width, height);
      const pBurst = this.programs.burst;
      const uBurst = this.uniforms.burst;
      gl.useProgram(pBurst);
      gl.uniform2f(uBurst.u_texelSize, 1 / width, 1 / height);
      gl.uniform1f(uBurst.u_isNight, modeIndex === 2 ? 1.0 : 0.0);

      // Upload sharpest reference frame (index 0) to `base` and immediately close bitmap
      this._uploadFrameAndClose(this.pool.base, frames[0], width, height);
      frames[0] = null;

      let accumReadTex = this.pool.ping;
      let accumWriteFbo = this.pool.fboPong;
      let accumWriteTex = this.pool.pong;

      // Step 0: initialize accumulator from `base`
      gl.bindFramebuffer(gl.FRAMEBUFFER, accumWriteFbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.pool.base);
      gl.uniform1i(uBurst.u_baseTex, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.pool.incoming);
      gl.uniform1i(uBurst.u_incomingTex, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, accumReadTex);
      gl.uniform1i(uBurst.u_accumTex, 2);
      gl.uniform1i(uBurst.u_passIndex, 0);
      gl.uniform1i(uBurst.u_finalize, frames.length === 1 ? 1 : 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // Swap Ping-Pong
      [accumReadTex, accumWriteTex] = [accumWriteTex, accumReadTex];
      accumWriteFbo = accumWriteTex === this.pool.ping ? this.pool.fboPing : this.pool.fboPong;

      // Steps 1..N-1: align & accumulate incoming frames
      for (let i = 1; i < frames.length; i++) {
        this._uploadFrameAndClose(this.pool.incoming, frames[i], width, height);
        frames[i] = null;

        gl.bindFramebuffer(gl.FRAMEBUFFER, accumWriteFbo);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.pool.base);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.pool.incoming);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, accumReadTex);
        gl.uniform1i(uBurst.u_passIndex, i);
        gl.uniform1i(uBurst.u_finalize, i === frames.length - 1 ? 1 : 0);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

        [accumReadTex, accumWriteTex] = [accumWriteTex, accumReadTex];
        accumWriteFbo = accumWriteTex === this.pool.ping ? this.pool.fboPing : this.pool.fboPong;
      }

      // =========================================================================
      // PASS 2: Smart Sharpen + Mode-Specific Optical Bokeh / Night Denoise / DOC
      // =========================================================================
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.pool.fboBase);
      gl.viewport(0, 0, width, height);
      const pSharp = this.programs.sharpen;
      const uSharp = this.uniforms.sharpen;
      gl.useProgram(pSharp);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, accumReadTex);
      gl.uniform1i(uSharp.u_tex, 0);
      gl.uniform2f(uSharp.u_texelSize, 1 / width, 1 / height);
      gl.uniform1f(uSharp.u_sharpness, sharpness);
      gl.uniform1i(uSharp.u_mode, modeIndex);
      gl.uniform2f(uSharp.u_focusPoint, options.focusX ?? 0.5, options.focusY ?? 0.42);

      const faces = options.faceBoxes || [];
      gl.uniform1i(uSharp.u_faceCount, Math.min(faces.length, 4));
      for (let i = 0; i < 4; i++) {
        const loc = gl.getUniformLocation(pSharp, `u_faceBoxes[${i}]`);
        if (i < faces.length) {
          const b = faces[i];
          gl.uniform4f(loc, b.cx, b.cy, b.rx, b.ry);
        } else {
          gl.uniform4f(loc, 0.5, 0.42, 0.2, 0.2);
        }
      }
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // =========================================================================
      // PASS 3: Color Science & Aspect/Zoom Export -> default OffscreenCanvas framebuffer
      // =========================================================================
      this.canvas.width = crop.outW;
      this.canvas.height = crop.outH;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, crop.outW, crop.outH);

      const pColor = this.programs.color;
      const uColor = this.uniforms.color;
      gl.useProgram(pColor);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.pool.base);
      gl.uniform1i(uColor.u_tex, 0);
      gl.uniform2f(uColor.u_texelSize, 1 / width, 1 / height);
      gl.uniform1i(uColor.u_profile, profile);
      gl.uniform1i(uColor.u_mode, modeIndex);
      gl.uniform1f(uColor.u_intensity, intensity);
      gl.uniform1f(uColor.u_zoom, zoom);
      gl.uniform1f(uColor.u_ev, ev);
      gl.uniform1f(uColor.u_wb, wb);
      gl.uniform1f(uColor.u_contrast, contrast);
      gl.uniform2f(uColor.u_cropScale, crop.cropX, crop.cropY);
      gl.uniform1f(uColor.u_aspect, crop.outAspect);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      gl.bindVertexArray(null);
      gl.finish();

      const blob = await this._encodeCanvasToJpegBlob(crop.outW, crop.outH);

      return {
        blob,
        width: crop.outW,
        height: crop.outH,
        durationMs: Math.round(performance.now() - t0),
        sharpnessUsed: sharpness
      };
    } finally {
      // Ensure any unconsumed bitmaps are closed even on error
      for (let i = 0; i < frames.length; i++) {
        if (frames[i] && typeof frames[i].close === 'function') {
          frames[i].close();
          frames[i] = null;
        }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      for (let i = 0; i < 3; i++) {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_2D, null);
      }
      this.canvas.width = 2;
      this.canvas.height = 2;
    }
  }
}
