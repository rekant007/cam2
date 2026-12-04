/**
 * Lumora WebGL2 Computational Photography Engine
 * 100% client-side, low-RAM safe (max 1920px buffer, immediate GPU disposal).
 * Implements multi-frame burst alignment, YCbCr bilateral chroma denoising,
 * Smart HDR local tone mapping, Apple-calibrated color science,
 * frequency-separated micro-sharpening, and optical disc Portrait bokeh.
 */

const VS_QUAD = `#version 300 es
precision highp float;
in vec2 a_position;
out vec2 v_uv;
void main() {
  v_uv = a_position * 0.5 + 0.5;
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`;

// Pass 1: Multi-frame burst alignment + robust temporal noise fusion
const FS_BURST_ALIGN = `#version 300 es
precision highp float;

uniform sampler2D u_frame0;
uniform sampler2D u_frame1;
uniform sampler2D u_frame2;
uniform int u_frameCount;
uniform vec2 u_texelSize;
uniform float u_isNight;

in vec2 v_uv;
out vec4 fragColor;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// 5-tap patch luminance descriptor for fast sub-pixel/micro-shake alignment
float patchDiff(sampler2D tex, vec2 uv, vec2 shift, float c0, float u0, float d0, float l0, float r0) {
  vec2 base = uv + shift * u_texelSize;
  float cc = luma(texture(tex, base).rgb);
  float cu = luma(texture(tex, base + vec2(0.0, u_texelSize.y)).rgb);
  float cd = luma(texture(tex, base - vec2(0.0, u_texelSize.y)).rgb);
  float cl = luma(texture(tex, base - vec2(u_texelSize.x, 0.0)).rgb);
  float cr = luma(texture(tex, base + vec2(u_texelSize.x, 0.0)).rgb);
  return abs(cc - c0) + 0.5 * (abs(cu - u0) + abs(cd - d0) + abs(cl - l0) + abs(cr - r0));
}

vec3 sampleAligned(sampler2D tex, vec2 uv, float c0, float u0, float d0, float l0, float r0, out float bestErr) {
  vec2 bestShift = vec2(0.0);
  bestErr = 1e6;

  // 9-point local alignment search (-2, 0, +2 px) handles handheld micro-shake
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 sh = vec2(float(dx), float(dy)) * 2.0;
      float err = patchDiff(tex, uv, sh, c0, u0, d0, l0, r0);
      if (err < bestErr) {
        bestErr = err;
        bestShift = sh;
      }
    }
  }

  // Sub-refine +/- 1 px around best coarse shift
  vec2 fineShift = bestShift;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) continue;
      vec2 sh = bestShift + vec2(float(dx), float(dy));
      float err = patchDiff(tex, uv, sh, c0, u0, d0, l0, r0);
      if (err < bestErr) {
        bestErr = err;
        fineShift = sh;
      }
    }
  }

  return texture(tex, uv + fineShift * u_texelSize).rgb;
}

void main() {
  vec3 refRGB = texture(u_frame0, v_uv).rgb;
  if (u_frameCount <= 1) {
    fragColor = vec4(refRGB, 1.0);
    return;
  }

  float c0 = luma(refRGB);
  float u0 = luma(texture(u_frame0, v_uv + vec2(0.0, u_texelSize.y)).rgb);
  float d0 = luma(texture(u_frame0, v_uv - vec2(0.0, u_texelSize.y)).rgb);
  float l0 = luma(texture(u_frame0, v_uv - vec2(u_texelSize.x, 0.0)).rgb);
  float r0 = luma(texture(u_frame0, v_uv + vec2(u_texelSize.x, 0.0)).rgb);

  float sigma = mix(0.018, 0.032, u_isNight);
  vec3 accum = refRGB;
  float totalW = 1.0;

  float err1 = 0.0;
  vec3 f1 = sampleAligned(u_frame1, v_uv, c0, u0, d0, l0, r0, err1);
  vec3 diff1 = f1 - refRGB;
  float w1 = exp(-dot(diff1, diff1) / (sigma + 1e-5)) * exp(-err1 * 6.5);
  accum += f1 * w1;
  totalW += w1;

  if (u_frameCount >= 3) {
    float err2 = 0.0;
    vec3 f2 = sampleAligned(u_frame2, v_uv, c0, u0, d0, l0, r0, err2);
    vec3 diff2 = f2 - refRGB;
    float w2 = exp(-dot(diff2, diff2) / (sigma + 1e-5)) * exp(-err2 * 6.5);
    accum += f2 * w2;
    totalW += w2;
  }

  fragColor = vec4(accum / totalW, 1.0);
}
`;

// Pass 2: Separable Gaussian blur on downsampled 1/4-res illumination map
const FS_BLUR_SEPARABLE = `#version 300 es
precision highp float;

uniform sampler2D u_tex;
uniform vec2 u_direction; // texelSize * direction * stride

in vec2 v_uv;
out vec4 fragColor;

void main() {
  // 9-tap Gaussian weights (sigma ~ 2.4)
  float w0 = 0.227027;
  float w1 = 0.1945946;
  float w2 = 0.1216216;
  float w3 = 0.054054;
  float w4 = 0.016216;

  vec3 sum = texture(u_tex, v_uv).rgb * w0;
  sum += (texture(u_tex, v_uv + u_direction * 1.0).rgb + texture(u_tex, v_uv - u_direction * 1.0).rgb) * w1;
  sum += (texture(u_tex, v_uv + u_direction * 2.0).rgb + texture(u_tex, v_uv - u_direction * 2.0).rgb) * w2;
  sum += (texture(u_tex, v_uv + u_direction * 3.0).rgb + texture(u_tex, v_uv - u_direction * 3.0).rgb) * w3;
  sum += (texture(u_tex, v_uv + u_direction * 4.0).rgb + texture(u_tex, v_uv - u_direction * 4.0).rgb) * w4;

  float l = dot(sum, vec3(0.2126, 0.7152, 0.0722));
  fragColor = vec4(sum, l);
}
`;

// Pass 3: YCbCr Chroma Denoise + Local Tone Mapping (Smart HDR) + Apple Color Science
const FS_SMART_HDR = `#version 300 es
precision highp float;

uniform sampler2D u_burstTex;
uniform sampler2D u_localTex;
uniform vec2 u_texelSize;

uniform int u_mode; // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
uniform float u_ev;
uniform float u_wb;
uniform float u_contrast;
uniform float u_shadowLift;
uniform float u_highlightComp;
uniform float u_clarity;
uniform float u_chromaStrength;

in vec2 v_uv;
out vec4 fragColor;

// BT.709 RGB <-> YCbCr
vec3 rgb2ycbcr(vec3 rgb) {
  float y  = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  float cb = (rgb.b - y) / 1.8556;
  float cr = (rgb.r - y) / 1.5748;
  return vec3(y, cb, cr);
}

vec3 ycbcr2rgb(vec3 ycc) {
  float y = ycc.x;
  float cb = ycc.y;
  float cr = ycc.z;
  float r = y + 1.5748 * cr;
  float b = y + 1.8556 * cb;
  float g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
  return clamp(vec3(r, g, b), 0.0, 1.0);
}

void main() {
  vec3 centerRGB = texture(u_burstTex, v_uv).rgb;
  vec3 centerYCC = rgb2ycbcr(centerRGB);
  float centerY = centerYCC.x;

  // 1. Joint Bilateral Chroma Denoise + Shadow-Safe Luminance Micro-Denoise
  vec2 chromaAccum = centerYCC.yz;
  float chromaWeight = 1.0;
  float lumaAccum = centerY;
  float lumaWeight = 1.0;

  float stepScale = (u_mode == 2) ? 1.8 : 1.25; // wider kernel in Night mode
  float rangeSigma = (u_mode == 2) ? 0.11 : 0.075;
  float lumaDenoiseSigma = (u_mode == 2) ? 0.045 : 0.026;
  float shadowDenoiseAmt = (u_mode == 4) ? 0.0 : mix(0.55, 0.18, smoothstep(0.08, 0.45, centerY));

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) continue;
      vec2 off = vec2(float(dx), float(dy)) * u_texelSize * stepScale;
      vec3 nYCC = rgb2ycbcr(texture(u_burstTex, v_uv + off).rgb);
      float dyVal = abs(nYCC.x - centerY);
      float spatialW = (dx == 0 || dy == 0) ? 0.85 : 0.6;
      float w = spatialW * exp(-(dyVal * dyVal) / (2.0 * rangeSigma * rangeSigma));
      chromaAccum += nYCC.yz * w;
      chromaWeight += w;

      float wl = spatialW * exp(-(dyVal * dyVal) / (2.0 * lumaDenoiseSigma * lumaDenoiseSigma));
      lumaAccum += nYCC.x * wl;
      lumaWeight += wl;
    }
  }

  // Outer cardinal taps to crush low-frequency budget-sensor color blotches
  if (u_chromaStrength > 0.3) {
    float outerDist = stepScale * 2.4;
    vec2 dirs[4] = vec2[4](vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0));
    for (int i = 0; i < 4; i++) {
      vec3 nYCC = rgb2ycbcr(texture(u_burstTex, v_uv + dirs[i] * u_texelSize * outerDist).rgb);
      float dyVal = abs(nYCC.x - centerY);
      float w = 0.55 * exp(-(dyVal * dyVal) / (2.0 * rangeSigma * rangeSigma));
      chromaAccum += nYCC.yz * w;
      chromaWeight += w;
    }
  }

  float cleanY = mix(centerY, lumaAccum / lumaWeight, shadowDenoiseAmt);
  vec2 cleanCbCr = mix(centerYCC.yz, chromaAccum / chromaWeight, clamp(u_chromaStrength, 0.0, 1.0));
  vec3 rgbClean = ycbcr2rgb(vec3(cleanY, cleanCbCr));

  // 2. Exposure Compensation (Highlight-aware EV scaling)
  float evGain = exp2(u_ev * 0.85);
  vec3 rgbExp = rgbClean * evGain;
  // Soft knee compression when +EV pushes above 1.0
  rgbExp = rgbExp / (1.0 + max(rgbExp - 0.88, 0.0) * 0.45);
  rgbExp = clamp(rgbExp, 0.0, 1.0);

  vec3 yccExp = rgb2ycbcr(rgbExp);
  float Y = yccExp.x;
  float localY = clamp(texture(u_localTex, v_uv).a * evGain, 0.0, 1.0);

  // 3. Mode-specific Local Tone Mapping
  if (u_mode == 4) {
    // DOC Mode: Adaptive Illumination Normalization + Crisp Scan Contrast
    float illum = max(localY, 0.16);
    float normY = clamp(Y / illum, 0.0, 1.35);
    // Remap paper background cleanly toward bright white & ink toward crisp black
    float docY = smoothstep(0.26, 0.96, normY);
    docY = mix(normY * 0.95, docY, 0.72);
    docY = clamp(docY, 0.02, 0.99);

    // Suppress paper yellowing/shadow color cast while retaining pen/highlighter ink color
    float chromaMag = length(yccExp.yz);
    float inkMask = smoothstep(0.03, 0.14, chromaMag) * (1.0 - smoothstep(0.72, 0.94, docY));
    vec2 docCbCr = yccExp.yz * mix(0.25, 1.15, inkMask);
    fragColor = vec4(ycbcr2rgb(vec3(docY, docCbCr)), 1.0);
    return;
  }

  // Smart HDR: Edge-safe Logarithmic Shadow Lift + Black-Point Anchor
  float guidedY = mix(Y, localY, 0.35);
  float shadowRegion = pow(1.0 - smoothstep(0.04, 0.56, guidedY), 1.45);
  float blackAnchor = (u_mode == 2) ? smoothstep(0.018, 0.09, Y) : smoothstep(0.008, 0.045, Y);
  float shadowK = (u_mode == 2) ? 5.6 : 3.6;
  float logLift = log(1.0 + shadowK * Y) / log(1.0 + shadowK);
  float Y_shadow = mix(Y, logLift, clamp(u_shadowLift * shadowRegion * blackAnchor, 0.0, 0.85));

  // Highlight Recovery (compresses near-clipping bright skies while keeping clean luminosity)
  float hiRegion = smoothstep(0.68, 0.99, guidedY);
  float over = max(Y_shadow - 0.72, 0.0);
  float Y_hi = Y_shadow - over * (u_highlightComp * 0.45 * hiRegion);

  // Halo-Free Edge-Aware Local Micro-Contrast (Photonic Engine Clarity)
  float rawLocalDiff = Y_hi - localY;
  float edgeStop = exp(-(rawLocalDiff * rawLocalDiff) / 0.022);
  float localDetail = clamp(rawLocalDiff * edgeStop, -0.055, 0.055);
  float midtoneMask = 1.0 - abs(2.0 * clamp(Y_hi, 0.0, 1.0) - 1.0) * 0.45;
  float Y_clarity = clamp(Y_hi + u_clarity * localDetail * midtoneMask, 0.0, 1.0);

  // Subtle Apple Filmic S-Curve + User Contrast
  float scurve = Y_clarity * Y_clarity * (3.0 - 2.0 * Y_clarity);
  float Y_filmic = mix(Y_clarity, scurve, (u_mode == 2) ? 0.18 : 0.24);
  Y_filmic = clamp((Y_filmic - 0.5) * u_contrast + 0.5, 0.0, 1.0);

  // Reconstruct RGB preserving ratio, with gentle specular highlight rolloff
  float ratio = Y_filmic / max(Y, 1e-4);
  vec3 rgbTone = rgbExp * ratio;
  // Soft highlight desaturation like natural iPhone sensor rolloff
  float hiRoll = smoothstep(0.84, 1.0, Y_filmic);
  rgbTone = mix(rgbTone, vec3(Y_filmic), hiRoll * 0.28);
  rgbTone = clamp(rgbTone, 0.0, 1.0);

  // 4. Apple Color Science Calibration
  // Subtle warm baseline white point + user WB adjustment
  float wbTotal = u_wb + ((u_mode == 1) ? 0.12 : 0.07);
  vec3 wbMult = vec3(1.0 + wbTotal * 0.11, 1.0 + wbTotal * 0.015, 1.0 - wbTotal * 0.10);
  rgbTone = clamp(rgbTone * wbMult, 0.0, 1.0);

  vec3 finalYCC = rgb2ycbcr(rgbTone);
  // Skin-tone protection mask (warm orange-gold-brown sector in YCbCr)
  float skinW = smoothstep(0.012, 0.065, finalYCC.z)
              * smoothstep(0.025, -0.055, finalYCC.y)
              * (1.0 - smoothstep(0.20, 0.34, finalYCC.z));

  // Natural vibrance boost on skies & foliage while protecting skin from oversaturation
  float chromaLen = length(finalYCC.yz);
  float vibranceBoost = (1.0 - smoothstep(0.08, 0.32, chromaLen)) * (u_mode == 2 ? 0.14 : 0.22);
  float satScale = mix(1.0 + vibranceBoost, 0.96, skinW * 0.85);
  finalYCC.yz *= satScale;

  // Subtle golden warmth on skin midtones to counter budget sensor green/gray cast
  finalYCC.z += skinW * 0.008;
  finalYCC.y -= skinW * 0.004;

  // Gentle sky depth (deepen crisp blues slightly without clipping)
  float skyW = smoothstep(0.04, 0.16, finalYCC.y) * smoothstep(0.35, 0.85, finalYCC.x);
  finalYCC.x = clamp(finalYCC.x - skyW * 0.035, 0.0, 1.0);

  fragColor = vec4(ycbcr2rgb(finalYCC), 1.0);
}
`;

// Pass 4: Frequency-Separated Edge-Masked Micro-Sharpening + Portrait Optical Bokeh
const FS_SHARPEN_BOKEH = `#version 300 es
precision highp float;

uniform sampler2D u_tex;
uniform vec2 u_texelSize;

uniform int u_mode; // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
uniform float u_sharpness;
uniform float u_coringLow;
uniform float u_coringHigh;

// Portrait depth & face controls
uniform vec2 u_focusPoint; // UV space (0..1, 0=bottom, 1=top)
uniform int u_faceCount;
uniform vec4 u_faceBoxes[4]; // (cx, cy, rx, ry) in UV space

in vec2 v_uv;
out vec4 fragColor;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float computeCoC(vec2 uv) {
  if (u_faceCount > 0) {
    float minD = 10.0;
    for (int i = 0; i < 4; i++) {
      if (i >= u_faceCount) break;
      vec4 box = u_faceBoxes[i];
      // Extend ellipse downward to keep hair, neck, and shoulders crisp
      vec2 rel = uv - vec2(box.x, box.y - box.w * 0.45);
      vec2 rad = vec2(max(box.z * 1.45, 0.13), max(box.w * 2.1, 0.24));
      float d = length(rel / rad);
      minD = min(minD, d);
    }
    return smoothstep(0.78, 1.45, minD);
  } else {
    // Portrait focal plane centered around tap point with natural torso extension
    vec2 rel = uv - vec2(u_focusPoint.x, u_focusPoint.y - 0.06);
    vec2 rad = vec2(0.23, 0.36);
    float d = length(rel / rad);
    return smoothstep(0.75, 1.48, d);
  }
}

void main() {
  vec3 center = texture(u_tex, v_uv).rgb;
  float cY = luma(center);

  // Portrait Optical Disc Bokeh (Vogel 16-tap spiral)
  float coc = 0.0;
  vec3 baseColor = center;

  if (u_mode == 1) {
    coc = computeCoC(v_uv);
    if (coc > 0.02) {
      float maxRadius = 13.5 * coc;
      vec3 bokehAccum = center;
      float bokehW = 1.0;
      const float GOLDEN_ANGLE = 2.39996323;

      for (int i = 1; i <= 16; i++) {
        float fi = float(i);
        float r = sqrt(fi / 16.0) * maxRadius;
        float theta = fi * GOLDEN_ANGLE;
        vec2 off = vec2(cos(theta), sin(theta)) * r * u_texelSize;
        vec2 sampleUV = clamp(v_uv + off, vec2(0.001), vec2(0.999));
        vec3 sCol = texture(u_tex, sampleUV).rgb;
        float sCoC = computeCoC(sampleUV);
        // Prevent background blur from bleeding onto foreground subject edges
        float fgGuard = mix(1.0, smoothstep(0.1, 0.55, sCoC), 0.72);
        // Specular highlight bokeh orb emphasis
        float sLuma = luma(sCol);
        float orbBoost = 1.0 + 2.2 * smoothstep(0.70, 0.98, sLuma);
        float w = fgGuard * orbBoost;
        bokehAccum += sCol * w;
        bokehW += w;
      }
      baseColor = mix(center, bokehAccum / bokehW, smoothstep(0.02, 0.35, coc));
    }

    // Subtle Studio Key-Light warmth on subject + gentle background vignette
    float subjectMask = 1.0 - coc;
    baseColor *= mix(0.90, 1.04, subjectMask);
    baseColor = clamp(baseColor, 0.0, 1.0);
  }

  // Frequency-Separated Edge-Masked Unsharp Masking
  vec2 dx = vec2(u_texelSize.x, 0.0);
  vec2 dy = vec2(0.0, u_texelSize.y);

  float yTL = luma(texture(u_tex, v_uv - dx + dy).rgb);
  float yTC = luma(texture(u_tex, v_uv + dy).rgb);
  float yTR = luma(texture(u_tex, v_uv + dx + dy).rgb);
  float yML = luma(texture(u_tex, v_uv - dx).rgb);
  float yMR = luma(texture(u_tex, v_uv + dx).rgb);
  float yBL = luma(texture(u_tex, v_uv - dx - dy).rgb);
  float yBC = luma(texture(u_tex, v_uv - dy).rgb);
  float yBR = luma(texture(u_tex, v_uv + dx - dy).rgb);

  float blur3 = (cY * 4.0 + (yTC + yBC + yML + yMR) * 2.0 + (yTL + yTR + yBL + yBR)) / 16.0;
  float highPass = cY - blur3;

  // Sobel edge magnitude
  float gx = (yTR + 2.0 * yMR + yBR) - (yTL + 2.0 * yML + yBL);
  float gy = (yTL + 2.0 * yTC + yTR) - (yBL + 2.0 * yBC + yBR);
  float edgeMag = sqrt(gx * gx + gy * gy);

  // Noise coring prevents flat-surface sensor grain amplification
  float coring = smoothstep(u_coringLow, u_coringHigh, abs(highPass));
  float edgeMask = smoothstep(0.035, 0.18, edgeMag);

  float sharpGain = u_sharpness;
  if (u_mode == 1) {
    // Only sharpen the subject in Portrait mode, leave bokeh creamy
    sharpGain *= (1.0 - coc * 0.92);
  } else if (u_mode == 4) {
    // DOC mode: add wider 2px deconvolution tap for ultra-crisp text edges
    float y2U = luma(texture(u_tex, v_uv + dy * 2.2).rgb);
    float y2D = luma(texture(u_tex, v_uv - dy * 2.2).rgb);
    float y2L = luma(texture(u_tex, v_uv - dx * 2.2).rgb);
    float y2R = luma(texture(u_tex, v_uv + dx * 2.2).rgb);
    float blur5 = (blur3 * 2.0 + (y2U + y2D + y2L + y2R) * 0.5) / 4.0;
    highPass = mix(highPass, cY - blur5, 0.48);
  }

  float delta = highPass * sharpGain * mix(0.32, 1.0, edgeMask) * coring;
  // Clamp overshoot to prevent bright/dark ringing artifacts
  delta = clamp(delta, -0.18, 0.18);

  vec3 sharpened = clamp(baseColor + vec3(delta), 0.0, 1.0);
  fragColor = vec4(sharpened, 1.0);
}
`;

// Real-time Viewfinder Preview Shader (Lightweight single-pass for 30fps live camera)
const FS_PREVIEW = `#version 300 es
precision highp float;

uniform sampler2D u_videoTex;
uniform vec2 u_texelSize;
uniform int u_mode; // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
uniform float u_ev;
uniform float u_wb;
uniform float u_contrast;
uniform float u_sharpness;
uniform float u_mirror;
uniform vec2 u_focusPoint;

in vec2 v_uv;
out vec4 fragColor;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
  vec2 uv = vec2(u_mirror > 0.5 ? (1.0 - v_uv.x) : v_uv.x, v_uv.y);
  vec3 c = texture(u_videoTex, uv).rgb;

  // Subtle live sharpening preview
  if (u_sharpness > 0.05) {
    vec3 n = texture(u_videoTex, uv + vec2(0.0, u_texelSize.y)).rgb;
    vec3 s = texture(u_videoTex, uv - vec2(0.0, u_texelSize.y)).rgb;
    vec3 e = texture(u_videoTex, uv + vec2(u_texelSize.x, 0.0)).rgb;
    vec3 w = texture(u_videoTex, uv - vec2(u_texelSize.x, 0.0)).rgb;
    vec3 blur = (c * 4.0 + n + s + e + w) / 8.0;
    vec3 hp = c - blur;
    float amt = (u_mode == 4 ? 1.15 : 0.35) * u_sharpness;
    c = clamp(c + hp * amt, 0.0, 1.0);
  }

  // Exposure
  float gain = exp2(u_ev * 0.85);
  c *= gain;
  c = c / (1.0 + max(c - 0.88, 0.0) * 0.45);
  c = clamp(c, 0.0, 1.0);

  // Night mode live shadow boost preview
  if (u_mode == 2) {
    c = log(1.0 + 3.2 * c) / log(4.2);
  } else if (u_mode == 4) {
    // Doc mode crisp contrast preview
    float y = luma(c);
    float docY = smoothstep(0.18, 0.86, y);
    c = mix(c, vec3(docY), 0.55);
  } else {
    // Subtle Smart HDR live shadow lift + S-curve
    float y = luma(c);
    float lift = mix(y, log(1.0 + 2.2 * y) / log(3.2), 0.38 * (1.0 - y));
    c *= (lift / max(y, 1e-4));
    c = clamp(c, 0.0, 1.0);
  }

  // Contrast
  c = clamp((c - 0.5) * u_contrast + 0.5, 0.0, 1.0);

  // White balance warmth
  float wbTotal = u_wb + (u_mode == 1 ? 0.10 : 0.05);
  c *= vec3(1.0 + wbTotal * 0.10, 1.0 + wbTotal * 0.015, 1.0 - wbTotal * 0.09);

  // Portrait subtle live depth vignette preview
  if (u_mode == 1) {
    vec2 focusUV = vec2(u_mirror > 0.5 ? (1.0 - u_focusPoint.x) : u_focusPoint.x, u_focusPoint.y);
    float d = length((uv - focusUV) / vec2(0.32, 0.45));
    float vig = 1.0 - smoothstep(0.65, 1.55, d) * 0.24;
    c *= vig;
  }

  fragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
`;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader compile error: ${info}`);
  }
  return shader;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${info}`);
  }
  return prog;
}

function createFullscreenQuad(gl) {
  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
    gl.STATIC_DRAW
  );
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, vbo };
}

/**
 * Live WebGL2 Preview Renderer for the viewfinder canvas.
 */
export class LumoraPreviewEngine {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false
    });

    if (!this.gl) {
      throw new Error('WebGL2 is not supported on this browser.');
    }

    const gl = this.gl;
    this.program = createProgram(gl, VS_QUAD, FS_PREVIEW);
    this.quad = createFullscreenQuad(gl);
    this.videoTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.bindTexture(gl.TEXTURE_2D, null);

    this.uniforms = {
      u_videoTex: gl.getUniformLocation(this.program, 'u_videoTex'),
      u_texelSize: gl.getUniformLocation(this.program, 'u_texelSize'),
      u_mode: gl.getUniformLocation(this.program, 'u_mode'),
      u_ev: gl.getUniformLocation(this.program, 'u_ev'),
      u_wb: gl.getUniformLocation(this.program, 'u_wb'),
      u_contrast: gl.getUniformLocation(this.program, 'u_contrast'),
      u_sharpness: gl.getUniformLocation(this.program, 'u_sharpness'),
      u_mirror: gl.getUniformLocation(this.program, 'u_mirror'),
      u_focusPoint: gl.getUniformLocation(this.program, 'u_focusPoint')
    };

    this.texW = 0;
    this.texH = 0;
  }

  renderFrame(video, params) {
    const gl = this.gl;
    if (!video || video.readyState < 2 || video.videoWidth === 0) return;

    const vw = video.videoWidth;
    const vh = video.videoHeight;

    // Cap live preview buffer at max 960px long edge for smooth 30fps on 3GB RAM phones
    const scale = Math.min(1, 960 / Math.max(vw, vh));
    const pw = Math.max(2, Math.round(vw * scale) & ~1);
    const ph = Math.max(2, Math.round(vh * scale) & ~1);

    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }

    gl.viewport(0, 0, pw, ph);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.videoTex);

    if (this.texW !== vw || this.texH !== vh) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
      this.texW = vw;
      this.texH = vh;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, video);
    }

    gl.useProgram(this.program);
    gl.uniform1i(this.uniforms.u_videoTex, 0);
    gl.uniform2f(this.uniforms.u_texelSize, 1 / vw, 1 / vh);
    gl.uniform1i(this.uniforms.u_mode, params.modeIndex);
    gl.uniform1f(this.uniforms.u_ev, params.ev);
    gl.uniform1f(this.uniforms.u_wb, params.wb);
    gl.uniform1f(this.uniforms.u_contrast, params.contrast);
    gl.uniform1f(this.uniforms.u_sharpness, params.sharpness);
    gl.uniform1f(this.uniforms.u_mirror, params.mirror ? 1.0 : 0.0);
    gl.uniform2f(this.uniforms.u_focusPoint, params.focusX, 1.0 - params.focusY);

    gl.bindVertexArray(this.quad.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }
}

/**
 * Full-Resolution Computational Photography Pipeline (Capture Processor).
 * Caps processing strictly at <= 1920px and immediately disposes GPU textures/FBOs.
 */
export class LumoraCaptureEngine {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 1;
    this.canvas.height = 1;

    this.gl = this.canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true
    });

    if (!this.gl) {
      throw new Error('WebGL2 is required for Lumora computational processing.');
    }

    const gl = this.gl;
    // Detect half-float renderability; gracefully fall back to RGBA8 on budget GPUs
    const hasHalfFloat = Boolean(gl.getExtension('EXT_color_buffer_half_float'));
    const hasFloat = Boolean(gl.getExtension('EXT_color_buffer_float'));
    this.useHalfFloat = hasHalfFloat || hasFloat;

    this.quad = createFullscreenQuad(gl);
    this.programs = {
      burst: createProgram(gl, VS_QUAD, FS_BURST_ALIGN),
      blur: createProgram(gl, VS_QUAD, FS_BLUR_SEPARABLE),
      hdr: createProgram(gl, VS_QUAD, FS_SMART_HDR),
      sharpen: createProgram(gl, VS_QUAD, FS_SHARPEN_BOKEH)
    };
  }

  _createTexture(width, height, source = null, filter = null) {
    const gl = this.gl;
    const tex = gl.createTexture();
    const f = filter ?? gl.LINEAR;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, f);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, f);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);

    if (source) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    } else {
      const internalFmt = this.useHalfFloat ? gl.RGBA16F : gl.RGBA8;
      const type = this.useHalfFloat ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
      gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, width, height, 0, gl.RGBA, type, null);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  _createFBO(tex) {
    const gl = this.gl;
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE && this.useHalfFloat) {
      // Fallback safely to RGBA8 if driver lied about half-float FBO completeness
      this.useHalfFloat = false;
      throw new Error('RETRY_RGBA8');
    }
    return fbo;
  }

  /**
   * Process 1..3 burst frames through the 4-pass Smart HDR pipeline.
   * @param {HTMLCanvasElement[]} frames - Raw captured canvases (already <= 1920px)
   * @param {Object} options - Mode, EV, WB, Contrast, Sharpness, focusPoint, faceBoxes
   * @returns {Promise<{blob: Blob, width: number, height: number, durationMs: number}>}
   */
  async processShot(frames, options) {
    const t0 = performance.now();
    const gl = this.gl;
    const src = frames[0];

    // Enforce strict max 1920px dimension ceiling for 3GB-4GB RAM safety
    const maxDim = 1920;
    const scale = Math.min(1, maxDim / Math.max(src.width, src.height));
    const width = Math.max(2, Math.round(src.width * scale) & ~1);
    const height = Math.max(2, Math.round(src.height * scale) & ~1);
    const quarterW = Math.max(2, Math.round(width / 4) & ~1);
    const quarterH = Math.max(2, Math.round(height / 4) & ~1);

    const texturesToDelete = [];
    const fbosToDelete = [];

    const runPipeline = () => {
      this.canvas.width = width;
      this.canvas.height = height;

      // Upload burst frames (1 to 3)
      const frameTexs = [];
      for (let i = 0; i < Math.min(frames.length, 3); i++) {
        const tex = this._createTexture(frames[i].width, frames[i].height, frames[i], gl.LINEAR);
        texturesToDelete.push(tex);
        frameTexs.push(tex);
      }

      // Intermediate FBOs (strictly allocated for this shot and deleted in finally)
      const burstTex = this._createTexture(width, height, null, gl.LINEAR);
      const localTexA = this._createTexture(quarterW, quarterH, null, gl.LINEAR);
      const localTexB = this._createTexture(quarterW, quarterH, null, gl.LINEAR);
      const toneTex = this._createTexture(width, height, null, gl.LINEAR);
      texturesToDelete.push(burstTex, localTexA, localTexB, toneTex);

      const burstFBO = this._createFBO(burstTex);
      const localFBO_A = this._createFBO(localTexA);
      const localFBO_B = this._createFBO(localTexB);
      const toneFBO = this._createFBO(toneTex);
      fbosToDelete.push(burstFBO, localFBO_A, localFBO_B, toneFBO);

      const modeIndex = options.modeIndex ?? 0;
      const preset = this._getModePreset(modeIndex, options);

      gl.bindVertexArray(this.quad.vao);

      // --- PASS 1: Burst Alignment & Temporal Noise Fusion ---
      gl.bindFramebuffer(gl.FRAMEBUFFER, burstFBO);
      gl.viewport(0, 0, width, height);
      const pBurst = this.programs.burst;
      gl.useProgram(pBurst);
      for (let i = 0; i < 3; i++) {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_2D, frameTexs[Math.min(i, frameTexs.length - 1)]);
        gl.uniform1i(gl.getUniformLocation(pBurst, `u_frame${i}`), i);
      }
      gl.uniform1i(gl.getUniformLocation(pBurst, 'u_frameCount'), frameTexs.length);
      gl.uniform2f(gl.getUniformLocation(pBurst, 'u_texelSize'), 1 / width, 1 / height);
      gl.uniform1f(gl.getUniformLocation(pBurst, 'u_isNight'), modeIndex === 2 ? 1.0 : 0.0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // --- PASS 2: Downsampled 1/4-Res Separable Gaussian Local Illumination ---
      const blurStride = modeIndex === 4 ? 2.6 : 1.65; // wider local map for DOC paper illumination
      const pBlur = this.programs.blur;
      gl.useProgram(pBlur);

      // Horizontal blur pass (burstTex -> localTexA)
      gl.bindFramebuffer(gl.FRAMEBUFFER, localFBO_A);
      gl.viewport(0, 0, quarterW, quarterH);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, burstTex);
      gl.uniform1i(gl.getUniformLocation(pBlur, 'u_tex'), 0);
      gl.uniform2f(gl.getUniformLocation(pBlur, 'u_direction'), (1 / quarterW) * blurStride, 0.0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // Vertical blur pass (localTexA -> localTexB)
      gl.bindFramebuffer(gl.FRAMEBUFFER, localFBO_B);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, localTexA);
      gl.uniform2f(gl.getUniformLocation(pBlur, 'u_direction'), 0.0, (1 / quarterH) * blurStride);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // --- PASS 3: Chroma Denoise + Smart HDR Local Tone Mapping + Apple Color Science ---
      gl.bindFramebuffer(gl.FRAMEBUFFER, toneFBO);
      gl.viewport(0, 0, width, height);
      const pHdr = this.programs.hdr;
      gl.useProgram(pHdr);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, burstTex);
      gl.uniform1i(gl.getUniformLocation(pHdr, 'u_burstTex'), 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, localTexB);
      gl.uniform1i(gl.getUniformLocation(pHdr, 'u_localTex'), 1);
      gl.uniform2f(gl.getUniformLocation(pHdr, 'u_texelSize'), 1 / width, 1 / height);

      gl.uniform1i(gl.getUniformLocation(pHdr, 'u_mode'), modeIndex);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_ev'), preset.ev);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_wb'), preset.wb);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_contrast'), preset.contrast);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_shadowLift'), preset.shadowLift);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_highlightComp'), preset.highlightComp);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_clarity'), preset.clarity);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_chromaStrength'), preset.chromaStrength);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // --- PASS 4: Frequency-Separated Micro-Sharpening + Portrait Optical Bokeh ---
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, width, height);
      const pSharp = this.programs.sharpen;
      gl.useProgram(pSharp);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, toneTex);
      gl.uniform1i(gl.getUniformLocation(pSharp, 'u_tex'), 0);
      gl.uniform2f(gl.getUniformLocation(pSharp, 'u_texelSize'), 1 / width, 1 / height);
      gl.uniform1i(gl.getUniformLocation(pSharp, 'u_mode'), modeIndex);
      gl.uniform1f(gl.getUniformLocation(pSharp, 'u_sharpness'), preset.sharpness);
      gl.uniform1f(gl.getUniformLocation(pSharp, 'u_coringLow'), preset.coringLow);
      gl.uniform1f(gl.getUniformLocation(pSharp, 'u_coringHigh'), preset.coringHigh);

      // Focus & Face regions (flip Y to match bottom-left WebGL UV)
      const fx = options.focusX ?? 0.5;
      const fy = 1.0 - (options.focusY ?? 0.42);
      gl.uniform2f(gl.getUniformLocation(pSharp, 'u_focusPoint'), fx, fy);

      const faces = options.faceBoxes || [];
      gl.uniform1i(gl.getUniformLocation(pSharp, 'u_faceCount'), Math.min(faces.length, 4));
      for (let i = 0; i < 4; i++) {
        const loc = gl.getUniformLocation(pSharp, `u_faceBoxes[${i}]`);
        if (i < faces.length) {
          const b = faces[i];
          gl.uniform4f(loc, b.cx, 1.0 - b.cy, b.rx, b.ry);
        } else {
          gl.uniform4f(loc, 0.5, 0.5, 0.2, 0.2);
        }
      }

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
      gl.finish();
    };

    try {
      try {
        runPipeline();
      } catch (err) {
        if (err && err.message === 'RETRY_RGBA8') {
          // Clean up any partial textures/FBOs before retrying in RGBA8
          this._disposeResources(texturesToDelete, fbosToDelete);
          texturesToDelete.length = 0;
          fbosToDelete.length = 0;
          runPipeline();
        } else {
          throw err;
        }
      }

      const blob = await new Promise((resolve, reject) => {
        this.canvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error('Failed to encode JPEG output.'))),
          'image/jpeg',
          0.94
        );
      });

      const durationMs = Math.round(performance.now() - t0);
      return { blob, width, height, durationMs };
    } finally {
      // Immediate memory & GPU cleanup for 3GB-4GB RAM devices
      this._disposeResources(texturesToDelete, fbosToDelete);
      this.canvas.width = 1;
      this.canvas.height = 1;
    }
  }

  _disposeResources(textures, fbos) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    for (let i = 0; i < 4; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }
    for (const fbo of fbos) {
      if (fbo) gl.deleteFramebuffer(fbo);
    }
    for (const tex of textures) {
      if (tex) gl.deleteTexture(tex);
    }
  }

  _getModePreset(modeIndex, options) {
    const ev = options.ev ?? 0.0;
    const wb = options.wb ?? 0.0;
    const contrast = options.contrast ?? 1.0;
    const sharpness = options.sharpness ?? 1.0;

    switch (modeIndex) {
      case 1: // PORTRAIT: Creamy bokeh, warm skin-friendly HDR, crisp facial micro-detail
        return {
          ev,
          wb,
          contrast: 1.04,
          shadowLift: 0.56,
          highlightComp: 0.72,
          clarity: 0.22,
          chromaStrength: 0.78,
          sharpness: 1.08,
          coringLow: 0.014,
          coringHigh: 0.042
        };
      case 2: // NIGHT: Strong deep shadow lift with black-point anchor, aggressive chroma denoise
        return {
          ev,
          wb: 0.02,
          contrast: 1.06,
          shadowLift: 0.80,
          highlightComp: 0.82,
          clarity: 0.18,
          chromaStrength: 0.96,
          sharpness: 0.90,
          coringLow: 0.020,
          coringHigh: 0.055
        };
      case 3: // PRO: User-driven manual controls + balanced Smart HDR base
        return {
          ev,
          wb,
          contrast,
          shadowLift: 0.45,
          highlightComp: 0.65,
          clarity: 0.24,
          chromaStrength: 0.72,
          sharpness: 1.05 * sharpness,
          coringLow: 0.014,
          coringHigh: 0.040
        };
      case 4: // DOC: Adaptive illumination normalization + strong edge deconvolution
        return {
          ev,
          wb: 0.0,
          contrast: 1.15,
          shadowLift: 0.3,
          highlightComp: 0.5,
          clarity: 0.35,
          chromaStrength: 0.85,
          sharpness: 1.95,
          coringLow: 0.004,
          coringHigh: 0.014
        };
      case 0: // PHOTO: Default Apple Smart HDR & Photonic Engine look
      default:
        return {
          ev,
          wb,
          contrast: 1.05,
          shadowLift: 0.58,
          highlightComp: 0.78,
          clarity: 0.26,
          chromaStrength: 0.82,
          sharpness: 1.08,
          coringLow: 0.015,
          coringHigh: 0.044
        };
    }
  }
}
