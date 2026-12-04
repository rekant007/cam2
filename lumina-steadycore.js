/**
 * LUMINA SteadyCore Engine (WebGL2 Computational Photography Pipeline)
 * 100% client-side, low-RAM safe (max 1920px buffer, immediate GPU disposal).
 *
 * Features:
 * - Hybrid OIS + EIS Multi-Frame Burst Alignment
 * - Semantic Region-Aware Multi-Layer Rendering:
 *     Layer A: Face & Skin Pipeline (+14% underexposed face lift, Indian skin-tone protection, 0.8px eye/hair micro-acutance)
 *     Layer B: Sky & Highlight Recovery Pipeline (cloud detail recovery, rich natural blue separation)
 *     Layer C: Background & Optical Clarity Pipeline (deep shadow chroma denoise, 3D vignette, ZEISS-inspired Portrait bokeh + bloom)
 * - 3 Color Science Profiles: LUMINA TRUE, VIVID HDR, CINE PORTRAIT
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

// Pass 1: Hybrid OIS Global Shift + Per-Pixel Micro-Alignment + Robust Temporal Fusion
const FS_BURST_ALIGN = `#version 300 es
precision highp float;

uniform sampler2D u_frame0;
uniform sampler2D u_frame1;
uniform sampler2D u_frame2;
uniform int u_frameCount;
uniform vec2 u_texelSize;
uniform vec2 u_oisOffset1; // global OIS shift in texel units
uniform vec2 u_oisOffset2;
uniform float u_isNight;

in vec2 v_uv;
out vec4 fragColor;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float patchDiff(sampler2D tex, vec2 uv, vec2 shift, float c0, float u0, float d0, float l0, float r0) {
  vec2 base = clamp(uv + shift * u_texelSize, vec2(0.001), vec2(0.999));
  float cc = luma(texture(tex, base).rgb);
  float cu = luma(texture(tex, base + vec2(0.0, u_texelSize.y)).rgb);
  float cd = luma(texture(tex, base - vec2(0.0, u_texelSize.y)).rgb);
  float cl = luma(texture(tex, base - vec2(u_texelSize.x, 0.0)).rgb);
  float cr = luma(texture(tex, base + vec2(u_texelSize.x, 0.0)).rgb);
  return abs(cc - c0) + 0.5 * (abs(cu - u0) + abs(cd - d0) + abs(cl - l0) + abs(cr - r0));
}

vec3 sampleAligned(sampler2D tex, vec2 uv, vec2 oisShift, float c0, float u0, float d0, float l0, float r0, out float bestErr) {
  vec2 bestShift = oisShift;
  bestErr = 1e6;

  // Coarse 9-point search around global OIS stabilization vector
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 sh = oisShift + vec2(float(dx), float(dy)) * 2.0;
      float err = patchDiff(tex, uv, sh, c0, u0, d0, l0, r0);
      if (err < bestErr) {
        bestErr = err;
        bestShift = sh;
      }
    }
  }

  // Fine +/- 1px sub-refinement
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

  return texture(tex, clamp(uv + fineShift * u_texelSize, vec2(0.001), vec2(0.999))).rgb;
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

  float sigma = mix(0.018, 0.034, u_isNight);
  vec3 accum = refRGB;
  float totalW = 1.0;

  float err1 = 0.0;
  vec3 f1 = sampleAligned(u_frame1, v_uv, u_oisOffset1, c0, u0, d0, l0, r0, err1);
  vec3 diff1 = f1 - refRGB;
  float w1 = exp(-dot(diff1, diff1) / (sigma + 1e-5)) * exp(-err1 * 6.5);
  accum += f1 * w1;
  totalW += w1;

  if (u_frameCount >= 3) {
    float err2 = 0.0;
    vec3 f2 = sampleAligned(u_frame2, v_uv, u_oisOffset2, c0, u0, d0, l0, r0, err2);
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
uniform vec2 u_direction;

in vec2 v_uv;
out vec4 fragColor;

void main() {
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

// Pass 3: Multi-Layer Semantic Region-Aware HDR Shader (Face/Skin, Sky/Highlights, Background)
const FS_SEMANTIC_HDR = `#version 300 es
precision highp float;

uniform sampler2D u_burstTex;
uniform sampler2D u_localTex;
uniform sampler2D u_semanticMask; // R=Subject, G=Face/Skin, B=Sky
uniform vec2 u_texelSize;

uniform int u_mode;    // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
uniform int u_profile; // 0=LUMINA TRUE, 1=VIVID HDR, 2=CINE PORTRAIT
uniform float u_faceLuma;
uniform float u_ev;
uniform float u_wb;
uniform float u_contrast;
uniform float u_shadowLift;
uniform float u_highlightComp;
uniform float u_clarity;
uniform float u_chromaStrength;

in vec2 v_uv;
out vec4 fragColor;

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

  // Read soft-feathered semantic masks (R=Subject, G=Face/Skin, B=Sky)
  vec3 masks = texture(u_semanticMask, v_uv).rgb;
  float subjectMask = masks.r;
  float faceMask = masks.g;
  float skyMask = masks.b;
  float bgMask = clamp(1.0 - max(subjectMask, skyMask), 0.0, 1.0);

  // =========================================================================
  // LAYER C (Pre-Tone): Background Shadow Chroma & Micro-Luma Denoise
  // Strong YCbCr chroma denoising erases budget-sensor speckles in shadowed backgrounds,
  // while keeping face/skin luma texture 100% authentic (no waxy beauty-blur).
  // =========================================================================
  vec2 chromaAccum = centerYCC.yz;
  float chromaWeight = 1.0;
  float lumaAccum = centerY;
  float lumaWeight = 1.0;

  float stepScale = (u_mode == 2) ? 1.85 : mix(1.25, 1.65, bgMask);
  float rangeSigma = (u_mode == 2) ? 0.11 : mix(0.07, 0.095, bgMask);
  float lumaDenoiseSigma = (u_mode == 2) ? 0.044 : 0.025;
  // Keep face/skin luminance texture completely authentic; gently calm noisy shadow backgrounds
  float bgShadowNoiseAmt = (u_mode == 4) ? 0.0
    : mix(0.58, 0.12, smoothstep(0.08, 0.42, centerY)) * (1.0 - faceMask * 0.92);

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

  float effectiveChromaStr = clamp(u_chromaStrength + bgMask * (1.0 - smoothstep(0.10, 0.45, centerY)) * 0.18, 0.0, 1.0);
  if (effectiveChromaStr > 0.3) {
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

  float cleanY = mix(centerY, lumaAccum / lumaWeight, bgShadowNoiseAmt);
  vec2 cleanCbCr = mix(centerYCC.yz, chromaAccum / chromaWeight, effectiveChromaStr);
  vec3 rgbClean = ycbcr2rgb(vec3(cleanY, cleanCbCr));

  // Exposure compensation (highlight-preserving soft knee)
  float evGain = exp2(u_ev * 0.85);
  vec3 rgbExp = rgbClean * evGain;
  rgbExp = rgbExp / (1.0 + max(rgbExp - 0.88, 0.0) * 0.45);
  rgbExp = clamp(rgbExp, 0.0, 1.0);

  vec3 yccExp = rgb2ycbcr(rgbExp);
  float Y = yccExp.x;
  float localY = clamp(texture(u_localTex, v_uv).a * evGain, 0.0, 1.0);

  // DOC Mode: Adaptive Paper Illumination Normalization
  if (u_mode == 4) {
    float illum = max(localY, 0.16);
    float normY = clamp(Y / illum, 0.0, 1.35);
    float docY = smoothstep(0.26, 0.96, normY);
    docY = mix(normY * 0.95, docY, 0.72);
    docY = clamp(docY, 0.02, 0.99);
    float chromaMag = length(yccExp.yz);
    float inkMask = smoothstep(0.03, 0.14, chromaMag) * (1.0 - smoothstep(0.72, 0.94, docY));
    vec2 docCbCr = yccExp.yz * mix(0.25, 1.15, inkMask);
    fragColor = vec4(ycbcr2rgb(vec3(docY, docCbCr)), 1.0);
    return;
  }

  // Profile Tuning Modifiers (0=LUMINA TRUE, 1=VIVID HDR, 2=CINE PORTRAIT)
  float profShadowBoost = (u_profile == 1) ? 0.14 : ((u_profile == 2) ? -0.05 : 0.0);
  float profHiBoost     = (u_profile == 1) ? 0.16 : ((u_profile == 2) ? 0.10 : 0.0);
  float profClarity     = (u_profile == 1) ? 0.08 : ((u_profile == 2) ? 0.06 : 0.0);
  float profContrast    = (u_profile == 1) ? 0.05 : ((u_profile == 2) ? 0.10 : 0.0);
  float profVibrance    = (u_profile == 1) ? 0.34 : ((u_profile == 2) ? 0.16 : 0.20);

  // Base Smart HDR Shadow Lift (with deep black anchor)
  float guidedY = mix(Y, localY, 0.35);
  float shadowRegion = pow(1.0 - smoothstep(0.04, 0.56, guidedY), 1.45);
  float blackAnchor = (u_mode == 2 || u_profile == 2) ? smoothstep(0.018, 0.09, Y) : smoothstep(0.008, 0.045, Y);
  float shadowK = (u_mode == 2) ? 5.6 : 3.6;
  float logLift = log(1.0 + shadowK * Y) / log(1.0 + shadowK);
  float Y_shadow = mix(Y, logLift, clamp((u_shadowLift + profShadowBoost) * shadowRegion * blackAnchor, 0.0, 0.86));

  // =========================================================================
  // LAYER A: Intelligent Face & Skin Shadow Lift (+14% targeted boost on underexposed faces)
  // =========================================================================
  if (faceMask > 0.05) {
    // Gate face lift by skin-hue affinity & sky exclusion so feathered mask never halos background/sky
    float skinGate = smoothstep(0.005, 0.035, yccExp.z) * (1.0 - skyMask);
    float effectiveFaceMask = faceMask * mix(0.25, 1.0, skinGate);
    float underexposedFactor = smoothstep(0.56, 0.20, u_faceLuma);
    float targetedLiftAmt = mix(0.04, 0.14 + 0.09 * underexposedFactor, 1.0 - smoothstep(0.32, 0.72, Y_shadow));
    if (u_profile == 1) targetedLiftAmt += 0.04; // VIVID HDR brighter faces
    float faceTargetY = Y_shadow + targetedLiftAmt * (1.0 - Y_shadow * 0.75);
    Y_shadow = mix(Y_shadow, faceTargetY, effectiveFaceMask * 0.92);
  }

  // =========================================================================
  // LAYER B: Sky & Upper Highlight Recovery Pipeline
  // Compresses bright upper-frame highlights to recover cloud detail & stop white blowout.
  // =========================================================================
  float hiRegion = max(smoothstep(0.66, 0.99, guidedY), skyMask * smoothstep(0.48, 0.88, Y_shadow));
  float over = max(Y_shadow - mix(0.72, 0.58, skyMask), 0.0);
  float skyCompGain = u_highlightComp + profHiBoost + skyMask * 0.32;
  float Y_hi = Y_shadow - over * clamp(skyCompGain * 0.44 * hiRegion, 0.0, 0.68);

  // Halo-Free Edge-Aware Optical Micro-Contrast (Layer C & global)
  float rawLocalDiff = Y_hi - localY;
  float edgeStop = exp(-(rawLocalDiff * rawLocalDiff) / 0.022);
  float localDetail = clamp(rawLocalDiff * edgeStop, -0.055, 0.055);
  float midtoneMask = 1.0 - abs(2.0 * clamp(Y_hi, 0.0, 1.0) - 1.0) * 0.45;
  // Slightly gentler clarity on skin to preserve smooth natural gradients, crisp on background/subjects
  float clarityGain = (u_clarity + profClarity) * mix(1.0 + bgMask * 0.2, 0.55, faceMask);
  float Y_clarity = clamp(Y_hi + clarityGain * localDetail * midtoneMask, 0.0, 1.0);

  // Filmic S-Curve + Contrast
  float scurve = Y_clarity * Y_clarity * (3.0 - 2.0 * Y_clarity);
  float scurveMix = (u_profile == 2) ? 0.30 : ((u_mode == 2) ? 0.18 : 0.22);
  float Y_filmic = mix(Y_clarity, scurve, scurveMix);
  Y_filmic = clamp((Y_filmic - 0.5) * (u_contrast + profContrast) + 0.5, 0.0, 1.0);

  // Subtle Layer C Optical Lens Vignette for 3D Depth (stronger in CINE PORTRAIT)
  vec2 centeredUV = (v_uv - 0.5) * vec2(1.0, 0.85);
  float r2 = dot(centeredUV, centeredUV);
  float vigAmt = (u_profile == 2) ? 0.24 : ((u_profile == 1) ? 0.08 : 0.12);
  float vig = 1.0 - r2 * vigAmt * (0.35 + 0.65 * bgMask);
  Y_filmic = clamp(Y_filmic * vig, 0.0, 1.0);

  // Reconstruct RGB with soft specular highlight rolloff
  float ratio = Y_filmic / max(Y, 1e-4);
  vec3 rgbTone = rgbExp * ratio;
  float hiRoll = smoothstep(0.84, 1.0, Y_filmic);
  rgbTone = mix(rgbTone, vec3(Y_filmic), hiRoll * 0.26);
  rgbTone = clamp(rgbTone, 0.0, 1.0);

  // =========================================================================
  // Color Science Calibration: Profiles + Golden-Brown Skin Protection + Sky Separation
  // =========================================================================
  float profWb = (u_profile == 2) ? 0.11 : ((u_profile == 1) ? 0.04 : 0.05);
  float wbTotal = u_wb + profWb + ((u_mode == 1) ? 0.04 : 0.0);
  vec3 wbMult = vec3(1.0 + wbTotal * 0.10, 1.0 + wbTotal * 0.015, 1.0 - wbTotal * 0.09);
  rgbTone = clamp(rgbTone * wbMult, 0.0, 1.0);

  vec3 finalYCC = rgb2ycbcr(rgbTone);

  // Skin-tone protection mask (protects golden-brown Indian skin tones from excess yellow or red)
  float hueSkin = smoothstep(0.012, 0.065, finalYCC.z)
                * smoothstep(0.030, -0.055, finalYCC.y)
                * (1.0 - smoothstep(0.22, 0.35, finalYCC.z));
  float skinProtect = clamp(max(faceMask * 0.9, hueSkin), 0.0, 1.0);

  // Global vibrance on non-skin regions; protect skin chroma from turning overly red/orange
  float chromaLen = length(finalYCC.yz);
  float vibranceBoost = (1.0 - smoothstep(0.08, 0.34, chromaLen)) * profVibrance;
  float satScale = mix(1.0 + vibranceBoost, (u_profile == 2 ? 0.97 : 0.95), skinProtect * 0.88);
  finalYCC.yz *= satScale;

  // Golden-brown skin balance: counter yellow-green budget sensor cast without over-reddening
  if (skinProtect > 0.02) {
    // Slightly pull down excessive red spike if Cr is very high, add tiny warm peach balance
    float redExcess = smoothstep(0.11, 0.22, finalYCC.z);
    finalYCC.z -= redExcess * 0.016 * skinProtect;
    // Slight warm golden-neutral balance against greenish sensor cast
    finalYCC.z += (1.0 - redExcess) * 0.005 * skinProtect;
    finalYCC.y -= 0.003 * skinProtect;
    if (u_profile == 2) {
      // CINE PORTRAIT subtle filmic skin glow
      finalYCC.x = clamp(finalYCC.x + 0.018 * skinProtect * (1.0 - finalYCC.x), 0.0, 1.0);
    }
  }

  // Layer B Sky Blue Depth & Rich Separation
  float skyBlueSignal = max(skyMask, smoothstep(0.04, 0.16, finalYCC.y) * smoothstep(0.35, 0.85, finalYCC.x));
  if (skyBlueSignal > 0.02) {
    float blueEnh = (u_profile == 1) ? 0.18 : ((u_profile == 2) ? 0.12 : 0.10);
    // Boost Cb only where sky actually carries cool/blue tone (keeps neutral white clouds clean white!)
    float coolTone = smoothstep(-0.005, 0.055, finalYCC.y);
    finalYCC.y *= (1.0 + blueEnh * skyBlueSignal * coolTone);
    finalYCC.x = clamp(finalYCC.x - skyBlueSignal * coolTone * ((u_profile == 1) ? 0.045 : 0.028), 0.0, 1.0);
  }

  fragColor = vec4(ycbcr2rgb(finalYCC), 1.0);
}
`;

// Pass 4: 0.8px Facial Feature Micro-Acutance + Variable Optical Portrait Bokeh with Highlight Bloom
const FS_SHARPEN_BOKEH = `#version 300 es
precision highp float;

uniform sampler2D u_tex;
uniform sampler2D u_semanticMask; // R=Subject, G=Face/Skin, B=Sky
uniform vec2 u_texelSize;

uniform int u_mode;    // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
uniform int u_profile; // 0=LUMINA TRUE, 1=VIVID HDR, 2=CINE PORTRAIT
uniform float u_sharpness;
uniform float u_coringLow;
uniform float u_coringHigh;

uniform vec2 u_focusPoint;
uniform int u_faceCount;
uniform vec4 u_faceBoxes[4];

in vec2 v_uv;
out vec4 fragColor;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float computeCoC(vec2 uv, float subjectMask) {
  // Geometric focus/face anchor fallback
  float geomDist = 10.0;
  if (u_faceCount > 0) {
    for (int i = 0; i < 4; i++) {
      if (i >= u_faceCount) break;
      vec4 box = u_faceBoxes[i];
      vec2 rel = uv - vec2(box.x, box.y - box.w * 0.45);
      vec2 rad = vec2(max(box.z * 1.45, 0.13), max(box.w * 2.1, 0.24));
      geomDist = min(geomDist, length(rel / rad));
    }
  } else {
    vec2 rel = uv - vec2(u_focusPoint.x, u_focusPoint.y - 0.06);
    geomDist = length(rel / vec2(0.24, 0.36));
  }
  float geomCoC = smoothstep(0.75, 1.48, geomDist);
  // Combine semantic person/subject mask with geometric depth falloff
  float maskCoC = 1.0 - smoothstep(0.22, 0.68, subjectMask);
  return mix(geomCoC, maskCoC, 0.72);
}

void main() {
  vec3 center = texture(u_tex, v_uv).rgb;
  float cY = luma(center);
  vec3 masks = texture(u_semanticMask, v_uv).rgb;
  float subjectMask = masks.r;
  float faceMask = masks.g;

  // =========================================================================
  // PORTRAIT MODE: Variable Optical Bokeh Blur + ZEISS-inspired Highlight Bloom
  // =========================================================================
  float coc = 0.0;
  vec3 baseColor = center;

  if (u_mode == 1) {
    coc = computeCoC(v_uv, subjectMask);
    if (coc > 0.02) {
      float profileRadius = (u_profile == 2) ? 16.5 : 13.5; // CINE PORTRAIT creamier bokeh
      float maxRadius = profileRadius * coc;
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
        float sSubj = texture(u_semanticMask, sampleUV).r;
        float sCoC = computeCoC(sampleUV, sSubj);

        // Strict foreground guard prevents subject/skin color from bleeding into background bokeh
        float fgGuard = smoothstep(0.18, 0.65, sCoC);
        // Realistic optical highlight bloom on bright background orbs
        float sLuma = luma(sCol);
        float orbBoost = 1.0 + 3.0 * pow(smoothstep(0.68, 0.99, sLuma), 2.0);
        float w = fgGuard * orbBoost;
        bokehAccum += sCol * w;
        bokehW += w;
      }
      baseColor = mix(center, bokehAccum / bokehW, smoothstep(0.02, 0.34, coc));
    }

    // Subtle studio subject separation lift
    baseColor *= mix(0.91, 1.03, 1.0 - coc);
    baseColor = clamp(baseColor, 0.0, 1.0);
  }

  // =========================================================================
  // LAYER A: Fine 0.8px Facial Feature Micro-Acutance (eyes, brows, hair)
  // vs Standard Edge-Masked Unsharp Masking (background & textures)
  // =========================================================================
  // Use tight 0.8px radius inside faceMask so eyelashes/eyes/hair crisp up cleanly without skin pore harshness
  float tapRadius = mix(1.0, 0.8, faceMask);
  vec2 dx = vec2(u_texelSize.x * tapRadius, 0.0);
  vec2 dy = vec2(0.0, u_texelSize.y * tapRadius);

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

  float gx = (yTR + 2.0 * yMR + yBR) - (yTL + 2.0 * yML + yBL);
  float gy = (yTL + 2.0 * yTC + yTR) - (yBL + 2.0 * yBC + yBR);
  float edgeMag = sqrt(gx * gx + gy * gy);

  // Higher edge-mask threshold on face skin so only eyes, eyebrows, lips, and hair sharpen (natural skin texture preserved)
  float edgeThreshLow = mix(0.035, 0.065, faceMask);
  float edgeThreshHigh = mix(0.18, 0.24, faceMask);
  float edgeMask = smoothstep(edgeThreshLow, edgeThreshHigh, edgeMag);
  float coring = smoothstep(u_coringLow, u_coringHigh, abs(highPass));

  float sharpGain = u_sharpness * mix(1.0, 1.18, faceMask * edgeMask);
  if (u_mode == 1) {
    sharpGain *= (1.0 - coc * 0.92);
  } else if (u_mode == 4) {
    float y2U = luma(texture(u_tex, v_uv + dy * 2.2).rgb);
    float y2D = luma(texture(u_tex, v_uv - dy * 2.2).rgb);
    float y2L = luma(texture(u_tex, v_uv - dx * 2.2).rgb);
    float y2R = luma(texture(u_tex, v_uv + dx * 2.2).rgb);
    float blur5 = (blur3 * 2.0 + (y2U + y2D + y2L + y2R) * 0.5) / 4.0;
    highPass = mix(highPass, cY - blur5, 0.48);
  }

  float delta = clamp(highPass * sharpGain * mix(0.28, 1.0, edgeMask) * coring, -0.17, 0.17);
  fragColor = vec4(clamp(baseColor + vec3(delta), 0.0, 1.0), 1.0);
}
`;

// Real-time Viewfinder Preview Shader (30fps live preview with Color Science Profiles)
const FS_PREVIEW = `#version 300 es
precision highp float;

uniform sampler2D u_videoTex;
uniform vec2 u_texelSize;
uniform int u_mode;    // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
uniform int u_profile; // 0=LUMINA TRUE, 1=VIVID HDR, 2=CINE PORTRAIT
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

  float gain = exp2(u_ev * 0.85);
  c *= gain;
  c = c / (1.0 + max(c - 0.88, 0.0) * 0.45);
  c = clamp(c, 0.0, 1.0);

  if (u_mode == 2) {
    c = log(1.0 + 3.2 * c) / log(4.2);
  } else if (u_mode == 4) {
    float y = luma(c);
    float docY = smoothstep(0.18, 0.86, y);
    c = mix(c, vec3(docY), 0.55);
  } else {
    float y = luma(c);
    float liftAmt = (u_profile == 1) ? 0.44 : ((u_profile == 2) ? 0.28 : 0.36);
    float lift = mix(y, log(1.0 + 2.2 * y) / log(3.2), liftAmt * (1.0 - y));
    c *= (lift / max(y, 1e-4));
    c = clamp(c, 0.0, 1.0);
  }

  // Live Color Science Profile signature
  float profContrast = (u_profile == 1) ? 1.06 : ((u_profile == 2) ? 1.10 : 1.02);
  c = clamp((c - 0.5) * (u_contrast * profContrast) + 0.5, 0.0, 1.0);

  float profWb = (u_profile == 2) ? 0.09 : ((u_profile == 1) ? 0.04 : 0.05);
  float wbTotal = u_wb + profWb + (u_mode == 1 ? 0.04 : 0.0);
  c *= vec3(1.0 + wbTotal * 0.10, 1.0 + wbTotal * 0.015, 1.0 - wbTotal * 0.09);

  // Subtle saturation preview per profile
  float y = luma(c);
  float satBoost = (u_profile == 1) ? 1.18 : ((u_profile == 2) ? 1.05 : 1.06);
  c = mix(vec3(y), c, satBoost);

  if (u_mode == 1 || u_profile == 2) {
    vec2 focusUV = vec2(u_mirror > 0.5 ? (1.0 - u_focusPoint.x) : u_focusPoint.x, u_focusPoint.y);
    float d = length((uv - focusUV) / vec2(0.35, 0.48));
    float vigAmt = (u_mode == 1) ? 0.24 : 0.14;
    c *= (1.0 - smoothstep(0.65, 1.6, d) * vigAmt);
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
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, vbo };
}

/**
 * Estimate global handheld OIS translation shift (in full-res pixels) between frame0 and frameK
 * using a fast 96x96 luminance block search (~2-3ms on CPU).
 */
function estimateOISShifts(frames, targetWidth) {
  if (frames.length <= 1) {
    return { offsets: [{ x: 0, y: 0 }, { x: 0, y: 0 }], lockPx: 0.0 };
  }

  const S = 96;
  const scratch = document.createElement('canvas');
  scratch.width = S;
  scratch.height = S;
  const ctx = scratch.getContext('2d', { willReadFrequently: true, alpha: false });

  const extractLuma = (canvas) => {
    ctx.drawImage(canvas, 0, 0, S, S);
    const data = ctx.getImageData(0, 0, S, S).data;
    const lum = new Float32Array(S * S);
    for (let i = 0; i < S * S; i++) {
      const p = i * 4;
      lum[i] = data[p] * 0.2126 + data[p + 1] * 0.7152 + data[p + 2] * 0.0722;
    }
    return lum;
  };

  const ref = extractLuma(frames[0]);
  const scaleToFull = targetWidth / S;
  const offsets = [{ x: 0, y: 0 }, { x: 0, y: 0 }];
  let maxLockPx = 0.0;

  for (let f = 1; f < Math.min(frames.length, 3); f++) {
    const cur = extractLuma(frames[f]);
    let bestDx = 0;
    let bestDy = 0;
    let bestSad = Infinity;
    const margin = 8;

    for (let dy = -4; dy <= 4; dy++) {
      for (let dx = -4; dx <= 4; dx++) {
        let sad = 0;
        for (let y = margin; y < S - margin; y += 2) {
          for (let x = margin; x < S - margin; x += 2) {
            sad += Math.abs(ref[y * S + x] - cur[(y + dy) * S + (x + dx)]);
          }
        }
        if (sad < bestSad) {
          bestSad = sad;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }

    // Note: WebGL texture uses UNPACK_FLIP_Y_WEBGL=true, so Y shift in UV flips sign
    const shiftX = bestDx * scaleToFull;
    const shiftY = -bestDy * scaleToFull;
    offsets[f - 1] = { x: shiftX, y: shiftY };
    maxLockPx = Math.max(maxLockPx, Math.hypot(shiftX, shiftY));
  }

  scratch.width = 0;
  scratch.height = 0;
  return { offsets, lockPx: Math.round(maxLockPx * 10) / 10 };
}

/**
 * Live WebGL2 Preview Renderer for the viewfinder canvas.
 */
export class LuminaPreviewEngine {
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
      u_profile: gl.getUniformLocation(this.program, 'u_profile'),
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
    gl.uniform1i(this.uniforms.u_profile, params.profileIndex ?? 0);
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
 * Full-Resolution Semantic Multi-Layer SteadyCore Capture Engine.
 * Caps buffers at <= 1920px and immediately disposes all GPU textures & FBOs.
 */
export class LuminaSteadyCoreEngine {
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
      throw new Error('WebGL2 is required for Lumina SteadyCore processing.');
    }

    const gl = this.gl;
    const hasHalfFloat = Boolean(gl.getExtension('EXT_color_buffer_half_float'));
    const hasFloat = Boolean(gl.getExtension('EXT_color_buffer_float'));
    this.useHalfFloat = hasHalfFloat || hasFloat;

    this.quad = createFullscreenQuad(gl);
    this.programs = {
      burst: createProgram(gl, VS_QUAD, FS_BURST_ALIGN),
      blur: createProgram(gl, VS_QUAD, FS_BLUR_SEPARABLE),
      hdr: createProgram(gl, VS_QUAD, FS_SEMANTIC_HDR),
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
      this.useHalfFloat = false;
      throw new Error('RETRY_RGBA8');
    }
    return fbo;
  }

  /**
   * Process 1..3 burst frames with semantic masks through the 4-pass SteadyCore pipeline.
   */
  async processShot(frames, semanticResult, options) {
    const t0 = performance.now();
    const gl = this.gl;
    const src = frames[0];

    const maxDim = 1920;
    const scale = Math.min(1, maxDim / Math.max(src.width, src.height));
    const width = Math.max(2, Math.round(src.width * scale) & ~1);
    const height = Math.max(2, Math.round(src.height * scale) & ~1);
    const quarterW = Math.max(2, Math.round(width / 4) & ~1);
    const quarterH = Math.max(2, Math.round(height / 4) & ~1);

    const ois = estimateOISShifts(frames, width);
    const maskCanvas = semanticResult.maskCanvas;
    const maskStats = semanticResult.stats;

    const texturesToDelete = [];
    const fbosToDelete = [];

    const runPipeline = () => {
      this.canvas.width = width;
      this.canvas.height = height;

      const frameTexs = [];
      for (let i = 0; i < Math.min(frames.length, 3); i++) {
        const tex = this._createTexture(frames[i].width, frames[i].height, frames[i], gl.LINEAR);
        texturesToDelete.push(tex);
        frameTexs.push(tex);
      }

      // Upload 256x256 semantic mask texture (R=Subject, G=Face, B=Sky)
      const maskTex = this._createTexture(maskCanvas.width, maskCanvas.height, maskCanvas, gl.LINEAR);
      texturesToDelete.push(maskTex);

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
      const profileIndex = options.profileIndex ?? 0;
      const preset = this._getModePreset(modeIndex, options);

      gl.bindVertexArray(this.quad.vao);

      // --- PASS 1: Hybrid OIS + EIS Burst Alignment ---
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
      gl.uniform2f(gl.getUniformLocation(pBurst, 'u_oisOffset1'), ois.offsets[0].x, ois.offsets[0].y);
      gl.uniform2f(gl.getUniformLocation(pBurst, 'u_oisOffset2'), ois.offsets[1].x, ois.offsets[1].y);
      gl.uniform1f(gl.getUniformLocation(pBurst, 'u_isNight'), modeIndex === 2 ? 1.0 : 0.0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // --- PASS 2: 1/4-Res Separable Gaussian Local Illumination ---
      const blurStride = modeIndex === 4 ? 2.6 : 1.65;
      const pBlur = this.programs.blur;
      gl.useProgram(pBlur);

      gl.bindFramebuffer(gl.FRAMEBUFFER, localFBO_A);
      gl.viewport(0, 0, quarterW, quarterH);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, burstTex);
      gl.uniform1i(gl.getUniformLocation(pBlur, 'u_tex'), 0);
      gl.uniform2f(gl.getUniformLocation(pBlur, 'u_direction'), (1 / quarterW) * blurStride, 0.0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      gl.bindFramebuffer(gl.FRAMEBUFFER, localFBO_B);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, localTexA);
      gl.uniform2f(gl.getUniformLocation(pBlur, 'u_direction'), 0.0, (1 / quarterH) * blurStride);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // --- PASS 3: Multi-Layer Semantic Region-Aware HDR ---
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
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, maskTex);
      gl.uniform1i(gl.getUniformLocation(pHdr, 'u_semanticMask'), 2);
      gl.uniform2f(gl.getUniformLocation(pHdr, 'u_texelSize'), 1 / width, 1 / height);

      gl.uniform1i(gl.getUniformLocation(pHdr, 'u_mode'), modeIndex);
      gl.uniform1i(gl.getUniformLocation(pHdr, 'u_profile'), profileIndex);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_faceLuma'), maskStats.faceMeanLuma ?? 0.45);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_ev'), preset.ev);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_wb'), preset.wb);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_contrast'), preset.contrast);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_shadowLift'), preset.shadowLift);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_highlightComp'), preset.highlightComp);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_clarity'), preset.clarity);
      gl.uniform1f(gl.getUniformLocation(pHdr, 'u_chromaStrength'), preset.chromaStrength);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // --- PASS 4: 0.8px Facial Acutance + Optical Portrait Bokeh with Highlight Bloom ---
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, width, height);
      const pSharp = this.programs.sharpen;
      gl.useProgram(pSharp);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, toneTex);
      gl.uniform1i(gl.getUniformLocation(pSharp, 'u_tex'), 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, maskTex);
      gl.uniform1i(gl.getUniformLocation(pSharp, 'u_semanticMask'), 1);
      gl.uniform2f(gl.getUniformLocation(pSharp, 'u_texelSize'), 1 / width, 1 / height);

      gl.uniform1i(gl.getUniformLocation(pSharp, 'u_mode'), modeIndex);
      gl.uniform1i(gl.getUniformLocation(pSharp, 'u_profile'), profileIndex);
      gl.uniform1f(gl.getUniformLocation(pSharp, 'u_sharpness'), preset.sharpness);
      gl.uniform1f(gl.getUniformLocation(pSharp, 'u_coringLow'), preset.coringLow);
      gl.uniform1f(gl.getUniformLocation(pSharp, 'u_coringHigh'), preset.coringHigh);

      const fx = options.focusX ?? 0.5;
      const fy = 1.0 - (options.focusY ?? 0.42);
      gl.uniform2f(gl.getUniformLocation(pSharp, 'u_focusPoint'), fx, fy);

      const faces = maskStats.faceBoxes?.length ? maskStats.faceBoxes : options.faceBoxes || [];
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

      const durationMs = Math.round(performance.now() - t0) + (maskStats.durationMs || 0);
      return {
        blob,
        width,
        height,
        durationMs,
        oisLockPx: ois.lockPx,
        semanticStats: maskStats
      };
    } finally {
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
      case 1: // PORTRAIT
        return {
          ev,
          wb,
          contrast: 1.04,
          shadowLift: 0.56,
          highlightComp: 0.72,
          clarity: 0.22,
          chromaStrength: 0.78,
          sharpness: 1.10,
          coringLow: 0.014,
          coringHigh: 0.042
        };
      case 2: // NIGHT
        return {
          ev,
          wb: 0.02,
          contrast: 1.06,
          shadowLift: 0.80,
          highlightComp: 0.82,
          clarity: 0.18,
          chromaStrength: 0.96,
          sharpness: 0.92,
          coringLow: 0.020,
          coringHigh: 0.055
        };
      case 3: // PRO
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
      case 4: // DOC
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
      case 0: // PHOTO
      default:
        return {
          ev,
          wb,
          contrast: 1.04,
          shadowLift: 0.56,
          highlightComp: 0.76,
          clarity: 0.25,
          chromaStrength: 0.82,
          sharpness: 1.10,
          coringLow: 0.015,
          coringHigh: 0.044
        };
    }
  }
}
