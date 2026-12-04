#version 300 es
precision highp float;

uniform sampler2D u_tex;
uniform vec2 u_texelSize;
uniform float u_sharpness;   // Dynamically scaled by zoom (0.45 at 1x -> 1.05 at 4x+)
uniform int u_mode;          // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
uniform vec2 u_focusPoint;   // Subject focal center in texture UV (0..1)
uniform int u_faceCount;
uniform vec4 u_faceBoxes[4]; // (cx, cy, rx, ry) in texture UV

in vec2 v_uv;
out vec4 fragColor;

vec3 rgbToYCbCr601(vec3 rgb) {
  float y  =  0.299000 * rgb.r + 0.587000 * rgb.g + 0.114000 * rgb.b;
  float cb = -0.168736 * rgb.r - 0.331264 * rgb.g + 0.500000 * rgb.b + 0.5;
  float cr =  0.500000 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b + 0.5;
  return vec3(y, cb, cr);
}

vec3 ycbcr601ToRgb(vec3 ycc) {
  float y  = ycc.x;
  float cb = ycc.y - 0.5;
  float cr = ycc.z - 0.5;
  float r = y + 1.402000 * cr;
  float g = y - 0.344136 * cb - 0.714136 * cr;
  float b = y + 1.772000 * cb;
  return clamp(vec3(r, g, b), 0.0, 1.0);
}

float luma601(vec3 rgb) {
  return dot(rgb, vec3(0.299, 0.587, 0.114));
}

float computePortraitCoC(vec2 uv) {
  if (u_faceCount > 0) {
    float minD = 10.0;
    for (int i = 0; i < 4; i++) {
      if (i >= u_faceCount) break;
      vec4 b = u_faceBoxes[i];
      // ImageBitmap tex y=0 is top, so torso extends downward (+y)
      vec2 rel = uv - vec2(b.x, b.y + b.w * 0.55);
      vec2 rad = vec2(max(b.z * 1.5, 0.13), max(b.w * 2.2, 0.25));
      minD = min(minD, length(rel / rad));
    }
    return smoothstep(0.78, 1.45, minD);
  } else {
    vec2 rel = uv - vec2(u_focusPoint.x, u_focusPoint.y + 0.06);
    float d = length(rel / vec2(0.24, 0.36));
    return smoothstep(0.75, 1.48, d);
  }
}

void main() {
  vec3 centerRGB = texture(u_tex, v_uv).rgb;

  // PORTRAIT MODE: Creamy 12-tap Vogel optical bokeh + foreground guard
  float coc = 0.0;
  vec3 workRGB = centerRGB;
  if (u_mode == 1) {
    coc = computePortraitCoC(v_uv);
    if (coc > 0.02) {
      float maxR = 13.5 * coc;
      vec3 accum = centerRGB;
      float wSum = 1.0;
      const float GOLDEN_ANGLE = 2.39996323;
      for (int i = 1; i <= 12; i++) {
        float fi = float(i);
        float r = sqrt(fi / 12.0) * maxR;
        float ang = fi * GOLDEN_ANGLE;
        vec2 suv = clamp(v_uv + vec2(cos(ang), sin(ang)) * r * u_texelSize, vec2(0.001), vec2(0.999));
        vec3 sCol = texture(u_tex, suv).rgb;
        float sCoC = computePortraitCoC(suv);
        float fgGuard = smoothstep(0.16, 0.62, sCoC);
        float orb = 1.0 + 2.4 * pow(smoothstep(0.68, 0.99, luma601(sCol)), 2.0);
        float w = fgGuard * orb;
        accum += sCol * w;
        wSum += w;
      }
      workRGB = mix(centerRGB, accum / wSum, smoothstep(0.02, 0.35, coc));
    }
  }

  vec3 centerYCC = rgbToYCbCr601(workRGB);
  float yC = centerYCC.x;

  // YCbCr Skin-Tone Protection Mask (Cb: 77..127, Cr: 133..173 on 0..255 scale)
  float cb255 = centerYCC.y * 255.0;
  float cr255 = centerYCC.z * 255.0;
  float cbMask = smoothstep(72.0, 84.0, cb255) * (1.0 - smoothstep(120.0, 130.0, cb255));
  float crMask = smoothstep(129.0, 138.0, cr255) * (1.0 - smoothstep(166.0, 177.0, cr255));
  float skinMask = clamp(cbMask * crMask, 0.0, 1.0);

  vec2 dx = vec2(u_texelSize.x, 0.0);
  vec2 dy = vec2(0.0, u_texelSize.y);

  vec3 cTL = texture(u_tex, v_uv - dx + dy).rgb;
  vec3 cTC = texture(u_tex, v_uv + dy).rgb;
  vec3 cTR = texture(u_tex, v_uv + dx + dy).rgb;
  vec3 cML = texture(u_tex, v_uv - dx).rgb;
  vec3 cMR = texture(u_tex, v_uv + dx).rgb;
  vec3 cBL = texture(u_tex, v_uv - dx - dy).rgb;
  vec3 cBC = texture(u_tex, v_uv - dy).rgb;
  vec3 cBR = texture(u_tex, v_uv + dx - dy).rgb;

  // Bilateral YCbCr chroma denoise (strong in NIGHT & PHOTO shadows to erase budget sensor speckles)
  vec2 cleanCbCr = centerYCC.yz;
  if (u_mode != 4) {
    float chromaStr = (u_mode == 2) ? 0.92 : 0.65;
    float sigmaY = (u_mode == 2) ? 0.11 : 0.07;
    vec2 cbcrAccum = centerYCC.yz;
    float cw = 1.0;

    vec3 nYCC[4] = vec3[4](
      rgbToYCbCr601(cTC), rgbToYCbCr601(cBC),
      rgbToYCbCr601(cML), rgbToYCbCr601(cMR)
    );
    for (int i = 0; i < 4; i++) {
      float d = abs(nYCC[i].x - yC);
      float w = 0.85 * exp(-(d * d) / (2.0 * sigmaY * sigmaY));
      cbcrAccum += nYCC[i].yz * w;
      cw += w;
    }
    cleanCbCr = mix(centerYCC.yz, cbcrAccum / cw, chromaStr);
  }

  float yTL = luma601(cTL);
  float yTC = luma601(cTC);
  float yTR = luma601(cTR);
  float yML = luma601(cML);
  float yMR = luma601(cMR);
  float yBL = luma601(cBL);
  float yBC = luma601(cBC);
  float yBR = luma601(cBR);

  float yBlur = (yC * 4.0 + (yTC + yBC + yML + yMR) * 2.0 + (yTL + yTR + yBL + yBR)) / 16.0;
  float highPass = yC - yBlur;

  // DOC Mode: adaptive local background illumination estimation + edge deconvolution
  if (u_mode == 4) {
    vec2 stepW = u_texelSize * 8.0;
    float bgLuma = (
      luma601(texture(u_tex, v_uv + vec2(stepW.x, stepW.y)).rgb) +
      luma601(texture(u_tex, v_uv + vec2(-stepW.x, stepW.y)).rgb) +
      luma601(texture(u_tex, v_uv + vec2(stepW.x, -stepW.y)).rgb) +
      luma601(texture(u_tex, v_uv + vec2(-stepW.x, -stepW.y)).rgb) +
      yBlur * 2.0
    ) / 6.0;
    float normY = clamp(yC / max(bgLuma, 0.18), 0.0, 1.35);
    float docY = mix(normY * 0.94, smoothstep(0.28, 0.95, normY), 0.72);
    docY = clamp(docY + highPass * 1.85, 0.02, 0.99);
    float chromaMag = length(cleanCbCr - 0.5);
    float inkMask = smoothstep(0.03, 0.14, chromaMag) * (1.0 - smoothstep(0.72, 0.94, docY));
    vec2 docCbCr = (cleanCbCr - 0.5) * mix(0.25, 1.15, inkMask) + 0.5;
    fragColor = vec4(ycbcr601ToRgb(vec3(docY, docCbCr)), 1.0);
    return;
  }

  // Noise-floor coring prevents sharpening flat sensor grain
  float coringLow = (u_mode == 2) ? 0.018 : 0.012;
  float coringHigh = (u_mode == 2) ? 0.048 : 0.036;
  float coring = smoothstep(coringLow, coringHigh, abs(highPass));

  float featureContrast = smoothstep(0.055, 0.14, abs(highPass));
  float skinProtect = mix(1.0 - skinMask * 0.88, 1.0, featureContrast * 0.85);
  float bokehGuard = (u_mode == 1) ? (1.0 - coc * 0.90) : 1.0;

  float ySharp = yC + highPass * u_sharpness * coring * skinProtect * bokehGuard;

  // Anti-halo neighbor clamping
  float yMin = min(yC, min(min(min(yTL, yTC), min(yTR, yML)), min(min(yMR, yBL), min(yBC, yBR))));
  float yMax = max(yC, max(max(max(yTL, yTC), max(yTR, yML)), max(max(yMR, yBL), max(yBC, yBR))));
  ySharp = clamp(ySharp, max(0.0, yMin - 0.025), min(1.0, yMax + 0.025));

  fragColor = vec4(ycbcr601ToRgb(vec3(ySharp, cleanCbCr)), 1.0);
}
