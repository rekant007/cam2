#version 300 es
precision highp float;

uniform sampler2D u_tex;
uniform vec2 u_texelSize;
uniform int u_profile;     // 0=Natural, 1=iPhone Photonic, 2=Leica Authentic, 3=Vivo ZEISS
uniform int u_mode;        // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
uniform float u_intensity; // 0.0 to 1.0
uniform float u_zoom;      // 1.0 to 5.0
uniform float u_ev;        // Exposure compensation (-2.0 to +2.0)
uniform float u_wb;        // PRO White Balance (-1.0 to +1.0)
uniform float u_contrast;  // PRO Contrast (0.6 to 1.45)
uniform vec2 u_cropScale;  // Aspect-ratio UV crop scale
uniform float u_aspect;    // Output width / height

in vec2 v_uv;
out vec4 fragColor;

float luma601(vec3 rgb) {
  return dot(rgb, vec3(0.299, 0.587, 0.114));
}

vec3 rgbToYCbCr601(vec3 rgb) {
  float y  = luma601(rgb);
  float cb = -0.168736 * rgb.r - 0.331264 * rgb.g + 0.500000 * rgb.b;
  float cr =  0.500000 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b;
  return vec3(y, cb, cr);
}

vec3 ycbcr601ToRgb(vec3 ycc) {
  float r = ycc.x + 1.402000 * ycc.z;
  float g = ycc.x - 0.344136 * ycc.y - 0.714136 * ycc.z;
  float b = ycc.x + 1.772000 * ycc.y;
  return clamp(vec3(r, g, b), 0.0, 1.0);
}

vec2 getCroppedUV(vec2 uv) {
  vec2 centered = (uv - 0.5) * u_cropScale / max(u_zoom, 1.0);
  return clamp(centered + 0.5, vec2(0.001), vec2(0.999));
}

vec3 sampleZeissBloom(vec2 uv) {
  vec3 bloom = vec3(0.0);
  const float GOLDEN_ANGLE = 2.39996323;
  float radius = 10.0 * max(u_zoom * 0.5, 1.0);

  for (int i = 0; i < 12; i++) {
    float fi = float(i) + 0.5;
    float r = sqrt(fi / 12.0) * radius;
    float ang = fi * GOLDEN_ANGLE;
    vec2 off = vec2(cos(ang), sin(ang)) * r * u_texelSize;
    vec3 s = texture(u_tex, clamp(uv + off, vec2(0.001), vec2(0.999))).rgb;
    float hi = smoothstep(0.68, 0.98, luma601(s));
    bloom += s * hi;
  }
  return bloom / 12.0;
}

vec3 applyNatural(vec3 rgb) {
  float y = luma601(rgb);
  float shadowLift = mix(y, log(1.0 + 1.8 * y) / log(2.8), 0.25 * (1.0 - y));
  vec3 outRgb = rgb * (shadowLift / max(y, 1e-4));
  outRgb = mix(outRgb, outRgb * outRgb * (3.0 - 2.0 * outRgb), 0.12);
  return clamp(outRgb, 0.0, 1.0);
}

vec3 applyIPhonePhotonic(vec3 rgb) {
  vec3 ycc = rgbToYCbCr601(rgb);
  float y = ycc.x;

  float shadowMask = pow(1.0 - smoothstep(0.04, 0.56, y), 1.4);
  float logLift = log(1.0 + 3.4 * y) / log(4.4);
  float yHdr = mix(y, logLift, 0.58 * shadowMask * smoothstep(0.01, 0.05, y));
  float over = max(yHdr - 0.72, 0.0);
  yHdr -= over * 0.34;
  yHdr = mix(yHdr, yHdr * yHdr * (3.0 - 2.0 * yHdr), 0.22);

  float skin = smoothstep(0.02, 0.07, ycc.z) * smoothstep(0.02, -0.05, ycc.y);
  float sat = mix(1.14, 0.98, skin * 0.85);
  vec3 graded = ycbcr601ToRgb(vec3(yHdr, ycc.y * sat, ycc.z * sat));
  graded *= vec3(1.028, 1.005, 0.968);
  return clamp(graded, 0.0, 1.0);
}

vec3 applyLeicaAuthentic(vec3 rgb, vec2 uv) {
  vec3 ycc = rgbToYCbCr601(rgb);
  float y = ycc.x;

  float blackAnchor = smoothstep(0.015, 0.09, y);
  float filmic = y * y * (3.0 - 2.0 * y);
  float yLeica = mix(y, filmic, 0.26);
  yLeica = clamp((yLeica - 0.45) * 1.08 + 0.46, 0.0, 1.0) * mix(0.88, 1.0, blackAnchor);

  vec3 graded = ycbcr601ToRgb(vec3(yLeica, ycc.y * 1.06, ycc.z * 1.08));
  graded += vec3(-0.006, 0.0, 0.010) * (1.0 - smoothstep(0.0, 0.30, y));
  graded *= vec3(1.015, 0.998, 0.988);

  vec2 d = (uv - 0.5) * vec2(u_aspect, 1.0);
  float r2 = dot(d, d) / max(u_aspect * 0.32, 0.32);
  float vignette = 1.0 - smoothstep(0.28, 1.35, r2) * 0.22;
  return clamp(graded * vignette, 0.0, 1.0);
}

vec3 applyVivoZeiss(vec3 rgb, vec2 sampleUV) {
  vec3 ycc = rgbToYCbCr601(rgb);
  float y = ycc.x;

  float yZeiss = mix(y, log(1.0 + 2.4 * y) / log(3.4), 0.35 * (1.0 - y));
  yZeiss = mix(yZeiss, yZeiss * yZeiss * (3.0 - 2.0 * yZeiss), 0.28);

  float skin = smoothstep(0.02, 0.07, ycc.z) * smoothstep(0.02, -0.05, ycc.y);
  float sat = mix(1.20, 1.02, skin * 0.78);
  vec3 graded = ycbcr601ToRgb(vec3(yZeiss, ycc.y * sat, ycc.z * sat));
  graded *= vec3(1.02, 1.00, 0.985);

  vec3 bloom = sampleZeissBloom(sampleUV);
  return clamp(graded + bloom * 0.22, 0.0, 1.0);
}

void main() {
  // ImageBitmap uploads row 0 (top) at tex y=0; flip Y once here so OffscreenCanvas output is upright
  vec2 outUV = vec2(v_uv.x, 1.0 - v_uv.y);
  vec2 sampleUV = getCroppedUV(outUV);
  vec3 baseRGB = texture(u_tex, sampleUV).rgb;

  // DOC Mode keeps clean crisp scan tones directly
  if (u_mode == 4) {
    fragColor = vec4(baseRGB, 1.0);
    return;
  }

  // Apply Exposure Bias (Sun slider / PRO EV)
  float evGain = exp2(u_ev * 0.85);
  baseRGB = clamp(baseRGB * evGain / (1.0 + max(baseRGB * evGain - 0.88, 0.0) * 0.45), 0.0, 1.0);

  // NIGHT Mode: clean deep-shadow lift with black-point anchor before color science
  if (u_mode == 2) {
    float yN = luma601(baseRGB);
    float blackAnchor = smoothstep(0.015, 0.085, yN);
    float nightLift = log(1.0 + 4.8 * yN) / log(5.8);
    float yFinal = mix(yN, nightLift, 0.72 * (1.0 - smoothstep(0.10, 0.65, yN)) * blackAnchor);
    baseRGB = clamp(baseRGB * (yFinal / max(yN, 1e-4)), 0.0, 1.0);
  }

  vec3 styledRGB = baseRGB;
  if (u_profile == 0) {
    styledRGB = applyNatural(baseRGB);
  } else if (u_profile == 1) {
    styledRGB = applyIPhonePhotonic(baseRGB);
  } else if (u_profile == 2) {
    styledRGB = applyLeicaAuthentic(baseRGB, outUV);
  } else {
    styledRGB = applyVivoZeiss(baseRGB, sampleUV);
  }

  vec3 outColor = mix(baseRGB, styledRGB, clamp(u_intensity, 0.0, 1.0));

  // PRO Manual White Balance & Contrast
  if (u_mode == 3) {
    outColor *= vec3(1.0 + u_wb * 0.12, 1.0 + u_wb * 0.015, 1.0 - u_wb * 0.11);
    outColor = (outColor - 0.5) * u_contrast + 0.5;
  }

  fragColor = vec4(clamp(outColor, 0.0, 1.0), 1.0);
}
