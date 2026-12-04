#version 300 es
precision highp float;

uniform sampler2D u_videoTex;
uniform int u_profile;     // 0=Natural, 1=iPhone Photonic, 2=Leica Authentic, 3=Vivo ZEISS
uniform int u_mode;        // 0=PHOTO, 1=PORTRAIT, 2=NIGHT, 3=PRO, 4=DOC
uniform float u_intensity; // 0.0 to 1.0
uniform float u_zoom;      // 1.0 to 5.0
uniform float u_ev;        // Exposure bias
uniform float u_wb;        // PRO White Balance
uniform float u_contrast;  // PRO Contrast
uniform vec2 u_cropScale;  // Aspect-ratio crop scale
uniform float u_aspect;    // Display width / height
uniform float u_mirror;    // 1.0 for front camera preview
uniform int u_zebra;       // 1 = highlight clipping warning (> 0.96)
uniform float u_time;      // Animated zebra phase
uniform vec2 u_focusPoint; // Tap-to-focus UV

in vec2 v_uv;
out vec4 fragColor;

float luma601(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
  // Flip Y in shader so WebGL avoids slow CPU UNPACK_FLIP_Y_WEBGL copies on mobile video frames
  vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
  if (u_mirror > 0.5) uv.x = 1.0 - uv.x;
  vec2 sampleUV = clamp((uv - 0.5) * u_cropScale / max(u_zoom, 1.0) + 0.5, vec2(0.001), vec2(0.999));

  vec3 raw = texture(u_videoTex, sampleUV).rgb;
  float evGain = exp2(u_ev * 0.85);
  raw = clamp(raw * evGain / (1.0 + max(raw * evGain - 0.9, 0.0) * 0.4), 0.0, 1.0);

  if (u_mode == 2) {
    // NIGHT mode live low-light shadow boost
    raw = log(1.0 + 3.4 * raw) / log(4.4);
  } else if (u_mode == 4) {
    // DOC mode live crisp contrast preview
    float yd = luma601(raw);
    raw = mix(raw, vec3(smoothstep(0.18, 0.86, yd)), 0.55);
  }

  vec3 styled = raw;
  float y = luma601(raw);

  if (u_profile == 0) {
    float lift = mix(y, log(1.0 + 1.8 * y) / log(2.8), 0.25 * (1.0 - y));
    styled *= (lift / max(y, 1e-4));
  } else if (u_profile == 1) {
    float lift = mix(y, log(1.0 + 3.2 * y) / log(4.2), 0.45 * (1.0 - y));
    styled *= (lift / max(y, 1e-4));
    styled = mix(vec3(luma601(styled)), styled, 1.12);
    styled *= vec3(1.025, 1.005, 0.97);
  } else if (u_profile == 2) {
    float s = y * y * (3.0 - 2.0 * y);
    float yL = clamp((mix(y, s, 0.26) - 0.45) * 1.08 + 0.46, 0.0, 1.0);
    styled *= (yL / max(y, 1e-4));
    vec2 d = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float r2 = dot(d, d) / max(u_aspect * 0.32, 0.32);
    styled *= (1.0 - smoothstep(0.28, 1.35, r2) * 0.22);
  } else {
    float lift = mix(y, log(1.0 + 2.4 * y) / log(3.4), 0.35 * (1.0 - y));
    styled *= (lift / max(y, 1e-4));
    styled = mix(vec3(luma601(styled)), styled, 1.18);
    styled *= vec3(1.02, 1.00, 0.985);
  }

  vec3 outColor = clamp(mix(raw, styled, clamp(u_intensity, 0.0, 1.0)), 0.0, 1.0);

  if (u_mode == 3) {
    outColor *= vec3(1.0 + u_wb * 0.12, 1.0 + u_wb * 0.015, 1.0 - u_wb * 0.11);
    outColor = clamp((outColor - 0.5) * u_contrast + 0.5, 0.0, 1.0);
  } else if (u_mode == 1) {
    // PORTRAIT live focus vignette preview
    vec2 fuv = vec2(u_mirror > 0.5 ? (1.0 - u_focusPoint.x) : u_focusPoint.x, u_focusPoint.y);
    float dp = length((v_uv - fuv) / vec2(0.35, 0.48));
    outColor *= (1.0 - smoothstep(0.65, 1.6, dp) * 0.22);
  }

  if (u_zebra == 1) {
    float outLuma = luma601(outColor);
    if (outLuma > 0.96) {
      float stripe = step(0.0, sin((gl_FragCoord.x + gl_FragCoord.y) * 0.42 - u_time * 8.0));
      vec3 zebraCol = mix(vec3(0.08, 0.08, 0.08), vec3(1.0, 0.84, 0.04), stripe);
      outColor = mix(outColor, zebraCol, 0.78);
    }
  }

  fragColor = vec4(outColor, 1.0);
}
