#version 300 es
precision highp float;

uniform sampler2D u_baseTex;     // Sharpest reference frame (RGBA8)
uniform sampler2D u_incomingTex; // Current incoming burst frame (RGBA8)
uniform sampler2D u_accumTex;    // Ping-Pong accumulator (RGBA16F: rgb=sum, a=weight)
uniform vec2 u_texelSize;
uniform int u_passIndex;         // 0 = init from base, 1..N-1 = align & accumulate
uniform int u_finalize;          // 1 on final frame to normalize rgb / weight
uniform float u_isNight;         // 1.0 in NIGHT mode for wider low-light tolerance

in vec2 v_uv;
out vec4 fragColor;

float luma601(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
  vec3 baseRGB = texture(u_baseTex, v_uv).rgb;

  if (u_passIndex == 0) {
    fragColor = (u_finalize == 1) ? vec4(baseRGB, 1.0) : vec4(baseRGB, 1.0);
    return;
  }

  vec4 accum = texture(u_accumTex, v_uv);

  float bC = luma601(baseRGB);
  float bU = luma601(texture(u_baseTex, v_uv + vec2(0.0, u_texelSize.y)).rgb);
  float bD = luma601(texture(u_baseTex, v_uv - vec2(0.0, u_texelSize.y)).rgb);
  float bL = luma601(texture(u_baseTex, v_uv - vec2(u_texelSize.x, 0.0)).rgb);
  float bR = luma601(texture(u_baseTex, v_uv + vec2(u_texelSize.x, 0.0)).rgb);

  // 9-tap sub-pixel block-matching search (-1.5px to +1.5px)
  vec2 bestOffset = vec2(0.0);
  float bestErr = 1e6;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 off = vec2(float(dx), float(dy)) * 1.5 * u_texelSize;
      vec2 uvS = clamp(v_uv + off, vec2(0.001), vec2(0.999));

      float sC = luma601(texture(u_incomingTex, uvS).rgb);
      float sU = luma601(texture(u_incomingTex, uvS + vec2(0.0, u_texelSize.y)).rgb);
      float sD = luma601(texture(u_incomingTex, uvS - vec2(0.0, u_texelSize.y)).rgb);
      float sL = luma601(texture(u_incomingTex, uvS - vec2(u_texelSize.x, 0.0)).rgb);
      float sR = luma601(texture(u_incomingTex, uvS + vec2(u_texelSize.x, 0.0)).rgb);

      float err = abs(sC - bC) + 0.5 * (abs(sU - bU) + abs(sD - bD) + abs(sL - bL) + abs(sR - bR));
      if (err < bestErr) {
        bestErr = err;
        bestOffset = off;
      }
    }
  }

  vec3 alignedRGB = texture(u_incomingTex, clamp(v_uv + bestOffset, vec2(0.001), vec2(0.999))).rgb;

  // Motion / ghosting rejection (reject diff > 0.18, slightly wider smooth knee in Night mode)
  vec3 delta = abs(alignedRGB - baseRGB);
  float diff = max(max(delta.r, delta.g), delta.b);
  float kneeLow = mix(0.06, 0.09, u_isNight);
  float weight = (diff > 0.18) ? 0.0 : (1.0 - smoothstep(kneeLow, 0.18, diff));

  accum.rgb += alignedRGB * weight;
  accum.a += weight;

  if (u_finalize == 1) {
    fragColor = vec4(clamp(accum.rgb / max(accum.a, 1.0), 0.0, 1.0), 1.0);
  } else {
    fragColor = accum;
  }
}
