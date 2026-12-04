#version 300 es
precision highp float;

out vec2 v_uv;

void main() {
  // Fullscreen triangle-strip quad from gl_VertexID (0..3) without VBO allocation
  vec2 pos = vec2(float((gl_VertexID & 1) * 2 - 1), float((gl_VertexID & 2) - 1));
  v_uv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
