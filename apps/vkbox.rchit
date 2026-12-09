#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadEXT uint payload;
void main() { payload = 1u; }