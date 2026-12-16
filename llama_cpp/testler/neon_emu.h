/* Scalar emulation of the Arm NEON intrinsics used by the Q3_H128/Q8_H128 kernels, so the NEON code paths can be
 * compiled and checked on x86 without Arm hardware or an emulator. Semantics follow the Arm ACLE definitions.
 * Only the intrinsics these kernels use are provided. C and C++. */
#pragma once
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <immintrin.h>   /* _cvtsh_ss for fp16 -> fp32 */

typedef struct { float    v[4];  } float32x4_t;
typedef struct { float    v[2];  } float32x2_t;
typedef struct { int32_t  v[4];  } int32x4_t;
typedef struct { int16_t  v[8];  } int16x8_t;
typedef struct { int16_t  v[4];  } int16x4_t;
typedef struct { int8_t   v[16]; } int8x16_t;
typedef struct { int8_t   v[8];  } int8x8_t;
typedef struct { uint8_t  v[16]; } uint8x16_t;
typedef struct { uint16_t v[8];  } uint16x8_t;
typedef struct { uint16_t v[8];  } float16x8_t;   /* raw IEEE half bits */
typedef struct { uint16_t v[4];  } float16x4_t;

#define EMU static inline
/* loads / stores */
EMU float32x4_t vld1q_f32(const float * p) { float32x4_t r; memcpy(r.v, p, 16); return r; }
EMU void        vst1q_f32(float * p, float32x4_t a) { memcpy(p, a.v, 16); }
EMU uint8x16_t  vld1q_u8(const uint8_t * p) { uint8x16_t r; memcpy(r.v, p, 16); return r; }
EMU int8x16_t   vld1q_s8(const int8_t * p) { int8x16_t r; memcpy(r.v, p, 16); return r; }
EMU void        vst1q_s8(int8_t * p, int8x16_t a) { memcpy(p, a.v, 16); }
EMU int16x8_t   vld1q_s16(const int16_t * p) { int16x8_t r; memcpy(r.v, p, 16); return r; }
EMU uint16x8_t  vld1q_u16(const uint16_t * p) { uint16x8_t r; memcpy(r.v, p, 16); return r; }
/* dup */
EMU float32x4_t vdupq_n_f32(float x) { float32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = x; return r; }
EMU int32x4_t   vdupq_n_s32(int32_t x) { int32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = x; return r; }
EMU uint8x16_t  vdupq_n_u8(uint8_t x) { uint8x16_t r; for (int i = 0; i < 16; ++i) r.v[i] = x; return r; }
/* reinterpret */
EMU int8x16_t   vreinterpretq_s8_u8(uint8x16_t a) { int8x16_t r; memcpy(r.v, a.v, 16); return r; }
EMU float16x8_t vreinterpretq_f16_u16(uint16x8_t a) { float16x8_t r; memcpy(r.v, a.v, 16); return r; }
/* u8 logic / shifts (shift amount must be a constant on Arm; any value here) */
EMU uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) { for (int i = 0; i < 16; ++i) a.v[i] &= b.v[i]; return a; }
EMU uint8x16_t vorrq_u8(uint8x16_t a, uint8x16_t b) { for (int i = 0; i < 16; ++i) a.v[i] |= b.v[i]; return a; }
EMU uint8x16_t vshrq_n_u8(uint8x16_t a, int n) { for (int i = 0; i < 16; ++i) a.v[i] = (uint8_t) (a.v[i] >> n); return a; }
EMU uint8x16_t vshlq_n_u8(uint8x16_t a, int n) { for (int i = 0; i < 16; ++i) a.v[i] = (uint8_t) (a.v[i] << n); return a; }
/* int32 */
EMU int32x4_t vaddq_s32(int32x4_t a, int32x4_t b) { for (int i = 0; i < 4; ++i) a.v[i] += b.v[i]; return a; }
EMU int32x4_t vmlsq_n_s32(int32x4_t a, int32x4_t b, int32_t c) { for (int i = 0; i < 4; ++i) a.v[i] -= b.v[i]*c; return a; }
EMU int32_t   vgetq_lane_s32(int32x4_t a, int l) { return a.v[l]; }
EMU int32x4_t vsetq_lane_s32(int32_t x, int32x4_t a, int l) { a.v[l] = x; return a; }
EMU int32_t   vaddvq_s32(int32x4_t a) { return a.v[0] + a.v[1] + a.v[2] + a.v[3]; }
EMU int32x4_t vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc.v[i] += (int32_t) a.v[4*i + j] * b.v[4*i + j];
    return acc;
}
EMU int32x4_t vdotq_laneq_s32(int32x4_t acc, int8x16_t a, int8x16_t b, int lane) {
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc.v[i] += (int32_t) a.v[4*i + j] * b.v[4*lane + j];
    return acc;
}
#define ggml_vdotq_s32(a, b, c) vdotq_s32(a, b, c)
/* widen / narrow */
EMU int16x4_t vget_low_s16(int16x8_t a) { int16x4_t r; memcpy(r.v, a.v, 8); return r; }
EMU int32x4_t vmovl_s16(int16x4_t a) { int32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i]; return r; }
EMU int32x4_t vmovl_high_s16(int16x8_t a) { int32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[4 + i]; return r; }
EMU int16x4_t vmovn_s32(int32x4_t a) { int16x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = (int16_t) a.v[i]; return r; }
EMU int16x8_t vcombine_s16(int16x4_t a, int16x4_t b) { int16x8_t r; memcpy(r.v, a.v, 8); memcpy(r.v + 4, b.v, 8); return r; }
EMU int8x8_t  vmovn_s16(int16x8_t a) { int8x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (int8_t) a.v[i]; return r; }
EMU int8x16_t vcombine_s8(int8x8_t a, int8x8_t b) { int8x16_t r; memcpy(r.v, a.v, 8); memcpy(r.v + 8, b.v, 8); return r; }
/* fp16 -> fp32 */
EMU float16x4_t vget_low_f16(float16x8_t a) { float16x4_t r; memcpy(r.v, a.v, 8); return r; }
EMU float32x4_t vcvt_f32_f16(float16x4_t a) { float32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = _cvtsh_ss(a.v[i]); return r; }
EMU float32x4_t vcvt_high_f32_f16(float16x8_t a) { float32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = _cvtsh_ss(a.v[4 + i]); return r; }
/* float */
EMU float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { for (int i = 0; i < 4; ++i) a.v[i] += b.v[i]; return a; }
EMU float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { for (int i = 0; i < 4; ++i) a.v[i] -= b.v[i]; return a; }
EMU float32x4_t vdivq_f32(float32x4_t a, float32x4_t b) { for (int i = 0; i < 4; ++i) a.v[i] /= b.v[i]; return a; }
EMU float32x4_t vmulq_n_f32(float32x4_t a, float b) { for (int i = 0; i < 4; ++i) a.v[i] *= b; return a; }
EMU float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { for (int i = 0; i < 4; ++i) a.v[i] = fmaf(b.v[i], c.v[i], a.v[i]); return a; }
EMU float32x4_t vmlaq_n_f32(float32x4_t a, float32x4_t b, float c) { for (int i = 0; i < 4; ++i) { float t = b.v[i]*c; a.v[i] = a.v[i] + t; } return a; }
EMU float32x4_t vcvtq_f32_s32(int32x4_t a) { float32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = (float) a.v[i]; return r; }
EMU int32x4_t   vcvtq_s32_f32(float32x4_t a) { int32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = (int32_t) a.v[i]; return r; }
EMU float32x4_t vrndnq_f32(float32x4_t a) { for (int i = 0; i < 4; ++i) a.v[i] = nearbyintf(a.v[i]); return a; }
EMU float32x4_t vmaxq_f32(float32x4_t a, float32x4_t b) { for (int i = 0; i < 4; ++i) a.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return a; }
EMU float32x4_t vminq_f32(float32x4_t a, float32x4_t b) { for (int i = 0; i < 4; ++i) a.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i]; return a; }
EMU float32x4_t vabsq_f32(float32x4_t a) { for (int i = 0; i < 4; ++i) a.v[i] = fabsf(a.v[i]); return a; }
EMU float       vmaxvq_f32(float32x4_t a) { float m = a.v[0]; for (int i = 1; i < 4; ++i) m = a.v[i] > m ? a.v[i] : m; return m; }
EMU float       vaddvq_f32(float32x4_t a) { return (a.v[0] + a.v[1]) + (a.v[2] + a.v[3]); }
EMU float32x4_t vtrn1q_f32(float32x4_t a, float32x4_t b) { float32x4_t r = {{a.v[0], b.v[0], a.v[2], b.v[2]}}; return r; }
EMU float32x4_t vtrn2q_f32(float32x4_t a, float32x4_t b) { float32x4_t r = {{a.v[1], b.v[1], a.v[3], b.v[3]}}; return r; }
EMU float32x2_t vget_low_f32(float32x4_t a) { float32x2_t r = {{a.v[0], a.v[1]}}; return r; }
EMU float32x2_t vget_high_f32(float32x4_t a) { float32x2_t r = {{a.v[2], a.v[3]}}; return r; }
EMU float32x4_t vcombine_f32(float32x2_t a, float32x2_t b) { float32x4_t r = {{a.v[0], a.v[1], b.v[0], b.v[1]}}; return r; }
EMU float32x2_t vadd_f32(float32x2_t a, float32x2_t b) { a.v[0] += b.v[0]; a.v[1] += b.v[1]; return a; }
EMU float32x2_t vsub_f32(float32x2_t a, float32x2_t b) { a.v[0] -= b.v[0]; a.v[1] -= b.v[1]; return a; }
#undef EMU
