#pragma once

#include "Type.h"

// Use the selected type's directed-rounding instructions for every bound.
#if CADDIST_USE_DOUBLE
static __device__ __forceinline__ Scalar addRoundedDown(Scalar a, Scalar b) {
    return __dadd_rd(a, b);
}
static __device__ __forceinline__ Scalar addRoundedUp(Scalar a, Scalar b) {
    return __dadd_ru(a, b);
}
static __device__ __forceinline__ Scalar subtractRoundedDown(Scalar a, Scalar b) {
    return __dsub_rd(a, b);
}
static __device__ __forceinline__ Scalar subtractRoundedUp(Scalar a, Scalar b) {
    return __dsub_ru(a, b);
}
static __device__ __forceinline__ Scalar multiplyRoundedDown(Scalar a, Scalar b) {
    return __dmul_rd(a, b);
}
static __device__ __forceinline__ Scalar multiplyRoundedUp(Scalar a, Scalar b) {
    return __dmul_ru(a, b);
}
static __device__ __forceinline__ Scalar divideRoundedDown(Scalar a, Scalar b) {
    return __ddiv_rd(a, b);
}
static __device__ __forceinline__ Scalar divideRoundedUp(Scalar a, Scalar b) {
    return __ddiv_ru(a, b);
}
static __device__ __forceinline__ Scalar sqrtRoundedDown(Scalar a) {
    return __dsqrt_rd(a);
}
static __device__ __forceinline__ Scalar sqrtRoundedUp(Scalar a) {
    return __dsqrt_ru(a);
}
static __device__ __forceinline__ ScalarBits scalarToBits(Scalar a) {
    return static_cast<ScalarBits>(__double_as_longlong(a));
}
#else
static __device__ __forceinline__ Scalar addRoundedDown(Scalar a, Scalar b) {
    return __fadd_rd(a, b);
}
static __device__ __forceinline__ Scalar addRoundedUp(Scalar a, Scalar b) {
    return __fadd_ru(a, b);
}
static __device__ __forceinline__ Scalar subtractRoundedDown(Scalar a, Scalar b) {
    return __fsub_rd(a, b);
}
static __device__ __forceinline__ Scalar subtractRoundedUp(Scalar a, Scalar b) {
    return __fsub_ru(a, b);
}
static __device__ __forceinline__ Scalar multiplyRoundedDown(Scalar a, Scalar b) {
    return __fmul_rd(a, b);
}
static __device__ __forceinline__ Scalar multiplyRoundedUp(Scalar a, Scalar b) {
    return __fmul_ru(a, b);
}
static __device__ __forceinline__ Scalar divideRoundedDown(Scalar a, Scalar b) {
    return __fdiv_rd(a, b);
}
static __device__ __forceinline__ Scalar divideRoundedUp(Scalar a, Scalar b) {
    return __fdiv_ru(a, b);
}
static __device__ __forceinline__ Scalar sqrtRoundedDown(Scalar a) {
    return __fsqrt_rd(a);
}
static __device__ __forceinline__ Scalar sqrtRoundedUp(Scalar a) {
    return __fsqrt_ru(a);
}
static __device__ __forceinline__ ScalarBits scalarToBits(Scalar a) {
    return __float_as_uint(a);
}
#endif
