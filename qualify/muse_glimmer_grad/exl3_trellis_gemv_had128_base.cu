// Baseline standalone wrapper (3-stage unfused EXL3 MUL1 GEMV + post_had128 + svh*BF16).
#define VARIANT_CAND 0
#include "exl3_trellis_gemv_had128_grad_impl.cuh"
