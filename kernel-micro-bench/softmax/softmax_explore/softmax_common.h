/* Shared definitions for the softmax design exploration.
   Layout: in/out [sides][16 bins][A anchors] (YOLOv8n DFL: sides = 4, A = 8400).
   Every kernel must handle any A with A % 8 == 0 (use a tail path if its width does not divide A),
   and must produce y = softmax over the 16 bins for every (side, anchor) column.          */
#pragma once
#include <immintrin.h>

typedef void (*sm_fn)(int sides, int A, float* restrict in, float* restrict out);
struct variant { const char* name; sm_fn fn; };

/* exp polynomial (minimax, degree 5) for 2^f, f in [-0.5, 0.5] */
#define SM_LOG2E 1.4426950408889634f
#define SM_C5 0.0013266970636323094f
#define SM_C4 0.009675459936261177f
#define SM_C3 0.05550742521882057f
#define SM_C2 0.24022121727466583f
#define SM_C1 0.6931469440460205f
#define SM_C0 1.0000001192092896f
