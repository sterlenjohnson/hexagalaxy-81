/* gq3.h - whole-token Qwen3 (dense, Q8_0) decode on the Adreno GPU via
 * OpenCL: coalesced int8-dot matvecs, GPU-resident KV cache and residual,
 * and the full token recorded once with cl_qcom_recordable_queues
 * (2026-12-22). Enabled with FOLD8_GQ3=1; prefill stays on the CPU. */
#pragma once
#include "model.h"

/* 1 if FOLD8_GQ3=1 and the GPU path initialised for this model */
int gq3_enabled(qwen_model *m);
/* one decode step (T=1) on the GPU; returns m->logits or NULL on failure */
float *gq3_decode(qwen_model *m, int token, int pos);
/* before a CPU eval at pos0: pull GPU-written KV rows back to the CPU cache */
void gq3_before_cpu_eval(qwen_model *m, int pos0);
void gq3_after_cpu_eval(qwen_model *m, int end);
void gq3_free(void);
