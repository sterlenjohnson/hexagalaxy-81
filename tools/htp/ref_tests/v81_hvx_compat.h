/* v81_hvx_compat.h - make v79-targeted HVX float code correct on v81.
 *
 * The Hexagon V81 PRM (80-N3040-23, HVX instruction set) has NO IEEE-output
 * vector arithmetic: Vd.sf=vadd/vsub/vmpy(Vu.sf,Vv.sf) exist on v73-v79 but
 * are absent on v81, where they execute as 0 (measured, skel method 11).
 * v81 float arithmetic writes qf32 (Vd.qf32=vadd/vsub/vmpy(Vu.sf,Vv.sf)),
 * whose v79 encodings are bit-identical to the v81 PRM (0x1fa16020 etc.), and
 * Vd.sf=Vu.qf32 converts back to IEEE in register. qf32 must be converted
 * before any store (the 4 extended bits per vector are not stored by vmem).
 *
 * Force-include AFTER nothing: -include v81_hvx_compat.h. It pulls in the
 * protos first (include-guarded) and then overrides the removed ops.
 */
#pragma once
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#undef Q6_Vsf_vadd_VsfVsf
#undef Q6_Vsf_vsub_VsfVsf
#undef Q6_Vsf_vmpy_VsfVsf
#define Q6_Vsf_vadd_VsfVsf(Vu, Vv) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf((Vu), (Vv)))
#define Q6_Vsf_vsub_VsfVsf(Vu, Vv) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf((Vu), (Vv)))
#define Q6_Vsf_vmpy_VsfVsf(Vu, Vv) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf((Vu), (Vv)))

/* Vd.sf=vabs(Vu.sf) (0x1e0660a0 form) is also absent on v81 (only
 * Vd.qf32=vabs(...) remains). The reference engine uses it in every
 * activation quantizer's max-abs, which zeroed all scales on v81. Exact
 * IEEE replacement: clear the sign bit (integer HVX, valid everywhere). */
#undef Q6_Vsf_vabs_Vsf
#define Q6_Vsf_vabs_Vsf(Vu) Q6_V_vand_VV((Vu), Q6_V_vsplat_R(0x7fffffff))
