#include <hexagon_types.h>
#include <hexagon_protos.h>

HVX_Vector fp_add(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_vadd_VsfVsf(a, b); }
HVX_Vector fp_mul(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_vmpy_VsfVsf(a, b); }
HVX_Vector i_add(HVX_Vector a, HVX_Vector b) { return Q6_Vw_vadd_VwVw(a, b); }
float red(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    union { int32_t i; float f; } u;
    u.i = __builtin_HEXAGON_V6_extractw_128B(v, 0);
    return u.f;
}

float probe_add(HVX_Vector one) {
    HVX_Vector two = Q6_Vsf_vadd_VsfVsf(one, one);
    union { HVX_Vector v; float f[32]; } u;
    u.v = two;
    return u.f[0];
}
HVX_Vector probe_eqv(HVX_Vector vw) {
    return Q6_Vsf_equals_Vw(vw);
}
