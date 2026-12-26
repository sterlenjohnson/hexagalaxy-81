	.attribute	4, 79	// Tag_arch
	.attribute	5, 79	// Tag_hvx_arch
	.attribute	6, 1	// Tag_hvx_ieeefp
	.attribute	7, 1	// Tag_hvx_qfloat
	.attribute	8, 1	// Tag_zreg
	.file	"hvx_fp_probe.c"
	.text
	.globl	fp_add                          // -- Begin function fp_add
	.p2align	4
	.type	fp_add,@function
fp_add:                                 // @fp_add
// %bb.0:
	{
		v0.sf = vadd(v0.sf,v1.sf)
		jumpr r31
	}
.Lfunc_end0:
	.size	fp_add, .Lfunc_end0-fp_add
                                        // -- End function
	.globl	fp_mul                          // -- Begin function fp_mul
	.p2align	4
	.type	fp_mul,@function
fp_mul:                                 // @fp_mul
// %bb.0:
	{
		v0.sf = vmpy(v0.sf,v1.sf)
		jumpr r31
	}
.Lfunc_end1:
	.size	fp_mul, .Lfunc_end1-fp_mul
                                        // -- End function
	.globl	i_add                           // -- Begin function i_add
	.p2align	4
	.type	i_add,@function
i_add:                                  // @i_add
// %bb.0:
	{
		v0.w = vadd(v0.w,v1.w)
		jumpr r31
	}
.Lfunc_end2:
	.size	i_add, .Lfunc_end2-i_add
                                        // -- End function
	.globl	red                             // -- Begin function red
	.p2align	4
	.type	red,@function
red:                                    // @red
// %bb.0:
	{
		r1:0 = combine(#0,#64)
	}
	{
		v1 = vror(v0,r0)
	}
	{
		v0.sf = vadd(v0.sf,v1.sf)
	}
	{
		r0 = vextract(v0,r1)
	}
	{
		jumpr r31
	}
.Lfunc_end3:
	.size	red, .Lfunc_end3-red
                                        // -- End function
	.globl	probe_add                       // -- Begin function probe_add
	.p2align	4
	.type	probe_add,@function
probe_add:                              // @probe_add
// %bb.0:
	{
		v0.sf = vadd(v0.sf,v0.sf)
		allocframe(r29,#128):raw
	}
	{
		r29 = and(r29,#-128)
	}
	{
		vmem(r29+#0) = v0
	}
	{
		r0 = memw(r29+#0)
		dealloc_return
	}
.Lfunc_end4:
	.size	probe_add, .Lfunc_end4-probe_add
                                        // -- End function
	.globl	probe_eqv                       // -- Begin function probe_eqv
	.p2align	4
	.type	probe_eqv,@function
probe_eqv:                              // @probe_eqv
// %bb.0:
	{
		v0.sf = v0.w
		jumpr r31
	}
.Lfunc_end5:
	.size	probe_eqv, .Lfunc_end5-probe_eqv
                                        // -- End function
	.ident	"clang version 21.1.8"
	.section	".note.GNU-stack","",@progbits
	.addrsig
