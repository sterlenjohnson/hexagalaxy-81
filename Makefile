CC = clang
CFLAGS ?= -O3 -march=armv8.2-a+fp16+dotprod+i8mm+bf16 -flto=thin -fno-math-errno -fno-trapping-math -funroll-loops -pthread -Isrc -Wall -Wextra
LDFLAGS ?= -flto=thin -pthread -lm -ldl

SRC = src/gguf.c src/pool.c src/tok.c src/qmat.c src/quant.c src/model.c src/qwen4.c src/gpu.c src/npu.c src/npu_mb.c src/gx.c src/npu_gdn.c src/npu_mm.c src/main.c src/server.c src/engine.c src/session.c src/chat.c src/json.c src/jrule.c \
      src/expert_cache.c src/async_io.c src/telemetry.c src/prefetch.c src/gq3.c src/ink2.c src/dory.c src/gemma.c \
      src/media.c src/vision.c src/audio.c src/gemma_enc.c
TP = src/third_party/wuffs/wuffs-image.o src/third_party/wuffs/wuffs-v0.4-impl.o src/third_party/miniaudio/miniaudio.o
HDR = $(wildcard src/*.h)

all: fold8

# SME kernels need armv9 + sme; only src/sme.c is built with them so the
# rest of the binary stays armv8.2 code
SME_CFLAGS = -O3 -march=armv9-a+sme+fp16 -fno-math-errno -fno-trapping-math -funroll-loops -pthread -Isrc -Wall -Wextra

src/sme.o: src/sme.c src/sme.h
	$(CC) $(SME_CFLAGS) -c -o $@ src/sme.c

# picture and sound file decoders (Wuffs, miniaudio), unchanged third-party code
$(TP): %.o: %.c
	$(CC) -O2 -w -c -o $@ $<

fold8: $(SRC) $(HDR) src/sme.o $(TP)
	$(CC) $(CFLAGS) -o $@ $(SRC) src/sme.o $(TP) $(LDFLAGS)

# ---- tests -------------------------------------------------------------
# make test        needs no model file and no GPU
# make test-model  needs MODEL (a GGUF with TENSOR in Q8_0), the Adreno GPU, and
#                  ggml's reference decoders (GGML_BASE); parts without them are left out
TDIR = tools/out/test
TCFLAGS = -O3 -march=armv8.2-a+fp16+dotprod+i8mm+bf16 -fno-math-errno -fno-trapping-math -pthread -Isrc -Wall -Wno-unused-function -Wno-implicit-const-int-float-conversion
TLIB = $(addprefix $(TDIR)/lib/,pool.o qmat.o gguf.o async_io.o prefetch.o expert_cache.o kv_cache.o telemetry.o vk.o) src/sme.o
TESTS_MODEL = test_kernels test_formats test_vk
TESTS = $(filter-out $(TESTS_MODEL),$(patsubst tools/%.c,%,$(wildcard tools/test_*.c)))
TESTS += test_cli
# these include src/quant.c to reach its static functions
TESTS_OWNQ = test_bf16_dot test_deq_exact test_iq1_int8 test_km_unpack test_prefill_fused
MODEL ?= $(HOME)/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
TENSOR ?= blk.0.hc_attn_down_inject.weight
GGML_BASE ?= $(HOME)/llama-qwen4/build/ggml/src/libggml-base.a

$(TDIR)/lib/%.o: src/%.c $(HDR)
	@mkdir -p $(@D)
	$(CC) $(TCFLAGS) -c -o $@ $<

$(addprefix $(TDIR)/,$(TESTS_OWNQ)): $(TDIR)/%: tools/%.c src/quant.c $(TLIB)
	$(CC) $(TCFLAGS) -o $@ $< $(TLIB) -lm -ldl

$(TDIR)/test_formats: tools/test_formats.c $(TDIR)/lib/quant.o
	$(CC) $(TCFLAGS) -o $@ $^ $(GGML_BASE) -lm -ldl -lc++_shared -fopenmp -static-openmp

$(TDIR)/%: tools/%.c $(TDIR)/lib/quant.o $(TLIB)
	$(CC) $(TCFLAGS) -o $@ $< $(TDIR)/lib/quant.o $(TLIB) -lm -ldl

# test_engine includes the engine and uses section garbage collection for its unused model backends.
$(TDIR)/test_engine: tools/test_engine.c src/engine.c src/engine.h src/jrule.c src/json.c src/prompt_draft.h src/thermal.h src/cpu_gov.h src/cpu_limit.h src/cpu_topo.h $(TDIR)/lib/pool.o
	$(CC) $(TCFLAGS) -ffunction-sections -fdata-sections -o $@ $< $(TDIR)/lib/pool.o -Wl,--gc-sections -lm -ldl
$(TDIR)/test_media: tools/test_media.c src/media.c $(HDR)
	$(CC) $(TCFLAGS) -ffunction-sections -fdata-sections -o $@ $< -Wl,--gc-sections -lm -ldl
$(TDIR)/test_cli: tools/test_cli.sh fold8
	@mkdir -p $(@D)
	cp $< $@
	chmod +x $@

# tests that include src/*.c directly track those implementations too.
$(TDIR)/test_async_io_fallback: tools/test_async_io_fallback.c src/async_io.c src/async_io.h
	$(CC) $(TCFLAGS) -o $@ tools/test_async_io_fallback.c src/async_io.c -Wl,--wrap=pread -Wl,--wrap=close -lm -ldl
$(TDIR)/test_server_http: tools/test_server_http.c src/server.c src/server.h src/json.c src/json.h $(HDR)
	$(CC) $(TCFLAGS) -ffunction-sections -fdata-sections -o $@ $< -Wl,--gc-sections -lm -ldl
$(TDIR)/test_sampler: tools/test_sampler.c src/qwen4.c src/qwen4.h $(HDR)
	$(CC) $(TCFLAGS) -ffunction-sections -fdata-sections -o $@ $< -Wl,--gc-sections -lm -ldl
$(TDIR)/test_session: src/session.c src/session.h src/session_disk.h src/state.h
$(TDIR)/test_jrule: src/jrule.c src/jrule.h src/json.c src/json.h
$(TDIR)/test_chat: src/chat.c src/chat.h src/json.c src/json.h src/tok.c src/tok.h
$(TDIR)/test_route_cache: src/route_cache.h
$(TDIR)/test_prompt_draft: src/prompt_draft.h
$(TDIR)/test_thermal: src/thermal.h
$(TDIR)/test_cpu_limit: src/cpu_limit.h src/cpu_gov.h src/cpu_topo.h src/thermal.h src/pool.h

$(TDIR)/random.bin:
	@mkdir -p $(@D)
	head -c 25165824 /dev/urandom > $@

test: $(addprefix $(TDIR)/,$(TESTS)) $(TDIR)/random.bin
	@ARGS_test_async_io="$(TDIR)/random.bin" ARGS_test_cli_1="./fold8" sh tools/run_tests.sh $(TDIR) $(TESTS)

TM = $(if $(wildcard $(MODEL)),test_kernels) $(if $(wildcard $(GGML_BASE)),test_formats) test_vk
test-model: $(addprefix $(TDIR)/,$(TM))
	@ARGS_test_kernels_1="$(MODEL)" ARGS_test_kernels_2="$(TENSOR)" sh tools/run_tests.sh $(TDIR) $(TM)

clean:
	rm -f fold8 src/sme.o $(TP)
	rm -rf $(TDIR)

.PHONY: all clean test test-model
