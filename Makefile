CC = clang
CFLAGS ?= -O3 -march=armv8.2-a+fp16+dotprod+i8mm+bf16 -flto=thin -fno-math-errno -fno-trapping-math -funroll-loops -pthread -Isrc -Wall -Wextra
LDFLAGS ?= -flto=thin -pthread -lm -ldl

SRC = src/gguf.c src/pool.c src/tok.c src/qmat.c src/quant.c src/model.c src/qwen4.c src/gpu.c src/npu.c src/npu_mb.c src/gx.c src/npu_gdn.c src/main.c src/server.c \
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

clean:
	rm -f fold8 src/sme.o $(TP)

.PHONY: all clean
