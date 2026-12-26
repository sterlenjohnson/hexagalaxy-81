CC = clang
CFLAGS ?= -O3 -march=armv8.2-a+fp16+dotprod+i8mm+bf16 -flto=thin -fno-math-errno -fno-trapping-math -funroll-loops -pthread -Isrc -Wall -Wextra
LDFLAGS ?= -flto=thin -pthread -lm -ldl

SRC = src/gguf.c src/pool.c src/tok.c src/qmat.c src/quant.c src/model.c src/qwen4.c src/gpu.c src/npu.c src/npu_mb.c src/gx.c src/npu_gdn.c src/main.c src/server.c \
      src/expert_cache.c src/async_io.c src/telemetry.c src/prefetch.c src/gq3.c
HDR = $(wildcard src/*.h)

all: fold8

# SME kernels need armv9 + sme; only src/sme.c is built with them so the
# rest of the binary stays armv8.2 code
SME_CFLAGS = -O3 -march=armv9-a+sme+fp16 -fno-math-errno -fno-trapping-math -funroll-loops -pthread -Isrc -Wall -Wextra

src/sme.o: src/sme.c src/sme.h
	$(CC) $(SME_CFLAGS) -c -o $@ src/sme.c

fold8: $(SRC) $(HDR) src/sme.o
	$(CC) $(CFLAGS) -o $@ $(SRC) src/sme.o $(LDFLAGS)

clean:
	rm -f fold8 src/sme.o

.PHONY: all clean
