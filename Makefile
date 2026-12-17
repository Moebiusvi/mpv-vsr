CC      ?= cc
CLANG   ?= clang
CFLAGS  ?= -O2 -g
VS_CFLAGS := $(shell pkg-config --cflags vapoursynth 2>/dev/null || echo -I/usr/include/vapoursynth)

build/libmpv-vsr.so: src/plugin.c src/engine.c src/engine.h src/kernels.h src/kernels.ptx
	@mkdir -p build
	$(CC) -std=gnu17 -Wall -Wextra $(CFLAGS) -fPIC -fvisibility=hidden -shared $(VS_CFLAGS) \
		-DKERNELS_PTX='"$(abspath src/kernels.ptx)"' -o $@ src/plugin.c src/engine.c \
		$(LDFLAGS) -Wl,-z,noexecstack -pthread -ldl

# The generated PTX is checked in; clang is only needed to change the kernels.
ptx:
	$(CLANG) --target=nvptx64-nvidia-cuda -march=sm_75 -O3 -ffp-contract=fast -std=gnu17 \
		-Wall -Wextra -S -o src/kernels.ptx src/kernels.c

clean:
	rm -rf build

.PHONY: ptx clean
