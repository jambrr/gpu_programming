.PHONY: all build clean help

NVCC ?= /usr/local/cuda-13.2/bin/nvcc
NVCCFLAGS ?= -O3 -arch=native
BUILD := build

# Every <topic>/<name>.cu becomes the binary build/<topic>/<name>.
# Drop a new file like vision/grayscale.cu in and it is picked up automatically.
SRCS := $(filter-out common/%,$(wildcard */*.cu))
BINS := $(patsubst %.cu,$(BUILD)/%,$(SRCS))
HEADERS := $(wildcard common/*.cuh)

# Our headers use -I; third-party headers use -isystem so their warnings stay quiet.
INCLUDES := -Icommon -isystem third_party/stb

all: $(BINS)
build: all

$(BUILD)/%: %.cu $(HEADERS)
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $<

clean:
	rm -rf $(BUILD)

help:
	@echo "Usage: make [target] [NVCC=...] [NVCCFLAGS=...]"
	@echo ""
	@echo "Targets:"
	@echo "  all (default)    Build every program below"
	@echo "  build            Same as all"
	@echo "  <program>        Build one, e.g. make $(firstword $(BINS))"
	@echo "  clean            Delete $(BUILD)/"
	@echo "  help             Show this message"
	@echo ""
	@echo "Programs (from */*.cu):"
	@$(foreach b,$(BINS),echo "  $(b)";)
	@echo ""
	@echo "Settings:"
	@echo "  NVCC=$(NVCC)"
	@echo "  NVCCFLAGS=$(NVCCFLAGS)"
