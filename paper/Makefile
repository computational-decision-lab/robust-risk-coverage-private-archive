LATEXMK ?= latexmk
BUILD ?= build

.PHONY: all clean

all:
	mkdir -p $(BUILD)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=$(BUILD) main.tex

clean:
	rm -rf $(BUILD)
