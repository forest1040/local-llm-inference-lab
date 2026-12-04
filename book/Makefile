PDF_NAME := MiniMaxM4_Guide

.PHONY: all clean distclean

all:
	mkdir -p build/tex-cache
	TEXMFVAR="$(CURDIR)/build/tex-cache" TEXMFCACHE="$(CURDIR)/build/tex-cache" latexmk -lualatex -interaction=nonstopmode -halt-on-error -jobname=$(PDF_NAME) -auxdir=build -outdir=. MiniMaxM4.tex

clean:
	latexmk -C -jobname=$(PDF_NAME) -auxdir=build -outdir=. MiniMaxM4.tex

distclean: clean
	rm -rf build
