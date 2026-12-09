/* SAM -> BAM with htslib, for seeBreaks test inputs.
   Build (rsbuild container): gcc -O2 -o sam2bam sam2bam.c /app/DNAscent/htslib/libhts.a -I/app/DNAscent/htslib -lz -llzma -lbz2 -lpthread -lm
   Run: ./sam2bam in.sam out.bam */
#include <stdio.h>
#include "htslib/sam.h"
int main(int argc, char **argv) {
    samFile *in = sam_open(argv[1], "r"), *out = sam_open(argv[2], "wb");
    if (!in || !out) return 1;
    bam_hdr_t *h = sam_hdr_read(in);
    if (sam_hdr_write(out, h) < 0) return 1;
    bam1_t *b = bam_init1();
    int r;
    while ((r = sam_read1(in, h, b)) >= 0)
        if (sam_write1(out, h, b) < 0) return 1;
    bam_destroy1(b); bam_hdr_destroy(h); sam_close(in);
    return sam_close(out) < 0 || r < -1;
}
