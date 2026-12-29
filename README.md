# DNAscent
[![Documentation Status](https://readthedocs.org/projects/dnascent/badge/?version=latest)](https://dnascent.readthedocs.io/en/latest/?badge=latest)

DNAscent detects the base analogues BrdU and EdU in single DNA molecules sequenced on Oxford Nanopore R10.4.1 flow cells.

When BrdU and EdU are pulsed into cells, replication forks build them into nascent DNA. DNAscent finds those analogue tracks on each read, so you can map replication forks, origins, and stalled forks across the genome without DNA fibre analysis. It also works as a replication stress assay by measuring DNA breaks at replication forks. Data from Flongle, MinION, GridION, and PromethION are supported.

This repository is the Salk AIRC fork of [MBoemo/DNAscent](https://github.com/MBoemo/DNAscent). Version 5.0.0 is a pure-Rust implementation (`noodles` BAM/BGZF, a direct FlatBuffers POD5 reader, and `safetensors` weights) with no C HDF5 or `htslib` dependencies. By default, `detect` runs the exact v4 model in strict FP32 with folded BatchNorm and CUDA Graphs, matching the C++ 4.2.1 CPU reference within `3e-6` on NVIDIA CUDA and `4e-6` on Apple Metal.

## How it works
Start from your POD5 directory and a BAM file that Dorado aligned to your reference genome. Then run:

| Step | What it does |
|---|---|
| `detect` | Gives the probability of BrdU and EdU at every thymidine on every read, and writes a modBAM or `.detect` file. Accepts `-p pod5/` directly (no `index` step needed) or a legacy `-i index.dnascent`. |
| `forkSense` | Finds analogue tracks, replication forks, origins, and termination sites, and writes BED files you can load into IGV. Pass `--hsmm` for the continuous-probability 5-state HSMM caller and calibrated stall Bayes factor. |
| `seeBreaks` | Tests whether DNA breaks occur more often than expected at replication forks using an exact censored Kaplan-Meier estimator (`--legacy` restores the 4.2.1 Monte Carlo bootstrap). |
| `meIODy` | Estimates inter-origin distance using an exact 1D KJMA analytical likelihood and profile-likelihood 95% CI (`--legacy` restores the 4.2.1 Gillespie search). |
| `index` | Optional. Maps each read ID to its POD5 file when using `-i index.dnascent`. |

The [documentation](https://dnascent.readthedocs.io) describes the core workflow and downstream file formats.

## Quick start
You do not need to compile anything: DNAscent runs from the container image `ghcr.io/salk-airc/dnascent` or the native macOS arm64 tarball attached to GitHub Releases. Put the POD5 folder, `alignment.bam`, and `reference.fasta` in one folder and run every command from that folder when using a container.

### On a cluster with Apptainer (NVIDIA, AMD, or Intel GPU)
Download the image once:
```shell
apptainer pull DNAscent.sif docker://ghcr.io/salk-airc/dnascent:latest
```
Run detection directly on the POD5 directory (adding `--manifest` writes a small read-span TSV so `seeBreaks` and `meIODy` skip scanning the BAM later):
```shell
apptainer run --nv DNAscent.sif detect -b alignment.bam -r reference.fasta -p pod5/ -o detect.bam --manifest reads.tsv --GPU 0 -t $(nproc)
```
On a Slurm cluster, run that command inside a job that requests a GPU.

### On Linux with Docker
For an NVIDIA GPU, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) first:
```shell
docker run --rm --gpus all -u "$(id -u):$(id -g)" -v "$PWD":/data ghcr.io/salk-airc/dnascent:latest detect -b alignment.bam -r reference.fasta -p pod5/ -o detect.bam --manifest reads.tsv --GPU 0 -t $(nproc)
```
For an AMD or Intel GPU, replace `--gpus all` with `--device /dev/dri --group-add "$(getent group render | cut -d: -f3)"`.

### On a Mac (Apple silicon)
Download `DNAscent-macos-arm64.tar.gz` from the [GitHub Releases](https://github.com/salk-airc/DNAscent/releases) page and unpack it. The native binary runs directly on the Apple GPU through Metal with no container VM:
```shell
tar -xzf DNAscent-macos-arm64.tar.gz
./DNAscent/bin/DNAscent detect -b alignment.bam -r reference.fasta -p pod5/ -o detect.bam --manifest reads.tsv --GPU 0 -t $(sysctl -n hw.ncpu)
```
Podman with `libkrun` also works with the Linux arm64 container image (`podman run --rm --device /dev/dri -v "$PWD":/data ghcr.io/salk-airc/dnascent:latest ...`).

### Fast alignment and distilled student models
- `--use-moves`: reads Dorado `mv:B:c` move tables directly from the BAM, bypassing scrappie event detection and banded Viterbi alignment. On `all.sam`, it rescued the read that Viterbi failed to align while staying within 0.012 mean absolute difference of default `detect`.
- `--reorder-by-pod5`: sorts incoming BAM reads in 50,000-read windows by POD5 file and batch order to reduce random disk seeks on large runs.
- `--model <path>`: loads either a v4 directory/`model.safetensors` or a distilled `StudentV5` T-only dilated ConvNeXt checkpoint (`arch = "v5_t_convnext"`). The PyTorch training and distillation scripts live in [dnascent-train/](dnascent-train/).

### What to expect
With a GPU, `detect` prints `Running the model on` followed by the GPU name. If it cannot reach the GPU, it prints a warning and runs on the CPU. `-t N` sets the number of CPU worker threads that prepare reads ahead of the GPU; 24 to 32 threads per GPU keep an NVIDIA A40 fed. To use multiple GPUs with work-stealing dispatch, pass a comma-separated list such as `--GPU 0,1`.

On a 5,404-read benchmark (`193x all.sam`):
- NVIDIA A40 (`-t 32 --GPU 0`, ~30% concurrent load from another job): 392 reads/s for default `detect` (v4 CNN), 386 reads/s with `--use-moves` at `-t 24`, and 1,191 reads/s on CPU alone with a distilled `StudentV5` checkpoint (`--model ... --use-moves`).
- Apple M5 Pro (`-t 12`): 132 reads/s on Metal for default `detect` and 1,101 reads/s on CPU alone with `StudentV5`.

NVIDIA GPUs from Maxwell onward run through CUDA and need only the host NVIDIA driver. AMD and Intel GPUs run through Vulkan, and macOS runs through Metal. Set `DNASCENT_GPU_BACKEND=cuda` or `DNASCENT_GPU_BACKEND=wgpu` to force a backend.

### Next steps
Run `forkSense`, `seeBreaks`, and `meIODy` on the output of `detect` (here for a BrdU pulse followed by an EdU pulse):
```shell
apptainer run DNAscent.sif forkSense -d detect.bam -o output.forkSense -t 4 --markAnalogues --markForks --markOrigins --markTerminations --order BrdU,EdU --hsmm
apptainer run DNAscent.sif seeBreaks -l leftForks_DNAscent_forkSense.bed -r rightForks_DNAscent_forkSense.bed -a EdU_DNAscent_forkSense.bed --manifest reads.tsv -o output.seeBreaks
apptainer run DNAscent.sif meIODy -l leftForks_DNAscent_forkSense.bed -r rightForks_DNAscent_forkSense.bed --origin origins_DNAscent_forkSense.bed --termination terminations_DNAscent_forkSense.bed --manifest reads.tsv --tPulse1 5 --tPulse2 10 -o output.IOD
```
Omit `--hsmm` on `forkSense` or pass `--legacy` on `seeBreaks` and `meIODy` to reproduce 4.2.1 behavior.

## Building from source
To build the container image from this checkout, run one of these from the top of the repository:
```shell
docker build -t dnascent .
apptainer build DNAscent.sif DNAscent.def
```
The Apptainer build needs no root on systems with fakeroot or user namespaces.

To build the binary directly, install [Rust](https://rustup.rs) and run `cargo build --release --locked` in `rust/`. No C libraries (`libclang`, HDF5, `htslib`) or CUDA toolkit are required. Keep the binary inside the checkout (or packaged beside `pore_models/` and `dnn_models/`), because DNAscent locates its models by walking up from the executable path.

The original C++ code remains in `src/` for reference.

## Citation
If you use DNAscent for your research, please cite the publication appropriate for the version you used:
- **v3 & v4:** Jones MJK,  Rai SK,  Pfuderer PL, Bonfim-Melo A, Pagan JK, Clarke PR, Totanes FIG, Merrick CJ, McClelland SE, Boemo MA. A high-resolution, nanopore-based artificial intelligence assay for DNA replication stress in human cancer cells. *Nature Communications* 2025. [[Journal Link](https://doi.org/10.1038/s41467-025-63168-w)]
- **v3:** Totanes FIG,  Gockel J,  Chapman SE, Bartfai R, Boemo MA, Merrick CJ. A genome-wide map of DNA replication at single-molecule resolution in the malaria parasite Plasmodium falciparum. *Nucleic Acids Research* 2023. [[Journal Link](https://doi.org/10.1093/nar/gkad093)]
- **v2:** Boemo, MA. DNAscent v2: Detecting replication forks in nanopore sequencing data with deep learning. *BMC Genomics* 2021. [[Journal Link](https://doi.org/10.1186/s12864-021-07736-6)]
- **v1:** Muller CA, Boemo MA, Spingardi P, Kessler BM, Kriaucionis S, Simpson JT, Nieduszynski CA. Capturing the dynamics of genome replication on individual ultra-long nanopore sequence reads. *Nature Methods* 2019. [[Journal Link](https://www.nature.com/articles/s41592-019-0394-y)]

## Questions and bugs
Report bugs in the Rust implementation or container image as [salk-airc/DNAscent issues](https://github.com/salk-airc/DNAscent/issues). For questions about the method or collaborations, contact Michael Boemo at the University of Cambridge ([boemogroup.org](https://www.boemogroup.org/)): mb915@cam.ac.uk.

## Legacy flow cells
DNAscent 4 and 5 require R10.4.1 POD5 data. Convert legacy `.fast5` files with `pod5 convert fast5`, or use DNAscent v3.1.2 for deprecated R9.4.1 flow cells.

## License
DNAscent is released under the [GNU General Public License v3.0](LICENSE).
