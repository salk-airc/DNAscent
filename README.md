# DNAscent
[![Documentation Status](https://readthedocs.org/projects/dnascent/badge/?version=latest)](https://dnascent.readthedocs.io/en/latest/?badge=latest)

DNAscent detects the base analogues BrdU and EdU in single DNA molecules sequenced on Oxford Nanopore R10.4.1 flow cells.

When BrdU and EdU are pulsed into cells, replication forks build them into nascent DNA. DNAscent finds those analogue tracks on each read, so you can map replication forks, origins and stalled forks across the genome, which used to take DNA fibre analysis. It also works as a replication stress assay by measuring DNA breaks at replication forks. Data from Flongle, MinION, GridION and PromethION are all supported.

This repository is the Salk AIRC fork of [MBoemo/DNAscent](https://github.com/MBoemo/DNAscent). It ships a Rust implementation of DNAscent 4.2.1 in a container image. It runs strict FP32 inference matching the C++ CPU reference within 1e-5 (the C++ GPU build on Ampere and newer NVIDIA GPUs uses TensorFlow TF32, which drifts by up to ~0.019) and supports NVIDIA, AMD, Intel and Apple GPUs. In our tests on an NVIDIA A40, `detect` ran about 4.5 times faster than the C++ release on the same GPU (when C++ cuDNN autotuning stalls are disabled).

## How it works
Start from your POD5 files and a bam file that Dorado aligned to your reference genome. Then run:

| Step | What it does |
|---|---|
| `index` | Maps each read ID to its POD5 file. Takes seconds. |
| `detect` | Gives the probability of BrdU and EdU at every thymidine on every read, and writes a modbam file. Use a GPU for this step. |
| `forkSense` | Finds analogue tracks, replication forks, origins and termination sites, and writes bed files you can load into IGV. |
| `seeBreaks` | Tests whether DNA breaks more often than expected at replication forks. |
| `meIODy` | Estimates the typical distance between fired replication origins. |

The [documentation](https://dnascent.readthedocs.io) describes every option and walks through a [full workflow](https://dnascent.readthedocs.io/en/latest/workflows.html).

## Quick start
You don't need to compile anything: DNAscent runs from the container image `ghcr.io/salk-airc/dnascent`. Put the POD5 folder, `alignment.bam` and `reference.fasta` in one folder and run every command from that folder, since the container only sees the folder you run it from.

### On a cluster with Apptainer (NVIDIA, AMD or Intel GPU)
Download the image once:
```shell
apptainer pull DNAscent.sif docker://ghcr.io/salk-airc/dnascent:latest
```
Build the index:
```shell
apptainer run DNAscent.sif index -f pod5/ -o index.dnascent
```
Run detection on the GPU:
```shell
apptainer run --nv DNAscent.sif detect -b alignment.bam -r reference.fasta -i index.dnascent -o detect.bam --GPU 0 -t $(nproc)
```
On a Slurm cluster, run the `detect` line inside a job that requests a GPU.

### On Linux with Docker
For an NVIDIA GPU, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) first. Build the index:
```shell
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD":/data ghcr.io/salk-airc/dnascent:latest index -f pod5/ -o index.dnascent
```
Run detection on the GPU:
```shell
docker run --rm --gpus all -u "$(id -u):$(id -g)" -v "$PWD":/data ghcr.io/salk-airc/dnascent:latest detect -b alignment.bam -r reference.fasta -i index.dnascent -o detect.bam --GPU 0 -t $(nproc)
```
For an AMD or Intel GPU, replace `--gpus all` with `--device /dev/dri --group-add "$(getent group render | cut -d: -f3)"`.

### On a Mac
Podman can give the container the Apple GPU (Apple silicon, macOS 14 or later). Set it up once:
```shell
brew install podman
brew tap slp/krunkit && brew install krunkit
CONTAINERS_MACHINE_PROVIDER=libkrun podman machine init --cpus 8 --memory 16384
```
Start Podman's VM after setup and after each restart of the Mac:
```shell
podman machine start
```
Build the index:
```shell
podman run --rm -v "$PWD":/data ghcr.io/salk-airc/dnascent:latest index -f pod5/ -o index.dnascent
```
Run detection on the GPU:
```shell
podman run --rm --device /dev/dri -v "$PWD":/data ghcr.io/salk-airc/dnascent:latest detect -b alignment.bam -r reference.fasta -i index.dnascent -o detect.bam --GPU 0 -t $(sysctl -n hw.ncpu)
```
Docker Desktop and OrbStack cannot pass the GPU into a container. With them, use the Docker lines above without `--gpus all` and `--GPU 0`, and the model runs on the CPU.

### What to expect
With a GPU, `detect` prints `Running the model on` followed by the GPU's name. If it can't reach the GPU, it prints a warning and runs on the CPU instead. The results are the same, only slower. `-t N` sets the number of CPU threads. CPU threads prepare each read before the GPU scores it, so with few threads the GPU sits idle. On an NVIDIA A40, 8 threads kept the GPU 52% busy and 16 threads kept it 82% busy. From 24 threads up the GPU stayed about 88% busy and `detect` got no faster (about 280 reads per second), so about 24 threads per GPU is enough. To use more than one GPU, list them with commas, for example `--GPU 0,1`. On two A40s with 48 threads, `detect` scored 487 reads per second, against 283 on one. The default is 1 thread, and `detect` prints a warning if you use `--GPU` with it.

NVIDIA GPUs from the Maxwell generation onward run through CUDA, and the host needs only the NVIDIA driver. Other GPUs run through Vulkan. To force one path, set `DNASCENT_GPU_BACKEND=cuda` or `DNASCENT_GPU_BACKEND=wgpu`.

### Next steps
Run `forkSense` on the output of `detect`, here for a BrdU pulse followed by an EdU pulse:
```shell
apptainer run DNAscent.sif forkSense -d detect.bam -o output.forkSense -t 4 --markAnalogues --markForks --order BrdU,EdU
```
With Docker or Podman, use the same arguments after the image name, as in the `index` line. See the documentation for [forkSense](https://dnascent.readthedocs.io/en/latest/forkSense.html) and [seeBreaks](https://dnascent.readthedocs.io/en/latest/seeBreaks.html).

## Building from source
To build the container image from this checkout, run one of these from the top of the repository:
```shell
docker build -t dnascent .
apptainer build DNAscent.sif DNAscent.def
```
The Apptainer build needs no root on systems with fakeroot or user namespaces.

To build the binary itself, install [Rust](https://rustup.rs) and run `cargo build --release` in `rust/`. Keep the binary inside the checkout, because DNAscent finds its models in the folders above it. On Linux the build also needs libclang; the `Dockerfile` shows every step. On a Mac, the native binary runs the model on the Apple GPU through Metal.

The original C++ code is in `src/` and builds with `make`; the [installation guide](https://dnascent.readthedocs.io/en/latest/installation.html) covers it.

## Citation
If you use DNAscent for your research, please cite the publication appropriate for the version you used:
- **v3 & v4:** Jones MJK,  Rai SK,  Pfuderer PL, Bonfim-Melo A, Pagan JK, Clarke PR, Totanes FIG, Merrick CJ, McClelland SE, Boemo MA. A high-resolution, nanopore-based artificial intelligence assay for DNA replication stress in human cancer cells. *Nature Communications* 2025. [[Journal Link](https://doi.org/10.1038/s41467-025-63168-w)]
- **v3:** Totanes FIG,  Gockel J,  Chapman SE, Bartfai R, Boemo MA, Merrick CJ. A genome-wide map of DNA replication at single-molecule resolution in the malaria parasite Plasmodium falciparum. *Nucleic Acids Research* 2023. [[Journal Link](https://doi.org/10.1093/nar/gkad093)]
- **v2:** Boemo, MA. DNAscent v2: Detecting replication forks in nanopore sequencing data with deep learning. *BMC Genomics* 2021. [[Journal Link](https://doi.org/10.1186/s12864-021-07736-6)]
- **v1:** Muller CA, Boemo MA, Spingardi P, Kessler BM, Kriaucionis S, Simpson JT, Nieduszynski CA. Capturing the dynamics of genome replication on individual ultra-long nanopore sequence reads. *Nature Methods* 2019. [[Journal Link](https://www.nature.com/articles/s41592-019-0394-y)]

## Questions and bugs
Report bugs in the Rust implementation or the container image as [salk-airc/DNAscent issues](https://github.com/salk-airc/DNAscent/issues). For questions about the method, or for collaborations, contact Michael Boemo, whose [group](https://www.boemogroup.org/) at the Department of Pathology, University of Cambridge develops DNAscent: mb915@cam.ac.uk.

## Legacy flow cells
DNAscent 4 does not support the deprecated R9.4.1 flow cells. For R9.4.1 data, use DNAscent v3.1.2, which is no longer developed.

## License
DNAscent is released under the [GNU General Public License v3.0](LICENSE).
