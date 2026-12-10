# DNAscent
[![Documentation Status](https://readthedocs.org/projects/dnascent/badge/?version=latest)](https://dnascent.readthedocs.io/en/latest/?badge=latest)

DNAscent is software designed to detect the base analogues BrdU and EdU in single molecules of DNA sequenced on the Oxford Nanopore platform. In an experimental setup where BrdU and EdU are incorporated into nascent DNA by replication forks, this software can be used to answer questions that were traditionally answered by DNA fibre analysis. DNAscent can also be used as a replication stress assay by calling the genomic positions of fork stalls and determining the frequency of DNA breaks at replication forks.

DNAscent v4.2.1 supports sequencing data collected on Oxford Nanopore R10.4.1 flow cells. The Oxford Nanopore Flongle, MinION, GridION, and PromethION platforms are all supported.

DNAscent is under active development by the [Boemo Group](https://www.boemogroup.org/) based in the [Department of Pathology, University of Cambridge](https://www.path.cam.ac.uk/).

## Running DNAscent
DNAscent runs from a container image, so there is nothing to compile. The image holds the Rust implementation of DNAscent in `rust/`, which makes the same calls as DNAscent 4.2.1, and runs on x86_64 and ARM machines, including Apple silicon Macs.

Put the pod5 folder, `alignment.bam` and `reference.fasta` in one folder and run every command from it, since the container only sees that folder. Build the index once with `index`, then run `detect`.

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
apptainer run --nv DNAscent.sif detect -b alignment.bam -r reference.fasta -i index.dnascent -o detect.bam --GPU 0
```
On a Slurm cluster, run the `detect` line inside a job that requests a GPU.

### On Linux with Docker
For an NVIDIA GPU, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) first. Build the index:
```shell
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD":/data ghcr.io/salk-airc/dnascent:latest index -f pod5/ -o index.dnascent
```
Run detection on the GPU:
```shell
docker run --rm --gpus all -u "$(id -u):$(id -g)" -v "$PWD":/data ghcr.io/salk-airc/dnascent:latest detect -b alignment.bam -r reference.fasta -i index.dnascent -o detect.bam --GPU 0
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
podman run --rm --device /dev/dri -v "$PWD":/data ghcr.io/salk-airc/dnascent:latest detect -b alignment.bam -r reference.fasta -i index.dnascent -o detect.bam --GPU 0
```
Docker Desktop and OrbStack cannot pass the GPU into a container. With them, use the Docker lines above without `--gpus all` and `--GPU 0`, and the model runs on the CPU.

### What to expect
With a GPU, `detect` prints `Running the model on` followed by the GPU's name. If it cannot reach the GPU, it prints a warning and runs on the CPU, with the same results, only slower. `-t N` sets the number of CPU threads.

NVIDIA GPUs from the Maxwell generation onward run through CUDA, and the host needs only the NVIDIA driver. Other GPUs run through Vulkan. To force one path, set `DNASCENT_GPU_BACKEND=cuda` or `DNASCENT_GPU_BACKEND=wgpu`.

### Building the image
To build the image from this checkout, run one of these from the top of the repository:
```shell
docker build -t dnascent .
apptainer build DNAscent.sif DNAscent.def
```
The Apptainer build needs no root on systems with fakeroot or user namespaces. On a Mac, `cd rust && cargo build --release` builds a native binary that runs the model through Metal; keep it inside the checkout, since DNAscent finds its models in the folders above the binary.

## Building from Source
Clone the DNAscent repository with the recursive flag so that the dependencies are cloned as well.
```shell
git clone --recursive https://github.com/MBoemo/DNAscent.git
```
The DNAscent directory will appear in your current directory.  Switch to the latest tagged version and compile the software by running:
```shell
cd DNAscent
git checkout 4.2.1
make
```
This will put the DNAscent executable into the DNAscent/bin directory.  A typical compile time for DNAscent and its dependencies is 5 minutes.

## Documentation
Please see the [documentation](https://dnascent.readthedocs.io) for detailed usage instructions, descriptions of DNAscent's subprograms, and an example workflow.

## Citation
If you use DNAscent for your research, please cite the publication appropriate for the version you used:
- **v3 & v4:** Jones MJK,  Rai SK,  Pfuderer PL, Bonfim-Melo A, Pagan JK, Clarke PR, Totanes FIG, Merrick CJ, McClelland SE, Boemo MA. A high-resolution, nanopore-based artificial intelligence assay for DNA replication stress in human cancer cells. *Nature Communications* 2025. [[Journal Link](https://doi.org/10.1038/s41467-025-63168-w)]
- **v3:** Totanes FIG,  Gockel J,  Chapman SE, Bartfai R, Boemo MA, Merrick CJ. A genome-wide map of DNA replication at single-molecule resolution in the malaria parasite Plasmodium falciparum. *Nucleic Acids Research* 2023. [[Journal Link](https://doi.org/10.1093/nar/gkad093)]
- **v2:** Boemo, MA. DNAscent v2: Detecting replication forks in nanopore sequencing data with deep learning. *BMC Genomics* 2021. [[Journal Link](https://doi.org/10.1186/s12864-021-07736-6)]
- **v1:** Muller CA, Boemo MA, Spingardi P, Kessler BM, Kriaucionis S, Simpson JT, Nieduszynski CA. Capturing the dynamics of genome replication on individual ultra-long nanopore sequence reads. *Nature Methods* 2019. [[Journal Link](https://www.nature.com/articles/s41592-019-0394-y)]

## Questions and Bugs
Should any bugs arise or if you have basic usage questions, please raise a [GitHub issue](https://github.com/MBoemo/DNAscent/issues). For more detailed discussions or collaborations, please Email Michael Boemo at mb915@cam.ac.uk.

## Legacy Flow Cells
Users wishing to analyse data acquired on legacy R9.4.1 flow cells should roll back to DNAscent v3.1.2 as v4.0.1 and above are not back-compatible with R9.4.1 flow cells. As R9.4.1 flow cells have been deprecated by Oxford Nanopore,
previous versions of DNAscent designed for R9.4.1 flow cells (v3.1.2 and below) are no longer under active development.
