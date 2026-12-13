<p align="center">
  <a href="https://github.com/ChrisColeTech/giga-strata"><img src="docs/images/readme/banner.png" alt="Giga Strata" width="100%"></a>
</p>

<p align="center">Giga Strata is a desktop app for running local AI models with llama.cpp, or MLX on Apple silicon, including models too big for your GPU, which it spreads across GPU memory, system RAM and SSD.</p>

<p align="center">
  <a href="https://github.com/ChrisColeTech/giga-strata/releases/latest"><img src="https://img.shields.io/badge/Download-latest-4fc1a8" alt="Download"></a>
  <a href="https://github.com/ChrisColeTech/giga-strata/actions/workflows/release.yml"><img src="https://github.com/ChrisColeTech/giga-strata/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <img src="https://img.shields.io/badge/Windows-10%20%2F%2011-4fc1a8" alt="Windows 10 / 11">
  <img src="https://img.shields.io/badge/macOS-14%2B%20Apple%20silicon-4fc1a8" alt="macOS 14+ on Apple silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-4fc1a8" alt="Linux x86-64">
</p>

<p align="center">
  <a href="#install">Install</a> •
  <a href="#getting-started">Getting started</a> •
  <a href="#build-from-source">Build from source</a> •
  <a href="#credits">Credits</a>
</p>

<p align="center">
  <img src="docs/images/readme/hero.gif" alt="Giga Strata setting Qwen4-35B-A3B to a one-million-token context, serving it on two GPUs and generating at 180 tokens per second" width="100%">
</p>

> [!IMPORTANT]
> No models are included. Bring your own GGUF files (split sets, MTP drafts and vision projectors are found next to
> them) or, on a Mac, MLX model folders.

## Key features

- **Plans the memory for you.** Reads each model's GGUF header and splits it across your GPUs, system RAM and SSD,
  budgeting the KV cache, compute buffers, MTP drafts and vision projectors.
- **Live re-planning.** Change the context, the GPUs or any parameter and the memory split updates before
  anything loads.
- **Per-expert placement.** Record which experts a model routes to, then keep the busiest ones in VRAM.
- **Serves an OpenAI-compatible API** with a bundled `llama-server`, with speed, VRAM and the server log in view.
- **MLX models on the Mac.** MLX model folders are listed next to GGUF files and served by the bundled MLX engine
  (`mlx-vlm`), text and vision; any client model name works.

## Install

Each download includes everything the app needs, including the server it runs. There is nothing else to install.

| OS | Download | Then |
|---|---|---|
| **Windows&nbsp;10&nbsp;/&nbsp;11** | [x64&nbsp;(.zip)](https://github.com/ChrisColeTech/giga-strata/releases/latest) | Unzip anywhere and run `giga-strata.exe` |
| **macOS&nbsp;14+** | [Apple&nbsp;silicon&nbsp;(.zip)](https://github.com/ChrisColeTech/giga-strata/releases/latest) | Unzip, move **Giga Strata** to Applications; the first time, right-click it and choose **Open** |
| **Linux** | [x86-64&nbsp;(.AppImage, .tar.gz)](https://github.com/ChrisColeTech/giga-strata/releases/latest) | `chmod +x` the AppImage and run it, or unpack the tarball and run `./AppRun` |

- **Windows and Linux:** one or more NVIDIA GPUs with a driver that supports CUDA 13 (the bundled server is built for
  RTX 30, 40 and 50 series on Linux, RTX 50 on Windows), and enough RAM or SSD space for the part of the model that
  does not fit in VRAM. Linux needs glibc 2.35 or newer (Ubuntu 22.04, Fedora, current distributions).
- **macOS:** an Apple silicon Mac (M1 or later). Models are served from unified memory with Metal (GGUF) or MLX.

## Getting started

1. **File > Model folders…** and add the folders that hold your GGUF files.
2. Open a model's **Model config** (the gear on its row), set the context and GPUs and watch the memory plan.
   **Save**.
3. Press **Serve**.
4. Point any OpenAI-compatible client at the URL on the **Serving** screen.

Each model keeps its own parameters. Every run's server log is saved: in `logs\` next to the app on Windows,
`~/Library/Logs/giga-strata` on macOS and `~/.local/state/giga-strata/logs` on Linux.

## Build from source

**Windows**, with Visual Studio 2022 (C++ workload) and Python 3.12:

```bat
git clone https://github.com/ChrisColeTech/giga-strata
cd giga-strata
scripts\setup.bat
scripts\build.bat release
start.cmd
```

`setup.bat` installs Qt 6.8.3 once; `build.bat` builds, deploys Qt and packages the server into
`build\release\bin`. `scripts\run-tests.bat` runs the unit and golden parity tests.

**macOS** (Apple silicon, Xcode command line tools, Homebrew) and **Linux** (the packages in
[docs/07](docs/07-LINUX_PORT_PLAN.md) section 3, plus the CUDA 13 toolkit for the server):

```sh
git clone https://github.com/ChrisColeTech/giga-strata
cd giga-strata
python3 -m venv .venv && .venv/bin/pip install cmake ninja   # or: brew install cmake ninja
scripts/setup.sh                 # Qt 6.8.3, once
scripts/fetch-server-source.sh   # the llama.cpp fork at the server pin
scripts/build-server.sh          # Metal on macOS, CUDA on Linux
scripts/build.sh release         # macOS: a signed, self-contained Giga Strata.app with the MLX engine
./start.sh
```

`scripts/run-tests.sh release` runs the tests; on Linux `scripts/package-linux.sh` makes the AppImage and tarball.

Every platform ships the same server: a llama.cpp fork with the planner's extra flags (`--moe-hot`), pinned in
`scripts/server-release.txt`. Without it, point **File > Settings > Server** at any `llama-server`. Toolchain,
scripts and design: [docs](docs/).

## Credits

Serving is [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` (MIT) and, on macOS,
[MLX](https://github.com/ml-explore/mlx) with [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) (MIT) on
[Python](https://www.python.org/) (PSF) and Hugging Face [transformers](https://github.com/huggingface/transformers)
(Apache 2.0). The interface is
[Qt](https://www.qt.io/) 6 (LGPL v3), with [Lucide](https://lucide.dev/) icons (ISC) and
[VS Code codicons](https://github.com/microsoft/vscode-codicons) (CC BY 4.0).
