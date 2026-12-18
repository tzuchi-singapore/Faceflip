# FaceFlip

Face swap that runs entirely in your browser — nothing is uploaded. Personal, non-commercial use.

**Live:** https://tzuchi-singapore.github.io/Faceflip/

## Two engines
- **Classic (instant):** face-mesh warp of your photo onto each video face (MediaPipe Face Mesh + WebGL).
- **Real AI swap:** the same pipeline as [FaceFusion](https://github.com/facefusion/facefusion) — your photo → ArcFace identity → every video face is aligned and *regenerated* by HyperSwap / InSwapper (so blinks, speech and lighting stay real) → optional GPEN detail enhancer → soft mask paste-back. Runs with ONNX Runtime Web (WebGPU, CPU fallback). Models download once from Hugging Face (`facefusion/models-*`) and are cached in the browser.

## Licences
App code: MIT. The AI models are **not** covered by that: HyperSwap (ResearchRAIL), InSwapper, ArcFace and GPEN are non-commercial / research-only licences from their authors. Use only faces you have permission to use; exports carry an "AI face swap" label by default.
