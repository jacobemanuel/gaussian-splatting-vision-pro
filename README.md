![A gearbox, a jet engine, a Formula 1 car and a carbine rifle, four of the CAD models in the study, rendered in Blender Cycles](media/hero.jpg)

# Gaussian Splatting on Apple Vision Pro

A controlled study of one training choice in 3D Gaussian Splatting, from public CAD models to measurements on the headset. Each CAD model is rendered from 150 viewpoints spread evenly over a Fibonacci sphere, Gaussian splats are trained from those images, and the study measures how faithful the trained models are to the CAD original and what they cost to render.

[See this project on majewski.studio](https://majewski.studio/#p1)

`3D Gaussian Splatting` · `CAD` · `visionOS` · `Metal` · `Swift` · `Python` · `PyTorch` · `CUDA` · `Blender` · `Google Cloud` · `Experimental design` · `Reproducible research`

| My role | Setting | Scale | Public scope |
|---|---|---|---|
| End to end: study design, training and scoring pipeline, the visionOS measurement app, every session on the headset, statistics and the release | Research at the Technical University of Munich in 2026, together with [Qing Cheng](https://cvg.cit.tum.de/members/cheq) and supervised at [Prof. Daniel Cremers' Chair of Computer Vision and Artificial Intelligence](https://cvg.cit.tum.de/members/cremers). The headset and NVIDIA L4 GPUs on Google Cloud | 470 trained splat models, 203,520 per-view scores, 195 measurement windows on the headset, a 6.4 GB release of 3,553 files | Question, method, engineering and evidence standards, and the view rig as tested code. Results, the rest of the code and data are not public |

## In short

- **The problem.** Training choices in 3D Gaussian Splatting mostly get judged by one benchmark number on a desktop GPU. On a standalone headset a model also has to be cheap enough to draw for both eyes at 90 to 100 Hz, within the thermal limits of a headset.
- **What I did.** I isolated one training choice and followed it from public CAD models to the headset: renders from 150 viewpoints on a Fibonacci sphere around each model, 470 trained models scored on the views they were trained on and on views they never saw, and a native visionOS app that measures what each model costs on the device.
- **The result.** The choice changes both how faithful the model is, on unseen views too, and what it costs the headset to draw it. How much depends strongly on the object. On one Apple Vision Pro, drawing base colour only, the variant of the choice that reached the same quality with a quarter of the splats held 100 Hz with eight copies on screen, where the other variant fell to 72 to 75 Hz. On the device the display mode turned out to be part of the measurement. Under the same conditions the 90 and 100 Hz modes moved the median GPU time by up to 55%, so the two are never pooled.
- **The evidence.** Five recompute commands rebuild every reported number from the raw records, and the offline one runs 374 checks with 0 mismatches. The method and the engineering are on this page, and the timing patch is [an open pull request to MetalSplatter](https://github.com/scier/MetalSplatter/pull/73). The full results, the rest of the code and the data stay private for now.

**In numbers**

- **470** Gaussian splat models trained, 30,000 steps each. Every model is identified by its SHA-256 hash and audited against its configuration.
- **750** ground-truth images. I rendered five public CAD models from **150** directions each, spread evenly over a Fibonacci sphere, at **2048 × 2048** px in Blender Cycles.
- **203,520** per-view fidelity scores from my own CPU splat rasterizer. Each score is tied to a hashed model and a camera.
- **195** accepted 30-second measurement windows on the headset. They came from **75** block attempts in **7** stages, all on one locked build.
- **545,903** per-frame GPU timings read from Metal command buffers, plus the thermal state sampled at **4 Hz** in every window.
- **228** device analysis tables that one command regenerates byte for byte, with **277** automated tests behind them.
- **5** recompute commands that rebuild every reported number from the raw records. The offline one alone runs **374** checks, with **0** mismatches when run from the unpacked release archives.

## The question

3D Gaussian Splatting turns a set of images into a cloud of soft, coloured ellipsoids that render in real time. A desktop GPU has no trouble with that. The headset has to render every frame for both eyes and keep pace with a display running at 90 to 100 Hz. It also has to stay inside the thermal limits of a headset and hold up while the user walks around the object.

Splat pipelines make a lot of design choices during training and most of them get judged by one number on a benchmark. I isolated one of those choices and followed it to the device. The study asks how faithful the model is, on the views it was trained on and on views it never saw, and what it costs the headset to draw it. That takes a controlled experiment offline and a measurement app on the headset.

## From CAD model to splat to score

```mermaid
flowchart LR
    M["Public CAD models<br/>CC BY 4.0"] --> R["Reference renders<br/>Blender Cycles<br/>150 views on a<br/>Fibonacci sphere, 2048 px"]
    R --> T["3DGS training<br/>patched OpenSplat<br/>NVIDIA L4, Google Cloud"]
    T --> S["Scoring<br/>object-masked LPIPS<br/>training and unseen views"]
    T --> P["Packages<br/>PLY, content-hashed"]
    P --> V["visionOS app<br/>MetalSplatter, patched"]
    V --> I["On-device record<br/>GPU duty, cadence,<br/>thermal state"]
    S --> A["Analysis<br/>plan hashed first"]
    I --> A
```

[![The 150 cameras on a Fibonacci sphere around the jet engine model, each showing the picture it takes](media/view-rig.gif)](https://majewski.studio/assets/work/gs-view-rig.mp4)

*The view rig around one of the CAD models: 150 cameras on a Fibonacci sphere, each with the picture it takes.*

- **Ground truth I control.** Five detailed public CAD models. They go from a gearbox with a cutaway housing and a turbofan engine to a Formula 1 car and an industrial plant with 13,129 mesh parts and 2.56 million triangles. Each is rendered from 150 directions spread evenly over a Fibonacci sphere, with one Blender Cycles rig. There's no capture noise and no pose estimation. So every difference I measure comes from the splats.
- **A controlled comparison.** In the main study both sides of every comparison start from the same bytes and share cameras, seeds and schedule. The only difference between them is the choice I studied. Several model sizes and three training seeds on every object, in two experiments. In one of them each model gets scored on the 150 views it was trained on. The other trains on 120 views and scores just the 30 it never saw.
- **Training at scale.** One patched OpenSplat binary trains every model for 30,000 steps on NVIDIA L4 GPUs on Google Cloud. The binary is identified by its SHA-256. Every model gets audited against its configuration. The largest follow-up ran under a cost guard, and a watchdog on a second machine was ready to stop the VM.
- **Scoring that looks at the object.** Depending on the object it fills a median of 7 to 13% of each image, and as little as 2.5%. So a whole-image score would mostly grade empty background. Fidelity is object-masked LPIPS, view by view. The scores come from my own EWA splat rasterizer in NumPy, independent of the trainer's CUDA code. Confidence intervals use a hierarchical bootstrap with 10,000 resamples. And I fixed the smallest effect worth reporting before any result existed.

*Status: complete. Training and scoring are done for both experiments and so are the audits.*

## On the headset

| Eight plants | Five gearboxes |
|---|---|
| ![Eight Gaussian splat models of an industrial plant on the headset](media/headset-plant-8-copies.jpg) | ![Five Gaussian splat models of a gearbox on the headset](media/headset-gearbox-5-copies.jpg) |
| **Three gearboxes** | **The jet engine, close up** |
| ![Three copies of a Gaussian splat model of a gearbox on the headset, in passthrough](media/headset-gearbox-3-copies.jpg) | ![A Gaussian splat model of a jet engine on the headset, in passthrough](media/headset-jet-engine.jpg) |

*Screenshots from the headset in passthrough.*

Frame rate alone isn't enough on a headset, so I built a native visionOS measurement app. It renders with the open-source [MetalSplatter](https://github.com/scier/MetalSplatter), using [Markus Lanxinger's fork](https://github.com/lanxinger/MetalSplatter). Both are MIT licensed. I patched the renderer to draw several models in one frame and to time every render pass on the GPU, and offered the timing patch upstream as [pull request #73](https://github.com/scier/MetalSplatter/pull/73). The measurement protocol in the app:

- **GPU duty per window**: the union of the command buffers' busy intervals (from their own GPU timestamps) as a share of the window. It's recorded with the achieved frame cadence and the thermal state.
- **A load ladder** of 1, 3, 5 and 8 copies of a model because one copy doesn't stress the chip.
- **Rested blocks:** a heavy block only starts after a 900 s rest. A sitting ends after 45 minutes on the head.
- **Sustained runs** that stop at the first non-nominal thermal sample or after 1,200 s. The time until the stop is the measurement.
- **A saturation rule** fixed before the data. Any window that hits the GPU ceiling gets flagged and kept out of the averages.
- **The plan inside the binary:** the hashes of the pre-registration and the capture plan are compiled into the app. They also get written into every window record.

*Status: complete, and one command regenerates all 228 device tables byte for byte.*

## What I learned on the headset

- **The display mode is part of the measurement.** Two early sessions with the same conditions ran at 90 Hz and at 100 Hz. The median GPU time per condition moved by −6% to +55%. It only showed up when I compared two exports of identical conditions. From then on I never pooled windows across modes.
- **Lighting doesn't control the mode.** The protocol could have fixed the refresh mode if the room's lighting controlled it. I tested that with a palindromic lamp sequence (on, on, off, off, off, off, on, on, so a linear drift over time cancels out) in three repetitions. I wrote down the pass criterion an hour before the first window. The mode wasn't controllable so it stays a recorded factor. The lighting is standardised anyway.
- **A watchdog bug, modelled and fixed without a new build.** Mid-campaign, visionOS killed the app five times. Crash reports showed the main thread decoding the growing on-device checkpoints. I calibrated the scan time against checkpoint size (0.79 s plus 0.099 s per MB, with the 10 s watchdog limit at about 80 to 90 MB) and finished on the same build. I exported each completed stage and checked its hash. Then I archived the copy and replaced the on-device file with a stub. No accepted window was lost or repeated.
- **Failures stay in the record.** 75 block attempts produced the 195 windows. 18 of them ended at the gates with no window. The study reports every one, including the stalls whose cause was never proven.

## Findings, in broad strokes

- The choice I studied changes both how faithful the model is, on unseen views too, and what it costs the headset to draw it. How much depends strongly on the object. With a single benchmark object the conclusion would depend on which object was picked.
- A follow-up experiment of 98 trainings narrowed down where the effect comes from. I planned and hashed it before it started.

Detailed results are not public.

## Guarding against wrong results

With hundreds of models it's easy to produce wrong results. Most of the work went into preventing that:

- **Plans before data.** I wrote down and hashed the main analysis, the device protocol and the follow-up before their data existed. The device study was pre-registered. Its ten amendments and every deviation are dated and kept in the record.
- **Audits on every trained model** that check each training did what its configuration said.
- **A failed run, disclosed.** I scored the first complete run under an earlier training recipe before I'd looked at its renders. On screen it was unusable. I voided it, repaired the recipe and re-qualified it. The episode stays in the record.
- **Blind visual reads** of renders. The key stayed sealed until the reads were recorded.
- **Quality checks before outcomes.** Every device stage passed its data-quality checks while the cost values were hidden.
- **Unblinding by reproduction.** Before anyone read a cost table, an independent rerun of the analysis had to reproduce every output hash.
- **Conventions stress-tested.** I re-ran pixel sampling, background compositing and five interval constructions to see which conclusions survive.

## My contribution

I ran the project end to end: the research question and study design, the rendering and training pipeline on cloud GPUs, the scoring code and statistics, and the native visionOS measurement app. I also did every session on the headset and put together the release that rebuilds every number.

## What it covers

For engineering the study is a complete path from a 3D asset to measurements on a standalone headset. That covers training infrastructure, a renderer on Metal, on-device instrumentation and a release someone else can rerun. As research it's a controlled experiment with pre-registered analyses, blind reads, disclosed failures and every number traceable to a file.

## Stack

| Offline | On device | Analysis and release |
|---|---|---|
| Blender Cycles, OpenSplat (patched, CUDA, LibTorch), PyTorch, LPIPS, a NumPy EWA splat rasterizer, NVIDIA L4 GPUs on Google Cloud, job queues with model checks | Swift, SwiftUI, Metal, RealityKit, visionOS | Python (NumPy, SciPy), hierarchical and crossed bootstraps, variance-component checks, SHA-256 manifests |

## Also public

The timing patch from the measurement app is offered upstream as [MetalSplatter pull request #73](https://github.com/scier/MetalSplatter/pull/73).

## Code sample

The view rig is in [`code/view-rig`](code/view-rig): the 150 directions on a Fibonacci sphere, a camera on each one looking at the model's centre, and the poses in the Y-up world the trainer reads. It gives the same camera poses as the study's render script, and its 12 tests run on every change:

[![view-rig tests](https://github.com/jacobemanuel/gaussian-splatting-vision-pro/actions/workflows/view-rig.yml/badge.svg)](https://github.com/jacobemanuel/gaussian-splatting-vision-pro/actions/workflows/view-rig.yml)

## Scope

This page is a portfolio case study of the question, the method and the engineering. Apart from the view rig, the results, the code, the trained models and the per-view records are not published here. I generated all of the data myself, from public models.

## Credits

The images on this page are renders of, or Gaussian splat models trained from, these models, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: mesh parts joined and each model centred. I also removed the rifle's stray placeholder cube.

- ["Gearbox (Propeller Turbine)"](https://sketchfab.com/3d-models/gearbox-propeller-turbine-9c5f775f4c4b447496c9846ce7638b4b) by [T-FLEX CAD ST](https://sketchfab.com/tflexcad)
- ["Industrial Plant"](https://sketchfab.com/3d-models/industrial-plant-ee3e0660c7d84699a07ea96fe88063e9) by [MEC CAD](https://sketchfab.com/mec_cad)
- ["Turbine | Turbofan Engine | Jet Engine"](https://sketchfab.com/3d-models/turbine-turbofan-engine-jet-engine-74c6aceed86b4a41aaad3b93afc3e262) by [blenderbirb](https://sketchfab.com/blenderbirb)
- ["m4 Carbine Rifle"](https://sketchfab.com/3d-models/m4-carbine-rifle-37cafb82ae144484a26e9ab71a0f8f0e) by [Pieter Ferreira](https://sketchfab.com/Badboy17Aiden)
- ["Scuderia Ferrari F1 SF23 2023"](https://sketchfab.com/3d-models/scuderia-ferrari-f1-sf23-2023-ecb0f812bc454331bbe721655b0780ec) by [Redgrund](https://sketchfab.com/redgrund). The Ferrari name and marks shown on the model belong to their owners and are not covered by the model's licence.

© 2026 Jakub Majewski. Text and screenshots: all rights reserved. The 3D models keep their own licences, listed above.
