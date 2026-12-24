[![The 150 cameras on a Fibonacci sphere around the jet engine model, each showing the picture it takes](media/view-rig.gif)](https://majewski.studio/assets/work/gs-view-rig.mp4)

# From CAD to 3D Gaussian Splats

How much of a CAD model’s detail can I keep in a smaller set of splats? I rendered five objects from 150 angles each in Blender and trained 470 models from those images. Then I timed selected models on Apple Vision Pro.

[See this project on majewski.studio](https://majewski.studio/#p1)

`3D Gaussian Splatting` · `CAD` · `visionOS` · `Metal` · `Swift` · `Python` · `PyTorch` · `CUDA` · `Blender` · `Google Cloud` · `Experimental design` · `Reproducible research`

| My role | Setting | Scale | Public scope |
|---|---|---|---|
| I designed the experiment, trained and scored the models, built the visionOS measurement app and ran the headset tests | Technical University of Munich, 2026. I work with [Qing Cheng](https://cvg.cit.tum.de/members/cheq) at [Prof. Daniel Cremers’ Chair of Computer Vision and Artificial Intelligence](https://cvg.cit.tum.de/members/cremers) | Five CAD objects, 470 models, 203,520 image scores including repeat measurements, 195 measurement windows on one headset | [Camera rig and tests](code/view-rig), [GPU timing patch](https://github.com/scier/MetalSplatter/pull/73), method and selected results |

## In short

- **Image quality.** I wrote a NumPy renderer to compare each reconstruction with the original CAD renders. I evaluated both training views and views the model had never seen.
- **Model size.** In one offline comparison, the two training variants gave similar image quality on one object’s training views using base colour alone. One needed **75% fewer splats**. The size of the effect varied by object.
- **On the headset.** In a separate test on one Apple Vision Pro, I displayed eight copies at once and rendered base colour only. The smaller model held **100 Hz**. The other ran at **72 to 75 Hz**. I analysed the 90 Hz and 100 Hz display modes separately because median GPU time shifted by up to 55% between them.
- **What you can check.** Run the [camera rig tests](code/view-rig) to check the viewpoints or read the [changes I proposed to MetalSplatter](https://github.com/scier/MetalSplatter/pull/73) to see how I collected GPU timestamps.

**In numbers**

- **470** Gaussian splat models trained, 30,000 steps each. Every model is identified by its SHA-256 hash and audited against its configuration.
- **750** ground-truth images. I rendered five public CAD models from **150** directions each, spread evenly over a Fibonacci sphere, at **2048 × 2048** px in Blender Cycles.
- **203,520** per-view fidelity scores from my own CPU splat rasterizer. Each score is tied to a hashed model and a camera.
- **195** accepted 30-second measurement windows on the headset. They came from **75** block attempts in **7** stages, all on one locked build.
- **545,903** per-frame GPU timings read from Metal command buffers, plus the thermal state sampled at **4 Hz** in every window.
- **228** device analysis tables that one command regenerates byte for byte, with **277** automated tests behind them.
- **5** recompute commands that rebuild every reported number from the raw records. The offline one alone runs **374** checks, with **0** mismatches when run from the unpacked release archives.

## The question

A Gaussian splat is a small, soft patch of colour when projected onto the screen. A headset has to draw enough of them for both eyes to keep the object recognisable as you move around it. Each extra patch can cost time on the GPU.

I wanted to know whether a model that looks good in an offline comparison also fits within a frame on the headset. I varied one training choice, checked the reconstructions against known views of the CAD objects and then timed the models on the device.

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

<img width="440" src="media/hero.jpg" alt="Four of the five CAD models rendered in Blender">

*Four of the five CAD models I rendered in Blender Cycles.*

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

- The effect on image quality varied across objects and was also present on unseen views. A test on a single object would have missed that variation.
- A follow-up experiment of 98 trainings narrowed down where the effect comes from. I planned and hashed it before it started.

The full results and the exact training configurations remain private.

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

The camera rig, tests, timing patch and selected results are public. I keep the full training and analysis code, raw measurements, trained models and per-view scores private. I generated the training images from the public models credited below.

## Credits

The images on this page are renders of, or Gaussian splat models trained from, these models, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: mesh parts joined and each model centred. I also removed the rifle's stray placeholder cube.

- ["Gearbox (Propeller Turbine)"](https://sketchfab.com/3d-models/gearbox-propeller-turbine-9c5f775f4c4b447496c9846ce7638b4b) by [T-FLEX CAD ST](https://sketchfab.com/tflexcad)
- ["Industrial Plant"](https://sketchfab.com/3d-models/industrial-plant-ee3e0660c7d84699a07ea96fe88063e9) by [MEC CAD](https://sketchfab.com/mec_cad)
- ["Turbine | Turbofan Engine | Jet Engine"](https://sketchfab.com/3d-models/turbine-turbofan-engine-jet-engine-74c6aceed86b4a41aaad3b93afc3e262) by [blenderbirb](https://sketchfab.com/blenderbirb)
- ["m4 Carbine Rifle"](https://sketchfab.com/3d-models/m4-carbine-rifle-37cafb82ae144484a26e9ab71a0f8f0e) by [Pieter Ferreira](https://sketchfab.com/Badboy17Aiden)
- ["Scuderia Ferrari F1 SF23 2023"](https://sketchfab.com/3d-models/scuderia-ferrari-f1-sf23-2023-ecb0f812bc454331bbe721655b0780ec) by [Redgrund](https://sketchfab.com/redgrund). The Ferrari name and marks shown on the model belong to their owners and are not covered by the model's licence.

© 2026 Jakub Majewski. Text and screenshots: all rights reserved. The 3D models keep their own licences, listed above.
