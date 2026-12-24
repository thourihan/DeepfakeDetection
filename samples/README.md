# Demo images

These four small images let you try the CLI, service, and UI without a dataset.
Labels record source provenance. The two `fake` inputs are fully synthesized
StyleGAN identities, not face swaps. Model predictions may disagree with these
labels; this folder is a functional demo, not a benchmark or training dataset.

| File | Source / credit | Commons rights designation |
| --- | --- | --- |
| [real/neil_armstrong.jpg](real/neil_armstrong.jpg) | [NASA, photographer uncredited](https://commons.wikimedia.org/wiki/File:Neil_Armstrong_pose.jpg) | PD-USGov-NASA |
| [real/eileen_collins.jpg](real/eileen_collins.jpg) | [NASA / Robert Markowitz](https://commons.wikimedia.org/wiki/File:Commander_Eileen_Collins_-_GPN-2000-001177.jpg) | PD-USGov-NASA |
| [fake/stylegan_man.jpg](fake/stylegan_man.jpg) | [StyleGAN, uploaded by Owlsmcgee](https://commons.wikimedia.org/wiki/File:Man_2.jpg) | PD-algorithm |
| [fake/stylegan_woman.jpg](fake/stylegan_woman.jpg) | [StyleGAN, uploaded by Owlsmcgee](https://commons.wikimedia.org/wiki/File:Woman_1.jpg) | PD-algorithm |

Commons lists the NASA photographs as public domain in the United States and
the generated faces under its public-domain algorithm designation. See each
source page for its rights information. Images are Wikimedia-provided 250-pixel
thumbnails, with no further edits. Sources, credits, labels, and download URLs
are also recorded in [manifest.json](manifest.json). These media designations
are separate from the repository's MIT code license.

From the repository root, after installing dependencies:

```bash
deepfake-detection predict --image samples/real/neil_armstrong.jpg --device cpu --download-weights
deepfake-detection predict --image samples/real/neil_armstrong.jpg samples/fake/stylegan_man.jpg --device cpu
```

The first command downloads the default EfficientFormerV2-S1 checkpoint if it is
missing, then writes JSON scores and a Grad-CAM comparison PNG to outputs/inference.

The studio screenshot in [the README](../README.md) shows the credited Neil Armstrong
sample and Grad-CAM outputs from the released image detectors.
