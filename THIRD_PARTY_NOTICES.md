# Third-party notices

The MIT License in `LICENSE` covers only the original code and documentation in this
repository. The files listed below are third-party material, or are derived from it. They
stay under their own terms, which the MIT License does not replace. Some of them are
non-commercial or ShareAlike; those limits apply to those files.

## 1. COCO photographs and files derived from them

Source: COCO 2017 validation images, https://cocodataset.org. The COCO terms of use state:
"The COCO Consortium does not own the copyright of the images. Use of the images must abide
by the Flickr Terms of Use." The license of each photo below is the one recorded for it in
the COCO 2017 annotation files (`license` field). The `.jpg` files are unmodified.
Changes: `cat_336.png` and `gate2_cat.png` are the same photo resized to 336x336. The
`results/phase1_viz/*_mask.png` files show the photo with an attention heat map and
keep-mask overlays. Each derived file is under the same license as its photo.

| Files | COCO id | Photo | Author | License |
|---|---|---|---|---|
| `assets/coco_val2017_000000039769.jpg`, `assets/phase1/cat_336.png`, `assets/phase1/gate2/gate2_cat.png`, `results/phase1_viz/cat_336_mask.png` | 39769 | "Cats and remote controllers", https://www.flickr.com/photos/st3f4n/210383891/ | DocChewbacca | CC BY-SA 2.0, https://creativecommons.org/licenses/by-sa/2.0/ |
| `assets/phase1/coco_000000000139.jpg`, `results/phase1_viz/coco_000000000139_mask.png` | 139 | http://farm9.staticflickr.com/8035/8024364858_9c41dc1666_z.jpg (Flickr page no longer public) | not available | CC BY-NC 2.0 (non-commercial), https://creativecommons.org/licenses/by-nc/2.0/ |
| `assets/phase1/coco_000000000285.jpg`, `results/phase1_viz/coco_000000000285_mask.png` | 285 | "Brown Bear II", https://www.flickr.com/photos/derek-john-lee/9138147604/ | Derek Lee | CC BY 2.0 as recorded by COCO, https://creativecommons.org/licenses/by/2.0/ |
| `assets/phase1/coco_000000000724.jpg`, `results/phase1_viz/coco_000000000724_mask.png` | 724 | "Stop and think for a moment.", https://www.flickr.com/photos/anonymonk/3383381911/ | anonymonk | CC BY-NC-SA 2.0 (non-commercial), https://creativecommons.org/licenses/by-nc-sa/2.0/ |
| `assets/phase1/coco_000000000785.jpg`, `results/phase1_viz/coco_000000000785_mask.png` | 785 | "Han", https://www.flickr.com/photos/nickwebb/6795644157/ | Nick Webb | CC BY 2.0, https://creativecommons.org/licenses/by/2.0/ |
| `assets/phase1/coco_000000000872.jpg`, `results/phase1_viz/coco_000000000872_mask.png` | 872 | http://farm9.staticflickr.com/8447/7805810128_605424213d_z.jpg (Flickr page removed) | not available | CC BY 2.0, https://creativecommons.org/licenses/by/2.0/ |
| `assets/phase1/coco_000000001000.jpg`, `results/phase1_viz/coco_000000001000_mask.png` | 1000 | "летние теннисные сборы", https://www.flickr.com/photos/impuls-f/4906536419/ | Oleg Klementiev | CC BY 2.0, https://creativecommons.org/licenses/by/2.0/ |

## 2. TextVQA images (from Open Images) and files derived from them

Source: TextVQA v0.5.1 validation set (https://textvqa.org), whose images come from Open
Images (https://storage.googleapis.com/openimages/web/index.html). Open Images states: "The
images are listed as having a CC BY 2.0 license", and adds that it makes no representations
about each image's license. Changes: the PNGs are the dataset images re-encoded as PNG.
The `gate2_textvqa_*` files are resized or cropped to 336x336. The `*_mask.png` files add
attention overlays.

| Files | Open Images id | Photo | Author | License |
|---|---|---|---|---|
| `assets/phase1/textvqa/textvqa_000.png`, `assets/phase1/gate2/gate2_textvqa_000.png`, `assets/phase1/gate2/gate2_textvqa_000_crop.png`, `results/phase1_viz/textvqa_000_mask.png` | 003a8ae2ef43b901 | "Dakota", https://www.flickr.com/photos/mrmonochrome/5566811/ | Monochrome | CC BY 2.0, https://creativecommons.org/licenses/by/2.0/ |
| `assets/phase1/textvqa/textvqa_001.png`, `assets/phase1/gate2/gate2_textvqa_001.png`, `results/phase1_viz/textvqa_001_mask.png` | b9dc400eb20bad64 | "DrupalCon Copenhagen", https://www.flickr.com/photos/hagengraf/4920614800/ | Christine + Hagen Graf | CC BY 2.0 as listed by Open Images, https://creativecommons.org/licenses/by/2.0/ |
| `assets/phase1/textvqa/textvqa_002.png`, `assets/phase1/gate2/gate2_textvqa_002.png`, `results/phase1_viz/textvqa_002_mask.png` | 2b538a43dd933fc1 | "Self righteous", https://www.flickr.com/photos/dylan20/5721283932/ | Dylan Tweney | CC BY 2.0, https://creativecommons.org/licenses/by/2.0/ |

## 3. TextVQA questions, answers and OCR tokens

Files: `assets/phase1/textvqa1000_manifest.jsonl`, `assets/phase1/textvqa200_manifest.jsonl`,
and the question text repeated in `results/**/*textvqa*.preds.jsonl`.
Source: TextVQA v0.5.1 validation annotations, https://textvqa.org, licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Singh et al., "Towards VQA Models That Can
Read", CVPR 2019. We obtained the data from the Hugging Face mirror `lmms-lab/textvqa`, which
now resolves to `lmms-lab-encoder/textvqa` and declares no license of its own.
Changes: we kept only the first 1,000 validation samples and the fields `question`,
`answers` and `ocr_tokens`, and reformatted them to JSONL. The prediction files add model
outputs and scores.

## 4. POPE questions

Files: `assets/phase1/pope300_manifest.jsonl`, `assets/phase1/pope3043_unique_manifest.jsonl`,
and the question and gold-answer text repeated in `results/**/*pope*.preds.jsonl`.
Source: POPE, https://github.com/RUCAIBox/POPE (Li et al., "Evaluating Object Hallucination
in Large Vision-Language Models", arXiv:2305.10355). We obtained it from the Hugging Face mirror
`lmms-lab/POPE`, which now resolves to `lmms-lab-encoder/POPE` and declares no license of its
own. Changes: we selected a subset, removed duplicates and reformatted to JSONL. The files
name COCO val2014 images but contain no images. POPE's questions are built from COCO
annotations (COCO Consortium, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).

POPE is distributed under the MIT License:

    MIT License

    Copyright (c) 2024 Yifan Li

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## 5. llama.cpp

The files in `patches/` are diffs against llama.cpp (https://github.com/ggml-org/llama.cpp,
base commit `e8f19cc0ad70a243c8012bf17b4be601abfc8ea2`) and contain llama.cpp source lines.
llama.cpp is distributed under the MIT License:

    MIT License

    Copyright (c) 2023-2026 The ggml authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## 6. Models used but not distributed

This repository contains no model weights. The scripts expect you to download them. Your use
of the weights is governed by their own licenses:

- **LLaVA-1.5-7B GGUF** (`second-state/Llava-v1.5-7B-GGUF`, license field `llama2`),
  converted from `liuhaotian/llava-v1.5-7b`. LLaVA-1.5 is fine-tuned from Vicuna-7B v1.5
  (`lmsys/vicuna-7b-v1.5`, license `llama2`), which is built on Llama 2. "Llama 2 is
  licensed under the LLAMA 2 Community License, Copyright (c) Meta Platforms, Inc. All
  Rights Reserved." (https://ai.meta.com/llama/license/; Acceptable Use Policy:
  https://ai.meta.com/llama/use-policy). The LLaVA code is under Apache-2.0. The LLaVA
  project notes that its checkpoints are also subject to the OpenAI Terms of Use for its
  training data.
- **CLIP ViT-L/14-336** (OpenAI), the vision encoder inside the `mmproj` file. The CLIP code
  is under the MIT License (Copyright (c) 2021 OpenAI). OpenAI's CLIP model card states that
  "Any deployed use case of the model - whether commercial or not - is currently out of
  scope."
- **BakLLaVA-1 GGUF** (`mys/ggml_bakllava-1`, which states no license), converted from
  `SkunkworksAI/BakLLaVA-1` (Apache-2.0). That model card says it "was trained on certain
  data that includes LLaVA's corpus which is not commercially permissive." Its base model,
  Mistral-7B-v0.1, is under Apache-2.0.

The `*.preds.jsonl` files contain text generated by these models. The Llama 2 Community
License (§1.b.v) forbids using the output of Llama materials to improve any other large
language model.
