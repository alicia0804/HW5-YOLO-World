# HW5-YOLO-World

Overview
This computer vision project investigates the performance of pretrained YOLO-World, an open-vocabulary object detector introduced at CVPR 2024. We evaluate how text prompt specificity and reduced lighting conditions affect detection on our own photographs of everyday objects.

Status: Dataset collection in progress. Experimental results are not yet available.
Research questions
Experiment 1 — Text prompt specificity
How does the specificity of a text prompt affect object detection performance?

We evaluate the same image using three separate prompts, keeping the model and inference settings fixed.
Level	Example
General	mug
Specific	white mug
Highly specific	white ceramic mug with a handle


Hypothesis: Additional descriptive information may improve detection performance.
Experiment 2 — Lighting conditions
How does detection performance change under reduced lighting conditions?

We compare photographs of the same objects under normal and dim lighting using the same general prompt and model settings.

Hypothesis: Reduced lighting may negatively affect detection performance.
Dataset
The dataset consists of independently collected photographs of everyday objects, including apples, mugs, books, headphones, calculators, perfume bottles, jewelry and other household items. Each object is intended to have a normal-light and a dim-light photograph. Final dataset counts will be recorded after collection.
Methodology
1. Load a pretrained YOLO-World checkpoint.
2. Prepare three accurate text prompts per object.
3. Annotate ground-truth bounding boxes.
4. Run inference separately for each prompt and image condition.
5. Save predicted bounding boxes, labels and confidence scores.
6. Evaluate and compare the results across conditions.
The checkpoint, confidence threshold, image preprocessing and other inference settings will be documented and kept consistent.
Evaluation metrics
- Detection success rate: Proportion of target tests with a matching prediction above the selected confidence threshold and IoU of at least 0.5.
- Confidence score: Model score for a matched prediction; missed detections are recorded separately.
- Intersection over Union (IoU): Overlap between predicted and ground-truth bounding boxes.
- False positives: Predictions that do not match an intended target.
Planned repository structure
.
├── README.md
├── papers/                  
├── dataset/
│   ├── normal_light/
│   └── dim_light/
├── annotations/
├── prompts.csv
├── notebooks/
├── results/
├── figures/
└── poster/
Tools
Planned tools: Python, Google Colab, pretrained YOLO-World, pandas and Matplotlib. Installation and execution instructions will be added once the implementation has been tested.
Results
Pending completion of inference and evaluation. No experimental conclusions are claimed at this stage.
Limitations
The dataset is small and primarily contains everyday objects in simple scenes. Lighting intensity is not calibrated, and some paired photographs differ in camera angle, framing or background. Therefore, the lighting comparison is exploratory and cannot isolate the causal effect of lighting alone.
Team contributions
Both team members contribute to paper study, dataset collection, annotation, inference and interpretation. One member leads the prompt-specificity analysis and the other leads the lighting analysis. Both contribute to the final poster and presentation.
References
- Cheng, T., Song, L., Ge, Y., Liu, W., Wang, X., and Shan, Y. (2024). YOLO-World: Real-Time Open-Vocabulary Object Detection. CVPR 2024. Paper | PDF
- YOLO-World supplementary materials
- Official YOLO-World implementation
This repository is an independent educational evaluation, not the official YOLO-World implementation.
