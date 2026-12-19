# Screenshot and Visual Image Annotation Guidelines

Research ID: J26-IT-388

Dataset ID: DS03

Version: 0.1.0

Status: Provisional

## 1. Objective

Prepare a structured multilingual image dataset for OCR,
visual content analysis, multimodal fusion and explainable
AI research.

The dataset does not provide clinical diagnoses.

## 2. Supported Image Categories

- Text-dominant screenshots
- Visual-only images
- Mixed visual-text images

## 3. Supported Languages

- si: Sinhala
- ta: Tamil
- en: English
- mixed: Mixed-language content
- und: Undetermined language

Image-level language describes the primary content language.
Interface text may use a different language.

## 4. OCR Ground Truth

Record the visible text exactly as presented in the image.

Preserve the original language, punctuation and meaningful
line breaks.

Separate participant content from interface text and
watermarks.

For real chat screenshots, verify message authorship before
attributing statements to the participant.

Do not treat OCR predictions as verified ground truth
without manual review.

## 5. Text Region Roles

- content: Submitted message or post content
- interface: Application interface text
- watermark: Synthetic sample identifier

Only appropriately attributed and authorized content should
be used for psychological indicator analysis.

## 6. Bounding Box Format

All bounding boxes use pixel coordinates:

[x_min, y_min, x_max, y_max]

Maximum coordinates are exclusive.

Bounding boxes must remain within the image dimensions.

## 7. Visual Annotations

Annotate observable objects and visual regions.

Examples:

- Tree
- Park bench
- Sun
- Path

Do not infer psychological diagnoses from colors,
objects, facial expressions or scene appearance alone.

Human visual annotations are not model attribution maps.

## 8. Image Integrity

Maintain the original image dimensions, file format and
SHA-256 checksum.

Image modifications must be documented.

Derived images should retain references to their source.

## 9. Privacy Requirements

Real screenshots require an approved research protocol,
appropriate consent and authorized access.

Remove or appropriately authorize third-party private
content.

Review names, usernames, profile images, phone numbers,
locations, private conversations and embedded metadata.

Use irreversible redaction for identifiers.

Maintain approved real images in secure storage with
appropriate access controls.

## 10. Synthetic Images

Synthetic images are used for software development,
pipeline testing and demonstration.

They must not be presented as actual participant records
or clinical research evidence.

## 11. Evaluation

OCR evaluation may include:

- Character Error Rate
- Word Error Rate
- Text region localization accuracy

Visual explainability evaluation may include:

- Attribution faithfulness
- Occlusion-based evaluation
- Agreement with independently annotated evidence

## 12. Current Limitations

The initial dataset contains three synthetic screenshots
and one synthetic visual illustration.

The images are not representative of real social media
image diversity.

No OCR or visual prediction model has been evaluated.

The annotation schema and image processing scope require
research group and supervisor approval.
