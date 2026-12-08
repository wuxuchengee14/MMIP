---
name: prepare-image-preview
description: Produce a size-constrained image preview for publication. Use when asked for an image thumbnail, resized poster, contrast-adjusted preview, or labeled preview with dimensions.
---

# Prepare image preview

1. Use `inspect_image` to establish the source size if needed.
2. When requested, use `adjust_contrast` for a moderate factor, then `resize_image` with the requested width and the correct output filename. The resize keeps aspect ratio.
3. When requested, use `annotate_image` for the supplied caption. Use `inspect_image` to verify the final file and requested width.

Scope includes uniform contrast, aspect-preserving resize, and labels. It contains no channel thresholding, selective pixel recoloring, or custom channel-math program.
