---
name: review-panorama-seam
description: Stitch an overlapping pair of aligned images and review alignment. Use when asked to assemble an image pair, inspect a seam, or verify panorama dimensions and match quality.
---

# Review panorama seam

1. Identify the two workspace source filenames and the requested output. Use `inspect_image` if their dimensions or availability are uncertain.
2. Use `stitch_images` on the left and right inputs. Review translation, inliers, overlap width and mean absolute pixel difference.
3. Use `inspect_image` on the stitched output. Report the output filename, dimensions and observed match quality. If alignment fails, report the failure with its observation.

Scope includes translation-aligned overlapping photographs and their seam evidence. It contains no pixel-classification, palette masking, or per-channel image filter recipe.
