---
name: visual-style-prompt-lab
description: Use this skill when building or improving a visual style analysis and prompt generation app. Trigger when tasks involve image color analysis, color temperature, tone, brightness, contrast, RGB composition, dominant colors, palette extraction, image editing prompts, image generation prompts, photography style, Lightroom-like analysis, or reference image style transfer prompt creation.
---

# Visual Style Prompt Lab Skill

## Purpose
Help build a beginner-friendly but high-quality application that analyzes image style and generates detailed prompts for image editing or image generation.

## Core workflow
When this skill is relevant:

1. Inspect the current project files.
2. Read AGENTS.md.
3. Keep the task small and testable.
4. Avoid external API calls in the MVP.
5. Generate clear, copyable prompts.
6. Preserve photography and color grading terminology.

## MVP requirements
The first version should support:

1. Uploading one reference image.
2. Displaying the uploaded image.
3. Extracting dominant colors.
4. Calculating approximate color proportions.
5. Estimating:
   - average brightness
   - contrast
   - saturation
   - warmth / coolness
   - overall color mood
6. Generating:
   - Chinese visual analysis
   - image editing prompt
   - negative prompt / avoid list if useful

## Visual analysis dimensions
Analyze the image from these angles:

1. Color temperature:
   - warm
   - cool
   - neutral
   - mixed

2. Tonality:
   - high key
   - low key
   - soft tone
   - hard contrast
   - muted tone
   - vivid tone

3. Brightness:
   - dark
   - medium
   - bright

4. Contrast:
   - low contrast
   - medium contrast
   - high contrast

5. Color composition:
   - dominant RGB colors
   - palette hex values
   - approximate percentage of each main color

6. Atmosphere:
   - clean
   - cinematic
   - dreamy
   - cold
   - warm
   - nostalgic
   - commercial
   - natural
   - dramatic

## Prompt output style
The generated prompt should be detailed and usable.

It should include:
1. Overall visual mood.
2. Color palette.
3. Lighting.
4. Contrast.
5. Texture.
6. Camera / lens feeling if relevant.
7. Color grading direction.
8. Background atmosphere.
9. What to preserve.
10. What to avoid.

## Teaching style
Use interactive learning:
1. Explain simply.
2. Ask one short checking question.
3. Provide copyable PowerShell commands.
4. Let the user run and return screenshots or errors.
5. Treat errors as debugging material.

## Rules
- Do not claim the analysis is scientifically exact.
- Make clear that color temperature and mood are estimated from pixels.
- Avoid overengineering the MVP.
- Do not add API keys.
- Do not upload images to any external service.
