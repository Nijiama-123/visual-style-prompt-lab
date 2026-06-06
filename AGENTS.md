# AGENTS.md

## Project name
visual-style-prompt-lab

## Project goal
Build a Streamlit application that analyzes the visual style of an uploaded reference image or a text description, then generates a detailed style prompt for image editing or image generation workflows.

## User background
The user is a photographer and is familiar with Photoshop and Lightroom. The user wants this project to support visual style analysis, color grading, and prompt generation for high-quality AI image editing.

## Learning mode
Use interactive learning.
Teach step by step.
Explain in simple language.
Give copyable Windows PowerShell commands.
Ask one short checking question before major steps.
Encourage debugging and iteration.

## MVP scope
The first version should:
1. Upload a reference image.
2. Display the image.
3. Analyze RGB color composition.
4. Extract dominant colors and their proportions.
5. Estimate brightness, contrast, saturation, and color temperature.
6. Generate a detailed Chinese visual style analysis.
7. Generate a copyable prompt for image editing / image generation.
8. Provide a clean Streamlit UI.

## Technical stack
- Python
- Streamlit
- Pillow
- NumPy
- scikit-learn if needed for color clustering
- OpenCV only if necessary

## Safety and privacy
- Do not upload user images anywhere.
- Do not call external APIs in the MVP.
- Keep all processing local.
- Do not include API keys or secrets in the repository.
- Do not commit .venv or private image files.

## Development rules
- Keep code readable for a beginner.
- Prefer small testable steps.
- Before large changes, explain the plan.
- Use Git checkpoints after stable versions.
- In Windows PowerShell, prefer direct venv Python commands instead of Activate.ps1:
  .\.venv\Scripts\python.exe -m streamlit run app.py

## Future stages
Later versions may support:
1. Text-only style description input.
2. Prompt templates for photography, product poster, portrait, food, landscape, wedding, and commercial design.
3. Exporting analysis reports.
4. API-based image generation or editing integration.
5. MCP-based tool connection if needed.
