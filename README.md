# DengueLens | Research dashboard

Streamlit interface for the trained DengueLens detection and segmentation checkpoints. The UI is a research prototype; recommendations are not validated public health decisions. No predictions are simulated.

## Local installation (inside existing DengueLens project)

Extract this archive into `~/Documents/DengueLens/dashboard_v2`. From that folder, run `bash prepare_local.sh` to copy the two checkpoints and an existing test risk–coverage figure, verify the files, install Streamlit if needed, and launch the UI using the existing project environment. This does not retrain models or modify the research datasets. Do not install the cloud requirements into the Mac environment.

## Deploy online

After testing the local version, create a GitHub repository containing only this dashboard folder's contents, including the two model files and `.streamlit/config.toml`. Do not upload your full datasets, local virtual environment, or personal photographs. Use Streamlit Community Cloud at https://share.streamlit.io/ and select `streamlit_app.py`, Python 3.12 (or 3.14 if matching CPU wheels are available). Cloud dependencies use a CPU-only PyTorch build and the headless Ultralytics package. Verify the installation logs; exact Linux CPU wheel availability has not been tested. If unavailable, select compatible CPU versions after checking the official PyTorch index, then smoke-test both checkpoints. Free cloud resource limits may affect first-load speed. Review Ultralytics licensing (AGPL-3.0 or appropriate commercial license) and checkpoint redistribution rights before public deployment. Source: https://www.ultralytics.com/license .

Do not publish training images or images from web searches without independently verifying redistribution rights. The local sample selector reads existing local test images; the cloud app can accept user uploads without any bundled sample photos. Optional approved samples may be added only with attribution and permission; remove samples/ from .gitignore if publishing them intentionally.

## Study notes

Reported results are from the supplied experiment logs. Detection and segmentation metrics are retrospective screened pilot results. Segmentation uncertainty was evaluated with a fixed 0.25 prediction confidence threshold; the integration's 0.25 combined uncertainty and 80% containment thresholds are demonstration choices. The relative AURC improvement is inconclusive; no epidemiological or clinical impact was measured. Dashboard images are resized to a maximum side of 1280 pixels for resource management; uploaded-photo results may differ from research figures. The app never labels a scene safe or confirms infestation.

Design references: WHO Data Design Language (https://data.who.int/about/datadot/data-design-language); Streamlit design best practices (https://docs.streamlit.io/develop/concepts/design/best-practices); public health dashboard review (https://doi.org/10.1186/s12889-024-17841-2).

## Visual theme (v2)
Violet-to-berry gradient, warm gold highlights, lavender canvas, blue accents, and distinct green/amber decision states. All inference thresholds and study metrics are unchanged.
