# Smart Influencer Studio - One Click Photo to Viral

Django web app that turns a normal photo into an Instagram-ready image in one click.
Built for a **Digital Image Processing (DIP)** university project.

**Stack:** Django, SQLite, Bootstrap 5, vanilla JS, OpenCV, Pillow, NumPy, rembg, MediaPipe.

## Run (Windows / Linux / macOS)

Python 3.10 - 3.12 recommended.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000/

First background-removal request downloads the small rembg model (~4 MB, needs internet once).
If it cannot be downloaded, the app automatically falls back to **GrabCut**.
For better edges on people use: `set REMBG_MODEL=u2net_human_seg` (Windows) /
`export REMBG_MODEL=u2net_human_seg` (Linux/macOS) before `runserver` (~170 MB download).

Face detection: MediaPipe first (older versions use `mp.solutions`; newer versions use the
Tasks API and auto-download `blaze_face_short_range.tflite` into `studio/ml_models/`),
then the bundled Haar Cascade (`studio/ml_models/haarcascade_frontalface_default.xml`) as fallback.

## Project structure

```
config/                  Django project (settings, urls)
studio/
  models.py              UploadedImage (original_image, processed_image, preset_used, score, created_at, ...)
  views.py               upload_view, process_view, history_view, download_view (+ result, delete, about)
  urls.py
  utils/image_processing.py   ALL OpenCV / DIP code, commented for Viva
  templates/studio/      base.html, home.html, result.html, history.html, about.html
  static/css/style.css   dark + purple gradient theme
  static/js/main.js      drag&drop, sidebar toggles, AJAX processing, before/after slider
  ml_models/             Haar cascade (+ MediaPipe model if downloaded)
media/                   uploaded + processed images (created at runtime)
```

## Features

1. **Upload & Dashboard** - drag & drop, before/after slider, download, history (per visitor session).
2. **Module 1 - Face detection** - bounding box, "Face Found: Yes/No", confidence.
3. **Module 2 - Background** - Portrait blur, Remove (transparent PNG), Studio Grey, Gradient, Blur Scene, White.
4. **Module 3 - Beauty** - Skin smooth (bilateral d=9, 75, 75 on skin mask), CLAHE + saturation, unsharp mask,
   grey-world white balance, brightness / contrast sliders.
5. **Module 4 - Social crop** - 4:5, 1:1, 9:16, 16:9 with face on the rule-of-thirds line.
6. **Module 5 - Viral score** - Laplacian blur score (<100 blurry), brightness, contrast, total /100, tips.
7. **Presets** - Influencer Glow, Cinematic, Clean White, Vintage.

## DIP concept -> where it is used (for the report)

| DIP concept | Used for | Function (`studio/utils/image_processing.py`) |
|---|---|---|
| Bilateral Filter | Noise removal / skin smoothing while **preserving edges** | `skin_smooth()` |
| CLAHE (on L of LAB) | **Contrast enhancement** (local, clip-limited) | `color_grade()` |
| GrabCut (GMM + graph cut) | **Segmentation** of person / background | `_person_mask_grabcut()` |
| U2-Net (rembg) | Deep-learning segmentation, transparent PNG | `_person_mask_rembg()` |
| Gaussian Blur | **Background blur** (portrait mode), mask feathering | `apply_background()` |
| Laplacian variance | **Blur detection** (<100 blurry) | `compute_score()` |
| Histogram | **Brightness** (mean) and contrast (std-dev) analysis | `compute_score()` |
| Grey World assumption | Auto white balance | `auto_white_balance()` |
| Unsharp masking | Sharpening | `unsharp_mask()` |
| Point operation g = a*f + b | Brightness / contrast | `adjust_brightness_contrast()` |
| YCrCb thresholding + morphology | Skin mask | `get_skin_mask()` |
| LUT, colour matrix, vignette | Cinematic / Vintage / Clean looks | `look_*()`, `vignette()` |
| Haar cascade / BlazeFace | Face detection | `detect_face()` |
| Crop + rule of thirds | Social media crop | `smart_crop()` |

The same table is available in the app at `/about/`.

## Viral score formula

`Score = Sharpness(40) + Brightness(30) + Contrast(30)`

* Sharpness = 40 x min(LaplacianVar / 200, 1)
* Brightness = 30 x (1 - |mean - 130| / 130)
* Contrast = 30 x min(std-dev / 60, 1)

## Notes

* Editing is non-destructive: every "Apply" re-processes the **original** image, so toggles can be switched off again.
* Max upload 10 MB; images are resized to max 1600 px for speed.
* Development project: `DEBUG=True`, SQLite. Change `SECRET_KEY` / `DEBUG` before deploying.
