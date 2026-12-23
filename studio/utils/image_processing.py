"""
===============================================================================
 Smart Influencer Studio - Digital Image Processing (DIP) toolbox
===============================================================================
All image-processing logic lives in this single file so that it is easy to
explain in a Viva / University report.  Every function has a comment that says
WHICH DIP CONCEPT is used and WHY.

Pipeline order used by `process_image()`:

    1. Load + resize                (Pillow)
    2. Face detection               (MediaPipe / Haar Cascade)
    3. Auto White Balance           (Grey World assumption)
    4. Skin smoothing               (Bilateral filter on skin mask)
    5. Colour grading               (CLAHE on L channel of LAB + saturation)
    6. Colour look                  (Cinematic / Vintage / Clean - LUT & matrices)
    7. Sharpening                   (Unsharp masking)
    8. Brightness / Contrast        (point operation  g(x) = a*f(x) + b)
    9. Background processing        (rembg / GrabCut segmentation + Gaussian blur)
   10. Smart crop                   (Rule of thirds using face coordinates)
   11. Aesthetic score              (Laplacian variance, Histogram, Std-dev)
===============================================================================
"""
import math
import os
import threading
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageOps

# Images bigger than this (longest side) are down-scaled -> faster processing.
MAX_SIDE = 1600

# --------------------------------------------------------------------------
#  Default options + presets
# --------------------------------------------------------------------------
DEFAULT_OPTIONS = {
    'awb': False,            # Auto white balance
    'smooth': False,         # Skin smoothing
    'smooth_amount': 70,     # 0-100
    'clahe': False,          # Colour grading (CLAHE + saturation)
    'sharpen': False,        # Unsharp mask
    'sharpen_amount': 60,    # 0-100
    'brightness': 0,         # -100 .. 100
    'contrast': 0,           # -50 .. 100
    'look': 'none',          # none | cinematic | vintage | clean
    'bg_mode': 'none',       # none | blur | remove | studio | gradient | scene | white
    'blur_strength': 50,     # 10-100 (background blur)
    'crop': 'none',          # none | 4:5 | 1:1 | 9:16 | 16:9
}

# One-click presets = a combination of the filters above.
PRESETS = {
    'Influencer Glow': {
        'awb': True, 'smooth': True, 'smooth_amount': 65, 'clahe': True,
        'sharpen': True, 'sharpen_amount': 50, 'brightness': 8, 'contrast': 8,
        'look': 'none', 'bg_mode': 'none',
    },
    'Cinematic': {
        'awb': False, 'smooth': False, 'clahe': True,
        'sharpen': True, 'sharpen_amount': 40, 'brightness': -5, 'contrast': 15,
        'look': 'cinematic', 'bg_mode': 'none',
    },
    'Clean White': {
        'awb': True, 'smooth': True, 'smooth_amount': 50, 'clahe': False,
        'sharpen': True, 'sharpen_amount': 40, 'brightness': 12, 'contrast': 5,
        'look': 'clean', 'bg_mode': 'white',
    },
    'Vintage': {
        'awb': False, 'smooth': False, 'clahe': False,
        'sharpen': False, 'brightness': 0, 'contrast': 5,
        'look': 'vintage', 'bg_mode': 'none',
    },
}

CROP_RATIOS = {'4:5': 4 / 5, '1:1': 1.0, '9:16': 9 / 16, '16:9': 16 / 9}
BG_MODES = ('none', 'blur', 'remove', 'studio', 'gradient', 'scene', 'white')
LOOKS = ('none', 'cinematic', 'vintage', 'clean')


def _to_int(value, default, lo, hi):
    try:
        return max(lo, min(hi, int(float(value))))
    except (TypeError, ValueError):
        return default


def normalize_options(raw):
    """Validate / sanitize options coming from the browser."""
    raw = raw or {}
    o = dict(DEFAULT_OPTIONS)
    for key in ('awb', 'smooth', 'clahe', 'sharpen'):
        o[key] = bool(raw.get(key, False))
    o['smooth_amount'] = _to_int(raw.get('smooth_amount'), 70, 0, 100)
    o['sharpen_amount'] = _to_int(raw.get('sharpen_amount'), 60, 0, 100)
    o['brightness'] = _to_int(raw.get('brightness'), 0, -100, 100)
    o['contrast'] = _to_int(raw.get('contrast'), 0, -50, 100)
    o['blur_strength'] = _to_int(raw.get('blur_strength'), 50, 10, 100)
    o['look'] = raw.get('look') if raw.get('look') in LOOKS else 'none'
    o['bg_mode'] = raw.get('bg_mode') if raw.get('bg_mode') in BG_MODES else 'none'
    o['crop'] = raw.get('crop') if raw.get('crop') in CROP_RATIOS else 'none'
    return o


# --------------------------------------------------------------------------
#  1. Loading
# --------------------------------------------------------------------------
def load_image_bgr(path, max_side=MAX_SIDE):
    """
    Read an image with Pillow (handles EXIF rotation of phone photos), resize it
    if it is too large and return an OpenCV BGR uint8 array.
    OpenCV uses BGR channel order, Pillow uses RGB -> we convert.
    """
    pil = Image.open(path)
    pil = ImageOps.exif_transpose(pil).convert('RGB')
    w, h = pil.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------
#  2. MODULE 1 - FACE DETECTION
# --------------------------------------------------------------------------
_MP_TASK_MODEL_URL = (
    'https://storage.googleapis.com/mediapipe-models/face_detector/'
    'blaze_face_short_range/float16/1/blaze_face_short_range.tflite'
)
_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ml_models')

_detector_lock = threading.Lock()
_mp_state = {'tried': False, 'kind': None, 'detector': None}
_haar = None


def _init_mediapipe():
    """
    Lazily create a MediaPipe face detector.
    * Older mediapipe (<=0.10.21) exposes `mp.solutions.face_detection`.
    * Newer mediapipe only has the Tasks API which needs a .tflite model file
      (downloaded once into studio/ml_models/).
    If neither works we silently fall back to Haar Cascade.
    """
    if _mp_state['tried']:
        return
    _mp_state['tried'] = True
    try:
        import mediapipe as mp
    except Exception:
        return

    # --- legacy "solutions" API ---
    try:
        if hasattr(mp, 'solutions'):
            _mp_state['detector'] = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.5)
            _mp_state['kind'] = 'solutions'
            return
    except Exception:
        pass

    # --- new Tasks API ---
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        os.makedirs(_MODEL_DIR, exist_ok=True)
        model_path = os.path.join(_MODEL_DIR, 'blaze_face_short_range.tflite')
        if not os.path.exists(model_path):
            urllib.request.urlretrieve(_MP_TASK_MODEL_URL, model_path)
        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            min_detection_confidence=0.5)
        _mp_state['detector'] = vision.FaceDetector.create_from_options(options)
        _mp_state['kind'] = 'tasks'
    except Exception:
        _mp_state['detector'] = None
        _mp_state['kind'] = None


def _detect_mediapipe(img_bgr):
    """Return list of (x, y, w, h, confidence) in pixels using MediaPipe."""
    _init_mediapipe()
    det, kind = _mp_state['detector'], _mp_state['kind']
    if det is None:
        return []
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    faces = []
    try:
        with _detector_lock:
            if kind == 'solutions':
                result = det.process(rgb)
                for d in (result.detections or []):
                    bb = d.location_data.relative_bounding_box
                    faces.append((bb.xmin * w, bb.ymin * h, bb.width * w, bb.height * h, d.score[0]))
            else:
                import mediapipe as mp
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                result = det.detect(mp_img)
                for d in result.detections:
                    bb = d.bounding_box
                    faces.append((bb.origin_x, bb.origin_y, bb.width, bb.height, d.categories[0].score))
    except Exception:
        return []
    return faces


_HAAR_NAME = 'haarcascade_frontalface_default.xml'
_HAAR_URL = 'https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/' + _HAAR_NAME


def _get_haar():
    """
    Load the Haar cascade.  Search order:
      1. studio/ml_models/   (bundled with this project -> works offline)
      2. OpenCV's own cv2.data folder (some wheels do not ship it)
      3. download from the OpenCV GitHub repo once
    """
    global _haar
    if _haar is not None:
        return _haar
    candidates = [os.path.join(_MODEL_DIR, _HAAR_NAME)]
    try:
        candidates.append(os.path.join(cv2.data.haarcascades, _HAAR_NAME))
    except Exception:
        pass
    for path in candidates:
        if os.path.exists(path):
            clf = cv2.CascadeClassifier(path)
            if not clf.empty():
                _haar = clf
                return _haar
    try:
        os.makedirs(_MODEL_DIR, exist_ok=True)
        path = os.path.join(_MODEL_DIR, _HAAR_NAME)
        urllib.request.urlretrieve(_HAAR_URL, path)
        clf = cv2.CascadeClassifier(path)
        if not clf.empty():
            _haar = clf
    except Exception:
        _haar = None
    return _haar


def _detect_haar(img_bgr):
    """
    Haar Cascade = classic Viola-Jones detector: Haar-like rectangle features +
    AdaBoost + cascade of classifiers.  Used as a fallback when MediaPipe is
    unavailable.  Haar gives no probability, so we convert the cascade's
    'level weight' into a 0..1 pseudo-confidence.
    """
    haar = _get_haar()
    if haar is None:
        return []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # histogram equalisation helps in poor light
    min_face = max(40, int(min(gray.shape) * 0.08))
    try:
        rects, _, weights = haar.detectMultiScale3(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face, min_face),
            outputRejectLevels=True)
    except Exception:
        rects = haar.detectMultiScale(gray, 1.1, 5, minSize=(min_face, min_face))
        weights = [4.0] * len(rects)
    faces = []
    for (x, y, w, h), wt in zip(rects, weights):
        conf = 1.0 - math.exp(-float(wt) / 3.0)
        faces.append((x, y, w, h, min(0.99, conf)))
    return faces


def detect_face(img_bgr):
    """
    MODULE 1 - Face detection.
    Returns dict: found, confidence (0..1), box (x, y, w, h), method.
    The biggest face in the photo is used (the "main subject").
    """
    h, w = img_bgr.shape[:2]
    method = 'MediaPipe'
    faces = _detect_mediapipe(img_bgr)
    if not faces:
        method = 'Haar Cascade'
        try:
            faces = _detect_haar(img_bgr)
        except Exception:
            faces = []
    if not faces:
        return {'found': False, 'confidence': 0.0, 'box': None, 'method': method, 'count': 0}

    x, y, fw, fh, conf = max(faces, key=lambda f: f[2] * f[3])
    # clamp to image bounds
    x, y = max(0, int(x)), max(0, int(y))
    fw, fh = min(int(fw), w - x), min(int(fh), h - y)
    return {'found': True, 'confidence': float(conf), 'box': (x, y, fw, fh),
            'method': method, 'count': len(faces)}


def draw_face_box(img_bgr, face):
    """Draw a bounding box + label on a copy of the image."""
    out = img_bgr.copy()
    if not face['found']:
        return out
    x, y, w, h = face['box']
    thick = max(2, int(min(out.shape[:2]) / 250))
    cv2.rectangle(out, (x, y), (x + w, y + h), (247, 92, 168), thick)  # BGR purple-ish
    label = f"Face {face['confidence'] * 100:.0f}%"
    scale = max(0.6, min(out.shape[:2]) / 900)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    top = max(0, y - th - 12)
    cv2.rectangle(out, (x, top), (x + tw + 12, top + th + 12), (247, 92, 168), -1)
    cv2.putText(out, label, (x + 6, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------
#  3. MODULE 3 - BEAUTY ENHANCEMENT (DIP filters)
# --------------------------------------------------------------------------
def auto_white_balance(img):
    """
    AUTO WHITE BALANCE - Grey World Assumption.
    Assumption: the average colour of a natural scene is neutral grey.
    So we compute the mean of B, G, R channels and scale every channel so that
    all means become equal to the overall grey mean:   R' = R * (grey / mean_R)
    This removes colour casts (yellow indoor light, blue shade, etc.).
    """
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)            # [mB, mG, mR]
    grey = means.mean()
    gains = grey / np.maximum(means, 1e-6)
    gains = np.clip(gains, 0.7, 1.4)                  # avoid extreme corrections
    return np.clip(f * gains, 0, 255).astype(np.uint8)


def get_skin_mask(img, face):
    """
    Skin segmentation by COLOUR THRESHOLDING in YCrCb colour space.
    Skin pixels cluster in a small Cr/Cb range regardless of brightness (Y),
    which is why YCrCb is better than RGB for skin.  The mask is limited to an
    ellipse around the face (+ neck), cleaned with morphology (open/close) and
    feathered with a Gaussian blur so the smoothing blends in softly.
    Returns float mask 0..1 with shape (H, W).
    """
    h, w = img.shape[:2]
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k)    # remove tiny noise
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, k)   # fill small holes

    region = np.zeros((h, w), np.uint8)
    if face['found']:
        x, y, fw, fh = face['box']
        center = (x + fw // 2, y + int(fh * 0.60))
        axes = (int(fw * 0.80), int(fh * 1.05))
        cv2.ellipse(region, center, axes, 0, 0, 360, 255, -1)
        mask = cv2.bitwise_and(skin, region)
        # If colour thresholding failed (very dark / very pale skin, filters),
        # fall back to the face ellipse itself.
        face_area = max(1, int(math.pi * axes[0] * axes[1]))
        if cv2.countNonZero(mask) < 0.25 * face_area:
            mask = cv2.ellipse(np.zeros((h, w), np.uint8), (x + fw // 2, y + fh // 2),
                               (int(fw * 0.5), int(fh * 0.58)), 0, 0, 360, 255, -1)
    else:
        mask = skin

    sigma = max(3.0, w / 180.0)
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    return mask.astype(np.float32) / 255.0


def skin_smooth(img, face, amount=0.7):
    """
    SKIN SMOOTHING - Bilateral Filter (d=9, sigmaColor=75, sigmaSpace=75).
    A normal Gaussian blur smooths everything, including edges (eyes, lips, hair).
    The bilateral filter weights neighbours by BOTH spatial distance and colour
    difference, so flat skin areas are smoothed (noise / blemishes removed)
    while strong edges are preserved.  We apply it only inside the skin mask.
    """
    smooth = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
    mask = (get_skin_mask(img, face) * amount)[..., None]
    out = img.astype(np.float32) * (1 - mask) + smooth.astype(np.float32) * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def color_grade(img, clip_limit=2.0, sat_boost=1.15):
    """
    COLOUR GRADING - CLAHE + saturation boost.
    1. Convert BGR -> LAB.  L = lightness, A/B = colour.  Working only on L
       changes contrast without shifting colours.
    2. CLAHE (Contrast Limited Adaptive Histogram Equalization) equalises the
       histogram in small 8x8 tiles; the clip limit stops noise amplification.
       This is local contrast enhancement (better than global equalizeHist).
    3. Convert to HSV and multiply Saturation by a small factor (vibrant look).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat_boost, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def unsharp_mask(img, amount=0.6, sigma=1.5):
    """
    SHARPENING - Unsharp Masking.
    sharpened = original + amount * (original - blurred)
    The (original - blurred) term is the high-frequency detail (edges).
    Adding it back boosts edges.  Implemented with addWeighted:
        out = (1+amount)*original  -  amount*blurred
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)


def adjust_brightness_contrast(img, brightness=0, contrast=0):
    """
    POINT OPERATION  g(x) = alpha * f(x) + beta
      alpha (gain)  -> contrast   (1.0 = unchanged)
      beta  (bias)  -> brightness (0   = unchanged)
    Applied to every pixel independently.
    """
    alpha = 1.0 + contrast / 100.0
    beta = brightness
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


# ---- colour "looks" used by the presets ----------------------------------
def vignette(img, strength=0.4):
    """Darken corners with a 2D Gaussian mask (classic lens vignette)."""
    h, w = img.shape[:2]
    kx = cv2.getGaussianKernel(w, w * 0.55)
    ky = cv2.getGaussianKernel(h, h * 0.55)
    mask = ky @ kx.T
    mask = mask / mask.max()
    factor = 1.0 - strength * (1.0 - mask)
    return np.clip(img.astype(np.float32) * factor[..., None], 0, 255).astype(np.uint8)


def look_cinematic(img):
    """
    Teal & orange grading: push SHADOWS towards teal and HIGHLIGHTS towards orange
    (weights come from the luminance), then apply an S-curve (LUT) for punch.
    """
    f = img.astype(np.float32)
    lum = (0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]) / 255.0
    shadow, high = (1 - lum)[..., None], lum[..., None]
    f += shadow * np.array([18, 8, -12], np.float32)   # B, G, R : teal shadows
    f += high * np.array([-14, 2, 16], np.float32)     # orange highlights
    out = np.clip(f, 0, 255).astype(np.uint8)
    x = np.arange(256) / 255.0
    s_curve = (255 * (0.5 + 0.5 * np.sin(np.pi * (x - 0.5)))).astype(np.uint8)  # S-shaped LUT
    out = cv2.LUT(out, s_curve)
    return vignette(out, 0.35)


def look_vintage(img):
    """Sepia colour matrix + faded blacks + film grain + vignette."""
    sepia = np.array([[0.131, 0.534, 0.272],    # B' from B,G,R
                      [0.168, 0.686, 0.349],    # G'
                      [0.189, 0.769, 0.393]],   # R'
                     np.float32)
    f = cv2.transform(img.astype(np.float32), sepia)
    f = f * 0.88 + 22                                   # lift blacks = faded film
    rng = np.random.default_rng(7)
    f += rng.normal(0, 6, img.shape[:2])[..., None]     # grain (same on all channels)
    out = np.clip(f, 0, 255).astype(np.uint8)
    return vignette(out, 0.45)


def look_clean(img):
    """Bright, airy, slightly desaturated look (gamma < 1 lifts mid-tones)."""
    gamma = 0.85
    lut = (255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    out = cv2.LUT(img, lut)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 0.92
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


LOOK_FUNCS = {'cinematic': look_cinematic, 'vintage': look_vintage, 'clean': look_clean}


# --------------------------------------------------------------------------
#  4. MODULE 2 - BACKGROUND PROCESSING (segmentation)
# --------------------------------------------------------------------------
_rembg_session = None
_rembg_failed = False
_rembg_lock = threading.Lock()


def _person_mask_rembg(img):
    """Deep-learning segmentation (U^2-Net via rembg). Returns float mask 0..1."""
    global _rembg_session
    from django.conf import settings
    from rembg import new_session, remove
    with _rembg_lock:
        if _rembg_session is None:
            _rembg_session = new_session(getattr(settings, 'REMBG_MODEL', 'u2netp'))
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        mask = remove(pil, session=_rembg_session, only_mask=True)
    return np.array(mask.convert('L')).astype(np.float32) / 255.0


def _person_mask_grabcut(img, face, iterations=5):
    """
    SEGMENTATION - GrabCut.
    GrabCut models foreground and background colours with Gaussian Mixture
    Models (GMM) and runs a graph-cut (min-cut / max-flow) to label pixels.
    We initialise it with a rectangle that covers the person: if a face was found
    the rectangle is estimated from the face (body is ~3x face width, goes to the
    bottom of the image); otherwise a rectangle inset 5% from the borders is used.
    For speed it runs on a smaller copy and the mask is up-scaled afterwards.
    """
    h, w = img.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    if face['found']:
        x, y, fw, fh = [v * scale for v in face['box']]
        x0 = max(1, int(x - 1.6 * fw))
        x1 = min(sw - 1, int(x + fw + 1.6 * fw))
        y0 = max(1, int(y - 0.6 * fh))
        rect = (x0, y0, max(10, x1 - x0), max(10, sh - 1 - y0))
    else:
        rect = (int(sw * 0.05), int(sh * 0.05), int(sw * 0.90), int(sh * 0.90))

    mask = np.zeros((sh, sw), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    return fg.astype(np.float32) / 255.0


def get_person_mask(img, face):
    """
    Returns (mask 0..1, method_name).  Tries rembg first (best quality) and
    falls back to GrabCut when rembg / its model is unavailable (e.g. offline).
    """
    global _rembg_failed
    if not _rembg_failed:
        try:
            mask = _person_mask_rembg(img)
            method = 'rembg (U2-Net)'
        except Exception:
            _rembg_failed = True
            mask, method = None, None
    else:
        mask, method = None, None
    if mask is None:
        mask, method = _person_mask_grabcut(img, face), 'GrabCut'

    # Edge refinement: a tiny Gaussian blur gives soft, natural cut-out edges.
    mask = cv2.GaussianBlur(mask, (0, 0), 1.6)
    return np.clip(mask, 0, 1), method


def _make_studio_grey(h, w):
    """Studio backdrop: grey with a soft bright spot behind the subject."""
    kx = cv2.getGaussianKernel(w, w * 0.45)
    ky = cv2.getGaussianKernel(h, h * 0.45)
    m = ky @ kx.T
    m = m / m.max()
    grey = 95 + 80 * m                                  # 95 (edges) .. 175 (centre)
    return np.repeat(grey[..., None], 3, axis=2).astype(np.float32)


def _make_gradient(h, w):
    """Diagonal purple -> pink -> orange gradient (BGR)."""
    c1 = np.array([200, 60, 110], np.float32)   # purple
    c2 = np.array([170, 80, 240], np.float32)   # pink
    c3 = np.array([90, 150, 255], np.float32)   # orange
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = ((xx / max(w - 1, 1)) + (yy / max(h - 1, 1))) / 2.0
    t = t[..., None]
    first = c1 + (c2 - c1) * np.clip(t * 2, 0, 1)
    second = c2 + (c3 - c2) * np.clip(t * 2 - 1, 0, 1)
    return np.where(t < 0.5, first, second).astype(np.float32)


def apply_background(img, face, mode, blur_strength=50):
    """
    MODULE 2 - Background processing.
    Returns (bgr_image, alpha or None, segmentation_method).

    Compositing formula (alpha blending):
        output = mask * foreground + (1 - mask) * new_background
    where mask is the soft person mask (0 = background, 1 = person).

      blur     -> GAUSSIAN BLUR on the background = portrait mode / bokeh
      remove   -> mask becomes the alpha channel of a transparent PNG
      studio   -> grey studio backdrop
      gradient -> colourful gradient backdrop
      scene    -> heavy blur + dim ("blurred scene" preset)
      white    -> pure white backdrop (e-commerce / clean look)
    """
    h, w = img.shape[:2]
    mask, method = get_person_mask(img, face)
    m3 = mask[..., None]
    fg = img.astype(np.float32)

    if mode == 'remove':
        return img, (mask * 255).astype(np.uint8), method

    if mode == 'blur':
        sigma = 2 + (blur_strength / 100.0) * 0.03 * max(h, w)
        bg = cv2.GaussianBlur(img, (0, 0), sigma).astype(np.float32)
    elif mode == 'scene':
        sigma = 0.045 * max(h, w)
        bg = cv2.GaussianBlur(img, (0, 0), sigma).astype(np.float32) * 0.8
    elif mode == 'studio':
        bg = _make_studio_grey(h, w)
    elif mode == 'gradient':
        bg = _make_gradient(h, w)
    else:  # white
        bg = np.full((h, w, 3), 250, np.float32)

    out = fg * m3 + bg * (1 - m3)
    return np.clip(out, 0, 255).astype(np.uint8), None, method


# --------------------------------------------------------------------------
#  5. MODULE 4 - AUTO CROP FOR SOCIAL MEDIA
# --------------------------------------------------------------------------
def smart_crop(img, alpha, face, ratio_key):
    """
    Crop to a social media ratio while keeping the face well placed.
    * Biggest possible window with the target aspect ratio is chosen.
    * Horizontally the face is centred.
    * Vertically the face centre is put on the upper RULE-OF-THIRDS line (1/3 from
      the top) - the classic portrait composition.
    * Window is clamped so it never leaves the image.
    If no face is found a simple centre crop is used.
    """
    ratio = CROP_RATIOS[ratio_key]
    H, W = img.shape[:2]
    if W / H > ratio:
        ch, cw = H, int(round(H * ratio))
    else:
        cw, ch = W, int(round(W / ratio))

    if face['found']:
        x, y, fw, fh = face['box']
        fx, fy = x + fw / 2.0, y + fh / 2.0
        x0 = fx - cw / 2.0
        y0 = fy - ch / 3.0
    else:
        x0, y0 = (W - cw) / 2.0, (H - ch) / 2.0

    x0 = int(max(0, min(W - cw, round(x0))))
    y0 = int(max(0, min(H - ch, round(y0))))
    img = img[y0:y0 + ch, x0:x0 + cw]
    if alpha is not None:
        alpha = alpha[y0:y0 + ch, x0:x0 + cw]
    return img, alpha, (x0, y0, cw, ch)


# --------------------------------------------------------------------------
#  6. MODULE 5 - AESTHETIC / VIRAL SCORE
# --------------------------------------------------------------------------
def compute_score(img, face_found=True):
    """
    Score out of 100 = Sharpness (40) + Brightness (30) + Contrast (30).

    * BLUR  : variance of the LAPLACIAN.  The Laplacian is a 2nd-derivative
              (edge) filter - sharp images have many strong edges so the variance
              of its response is high.  < 100 => Blurry, >= 100 => Sharp.
              (Image is resized to 800px wide first so the value does not depend
              on the camera resolution.)
    * BRIGHTNESS : mean intensity computed from the grayscale HISTOGRAM.
              Ideal mean is around 130 (of 255).
    * CONTRAST : standard deviation of the grayscale histogram (spread of the
              intensities).  Higher spread = more contrast.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w != 800:
        s = 800.0 / w
        gray_small = cv2.resize(gray, (800, max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    else:
        gray_small = gray

    # --- Blur score (Laplacian variance) ---
    blur_value = float(cv2.Laplacian(gray_small, cv2.CV_64F).var())
    is_sharp = blur_value >= 100
    sharp_pts = 40.0 * min(blur_value / 200.0, 1.0)

    # --- Brightness + contrast from histogram ---
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    prob = hist / hist.sum()
    levels = np.arange(256)
    brightness = float((levels * prob).sum())                       # mean
    contrast = float(math.sqrt(((levels - brightness) ** 2 * prob).sum()))  # std-dev
    dark_pct = float(prob[:30].sum() * 100)
    bright_pct = float(prob[225:].sum() * 100)

    bright_pts = 30.0 * (1 - min(abs(brightness - 130) / 130.0, 1.0))
    contrast_pts = 30.0 * min(contrast / 60.0, 1.0)
    total = round(sharp_pts + bright_pts + contrast_pts, 1)

    # --- Tips (Roman-Urdu style) ---
    tips = []
    if not is_sharp:
        tips.append('Photo blurry hai - Sharpen on karo ya steady hand se dobara photo lo.')
    if brightness < 90:
        tips.append('Photo thori dark hai, brightness barhao.')
    elif brightness > 185:
        tips.append('Photo bohat bright hai, brightness kam karo.')
    if contrast < 40:
        tips.append('Contrast kam hai (flat look) - Colour Grading (CLAHE) ya contrast slider use karo.')
    elif contrast > 90:
        tips.append('Contrast bohat zyada hai, contrast thora kam karo.')
    if dark_pct > 35:
        tips.append('Shadows bohat zyada hain - CLAHE ya brightness se detail wapas lao.')
    if bright_pct > 25:
        tips.append('Highlights burn ho rahe hain - brightness kam karo.')
    if not face_found:
        tips.append('Face detect nahi hui - face saaf aur seedha rakho taake smart crop aur skin smooth kaam kare.')
    if not tips:
        tips.append('Zabardast! Photo already viral-ready hai.')

    return {
        'total': total,
        'blur_value': round(blur_value, 1),
        'blur_label': 'Sharp' if is_sharp else 'Blurry',
        'brightness': round(brightness, 1),
        'contrast': round(contrast, 1),
        'sharp_pts': round(sharp_pts, 1),
        'bright_pts': round(bright_pts, 1),
        'contrast_pts': round(contrast_pts, 1),
        'tips': tips,
    }


# --------------------------------------------------------------------------
#  7. MAIN PIPELINE
# --------------------------------------------------------------------------
def process_image(path, raw_options):
    """
    Run the full pipeline on the ORIGINAL file (non-destructive editing - we
    never process an already processed image, so toggles can be switched off).
    Returns dict with image (BGR), alpha (or None), face, scores, steps.
    """
    opts = normalize_options(raw_options)
    img = load_image_bgr(path)
    face = detect_face(img)               # coordinates always refer to the original frame
    original_score = compute_score(img, face['found'])
    steps = []

    if opts['awb']:
        img = auto_white_balance(img)
        steps.append('Auto White Balance (Grey World)')
    if opts['smooth'] and opts['smooth_amount'] > 0:
        img = skin_smooth(img, face, opts['smooth_amount'] / 100.0)
        steps.append(f"Skin Smooth - Bilateral Filter ({opts['smooth_amount']}%)")
    if opts['clahe']:
        img = color_grade(img)
        steps.append('Colour Grading - CLAHE (LAB) + Saturation')
    if opts['look'] in LOOK_FUNCS:
        img = LOOK_FUNCS[opts['look']](img)
        steps.append(f"Colour Look - {opts['look'].title()}")
    if opts['sharpen'] and opts['sharpen_amount'] > 0:
        img = unsharp_mask(img, amount=opts['sharpen_amount'] / 100.0 * 1.2)
        steps.append(f"Sharpening - Unsharp Mask ({opts['sharpen_amount']}%)")
    if opts['brightness'] or opts['contrast']:
        img = adjust_brightness_contrast(img, opts['brightness'], opts['contrast'])
        steps.append(f"Brightness {opts['brightness']:+d} / Contrast {opts['contrast']:+d}")

    alpha, seg_method = None, None
    if opts['bg_mode'] != 'none':
        img, alpha, seg_method = apply_background(img, face, opts['bg_mode'], opts['blur_strength'])
        names = {'blur': 'Portrait Blur (Gaussian)', 'remove': 'Background Removed (PNG)',
                 'studio': 'Studio Grey Background', 'gradient': 'Gradient Background',
                 'scene': 'Blurred Scene Background', 'white': 'White Background'}
        steps.append(f"{names[opts['bg_mode']]} - {seg_method}")

    crop_box = None
    if opts['crop'] != 'none':
        img, alpha, crop_box = smart_crop(img, alpha, face, opts['crop'])
        steps.append(f"Smart Crop {opts['crop']} (Rule of Thirds)")

    score = compute_score(img, face['found'])
    return {'image': img, 'alpha': alpha, 'face': face, 'score': score,
            'original_score': original_score, 'steps': steps, 'options': opts,
            'seg_method': seg_method}


def encode_image(img, alpha=None, quality=92):
    """Encode to bytes: PNG (with alpha channel) when transparent, else JPEG."""
    if alpha is not None:
        bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        bgra[..., 3] = alpha
        ok, buf = cv2.imencode('.png', bgra)
        return buf.tobytes(), 'png'
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes(), 'jpg'
