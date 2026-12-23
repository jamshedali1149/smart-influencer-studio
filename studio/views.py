import json
import os

import cv2

from django.conf import settings
from django.contrib import messages
from django.core.files.base import ContentFile
from django.http import FileResponse, Http404, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .models import UploadedImage
from .utils import image_processing as dip


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _session_key(request):
    """Each visitor gets a session id; used to show only THEIR history."""
    if not request.session.session_key:
        request.session.create()
    return request.session.session_key


def _own_image_or_404(request, pk):
    return get_object_or_404(UploadedImage, pk=pk, session_key=_session_key(request))


# ---------------------------------------------------------------------------
# 1. Upload (home) page
# ---------------------------------------------------------------------------
def upload_view(request):
    key = _session_key(request)
    if request.method == 'POST':
        f = request.FILES.get('image')
        if not f:
            messages.error(request, 'Please choose an image first.')
            return redirect('home')
        ext = os.path.splitext(f.name)[1].lower()
        if ext not in settings.ALLOWED_EXTENSIONS:
            messages.error(request, 'Only JPG, PNG, WEBP or BMP images are allowed.')
            return redirect('home')
        if f.size > settings.MAX_UPLOAD_MB * 1024 * 1024:
            messages.error(request, f'Image is too large (max {settings.MAX_UPLOAD_MB} MB).')
            return redirect('home')

        obj = UploadedImage.objects.create(original_image=f, session_key=key)
        try:
            # MODULE 1 - face detection happens right at upload time
            img = dip.load_image_bgr(obj.original_image.path)
            face = dip.detect_face(img)
            obj.face_found = face['found']
            obj.face_confidence = face['confidence']
            data, _ = dip.encode_image(dip.draw_face_box(img, face), None, 88)
            obj.face_preview.save(f'face_{obj.pk}.jpg', ContentFile(data), save=False)
            obj.save()
        except Exception:
            obj.delete()
            messages.error(request, 'This file could not be read as an image. Try another one.')
            return redirect('home')
        return redirect('result', pk=obj.pk)

    recent = UploadedImage.objects.filter(session_key=key).exclude(processed_image='')[:4]
    return render(request, 'studio/home.html', {'recent': recent, 'presets': list(dip.PRESETS)})


# ---------------------------------------------------------------------------
# 2. Result / editor page
# ---------------------------------------------------------------------------
def result_view(request, pk):
    obj = _own_image_or_404(request, pk)
    try:
        saved = json.loads(obj.settings_json or '{}')
    except ValueError:
        saved = {}
    analysis = None
    if obj.processed_image:
        # re-analyse the saved processed image (Laplacian + histogram) for the score panel
        saved_img = cv2.imread(obj.processed_image.path, cv2.IMREAD_COLOR)
        if saved_img is not None:
            analysis = dip.compute_score(saved_img, obj.face_found)
    ctx = {
        'analysis': analysis,
        'obj': obj,
        'presets': dip.PRESETS,
        'default_options': dip.DEFAULT_OPTIONS,
        'options': dip.normalize_options(saved) if saved else dict(dip.DEFAULT_OPTIONS),
        'face_confidence_pct': round(obj.face_confidence * 100, 1),
    }
    return render(request, 'studio/result.html', ctx)


# ---------------------------------------------------------------------------
# 3. Processing endpoint (AJAX, returns JSON)
# ---------------------------------------------------------------------------
@require_POST
def process_view(request, pk):
    obj = _own_image_or_404(request, pk)
    try:
        payload = json.loads(request.body.decode('utf-8') or '{}')
    except ValueError:
        return JsonResponse({'ok': False, 'error': 'Invalid request.'}, status=400)

    preset = payload.get('preset')
    preset = preset if preset in dip.PRESETS else 'Custom'

    try:
        result = dip.process_image(obj.original_image.path, payload.get('options'))
    except Exception as exc:  # never crash the UI
        return JsonResponse({'ok': False, 'error': f'Processing failed: {exc}'}, status=500)

    data, ext = dip.encode_image(result['image'], result['alpha'])
    if obj.processed_image:
        obj.processed_image.delete(save=False)
    obj.processed_image.save(f'result_{obj.pk}.{ext}', ContentFile(data), save=False)

    face = result['face']
    obj.preset_used = preset
    obj.score = result['score']['total']
    obj.face_found = face['found']
    obj.face_confidence = face['confidence']
    obj.settings_json = json.dumps(result['options'])
    obj.save()

    return JsonResponse({
        'ok': True,
        'processed_url': obj.processed_image.url,
        'download_url': f'/download/{obj.pk}/',
        'transparent': result['alpha'] is not None,
        'preset': preset,
        'steps': result['steps'],
        'face': {'found': face['found'], 'confidence': round(face['confidence'] * 100, 1),
                 'method': face['method'], 'count': face['count']},
        'score': result['score'],
        'original_score': result['original_score'],
    })


# ---------------------------------------------------------------------------
# 4. History / download / delete / about
# ---------------------------------------------------------------------------
def history_view(request):
    items = UploadedImage.objects.filter(session_key=_session_key(request))
    return render(request, 'studio/history.html', {'items': items})


def download_view(request, pk):
    obj = _own_image_or_404(request, pk)
    if not obj.processed_image:
        raise Http404('This image has not been processed yet.')
    ext = os.path.splitext(obj.processed_image.name)[1]
    return FileResponse(obj.processed_image.open('rb'), as_attachment=True,
                        filename=f'smart-influencer-{obj.pk}{ext}')


@require_POST
def delete_view(request, pk):
    obj = _own_image_or_404(request, pk)
    for field in (obj.original_image, obj.processed_image, obj.face_preview):
        if field:
            field.delete(save=False)
    obj.delete()
    messages.success(request, 'Image deleted.')
    return redirect('history')


def about_view(request):
    return render(request, 'studio/about.html')
