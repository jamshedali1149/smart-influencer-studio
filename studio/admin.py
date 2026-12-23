from django.contrib import admin
from .models import UploadedImage


@admin.register(UploadedImage)
class UploadedImageAdmin(admin.ModelAdmin):
    list_display = ('id', 'preset_used', 'score', 'face_found', 'created_at')
    list_filter = ('preset_used', 'face_found')
