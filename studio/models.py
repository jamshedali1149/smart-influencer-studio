from django.db import models


class UploadedImage(models.Model):
    """One uploaded photo together with its latest processed version."""

    original_image = models.ImageField(upload_to='originals/')
    processed_image = models.ImageField(upload_to='processed/', blank=True)
    face_preview = models.ImageField(upload_to='faces/', blank=True)
    preset_used = models.CharField(max_length=50, blank=True, default='')
    score = models.FloatField(default=0)            # Viral score out of 100 (processed image)
    face_found = models.BooleanField(default=False)
    face_confidence = models.FloatField(default=0)  # 0..1
    settings_json = models.TextField(blank=True, default='{}')  # last options used
    session_key = models.CharField(max_length=64, blank=True, db_index=True)  # visitor id for history
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'Image #{self.pk} ({self.preset_used or "unprocessed"})'
