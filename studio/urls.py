from django.urls import path
from . import views

urlpatterns = [
    path('', views.upload_view, name='home'),
    path('result/<int:pk>/', views.result_view, name='result'),
    path('process/<int:pk>/', views.process_view, name='process'),
    path('history/', views.history_view, name='history'),
    path('download/<int:pk>/', views.download_view, name='download'),
    path('delete/<int:pk>/', views.delete_view, name='delete'),
    path('about/', views.about_view, name='about'),
]
