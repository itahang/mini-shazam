from django.urls import path

from . import views

urlpatterns = [
    path("", views.recognize_page, name="main"),
    path("api/recognize/", views.api_recognize, name="api_recognize"),
]
