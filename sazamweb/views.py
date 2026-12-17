# Create your views here.
# sazamweb/views.py
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_POST

from sazam.utils import TARGET_SR

from .compare import identify, load_clip

MIN_SCORE = 10
MAX_BYTES = 1024 * 1024 * 1024
MAX_SECONDS = 30


def recognize_page(request):
    return render(request, "sazamweb/recognize.html")


@require_POST
def api_recognize(request):
    f = request.FILES.get("clip")
    if f is None:
        return JsonResponse({"error": "No audio received."}, status=400)
    if f.size > MAX_BYTES:
        return JsonResponse({"error": "File too large."}, status=413)
    try:
        clip = load_clip(f.read())
        if clip is not None:
            clip = clip[: MAX_SECONDS * TARGET_SR]
    except Exception:
        return JsonResponse({"error": "Could not decode that audio."}, status=400)

    matches = [m for m in identify(clip, TARGET_SR, 5) if m["score"] >= MIN_SCORE]
    return JsonResponse({"matches": matches})
