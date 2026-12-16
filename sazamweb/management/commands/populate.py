import asyncio

from django.core.management.base import BaseCommand

from sazam import utils
from sazamweb.models import *

folder_path = "/sazam/songs"
async def main():
    files = utils.get_files(folder_path)
    sem = asyncio.Semaphore(8)
    results = await asyncio.gather(*(utils.fingerprint_song(f, sem) for f in files))
    return dict(zip(files, results)) 
    
    

class Command(BaseCommand):
    def handle(self, *args, **options):
        asyncio.run(main())