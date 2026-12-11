import asyncio

from django.core.management.base import BaseCommand

from sazam import utils

folder_path = "/sazam/songs"
async def main():
    files = utils.get_files(folder_path)
    sem = asyncio.Semaphore(8)
    songs = await asyncio.gather(*(utils.open_song(f,sem) for f in files))
    
    for song in songs:
        print(song.model_dump_json())


# if __name__ == "__main__":
#     asyncio.run(main())

class Command(BaseCommand):
    def handle(self, *args, **options):
        asyncio.run(main())