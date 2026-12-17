from django.db import models
from pydantic import BaseModel, ConfigDict


class ArtistCreate(BaseModel):
    name: str


class ArtistSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    artist_id: int
    name: str


class Artist(models.Model):
    artist_id = models.BigAutoField(primary_key=True)
    name = models.CharField(max_length=100, blank=False, unique=True)

    @staticmethod
    def create(artist: ArtistCreate):
        return Artist.objects.get_or_create(name=artist.name)


class SongCreate(BaseModel):
    artist_id: int
    title: str
    albumname: str = ""
    duration: float


class SongSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    song_id: int
    artist_id: int
    title: str
    albumname: str
    duration: float


class Song(models.Model):
    song_id = models.BigAutoField(primary_key=True)
    artist = models.ForeignKey(Artist, on_delete=models.CASCADE)
    title = models.CharField(max_length=200, blank=False)
    albumname = models.CharField(max_length=200, blank=True)
    duration = models.FloatField(null=False)

    @staticmethod
    def create(data: SongCreate):
        return Song.objects.get_or_create(
            artist_id=data.artist_id,
            title=data.title,
            defaults={
                "albumname": data.albumname,
                "duration": data.duration,
            },
        )


class FingerprintCreate(BaseModel):
    fprints: int
    song_id: int
    anchor_frame: int


class FingerprintSchema(FingerprintCreate):
    model_config = ConfigDict(from_attributes=True)


class Fingerprint(models.Model):
    pk = models.CompositePrimaryKey("fprints", "song", "anchor_frame")

    fprints = models.BigIntegerField(null=False, db_index=True)
    song = models.ForeignKey(Song, on_delete=models.CASCADE, null=False)
    anchor_frame = models.BigIntegerField(null=False)

    @staticmethod
    def create(data: FingerprintCreate):
        return Fingerprint.objects.get_or_create(
            fprints=data.fprints, song_id=data.song_id, anchor_frame=data.anchor_frame
        )
