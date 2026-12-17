# ruff: noqa: F403, F405
"""B2 30-family expansion: remove one artist's songs from a playlist.

Entity-filter family.  The playlist is selected by title; only songs whose
artist list contains the named artist are removed.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("q2b7e4c")
class Lq2b7e4c(BaseTaskGenerator):
    """In my Spotify playlist "{playlist_title}", remove every song by the artist "{artist_name}" and keep all other songs unchanged. Do not modify any other playlist."""

    required_apps: tuple[str, ...] = ("spotify",)
    allowed_apps: tuple[str, ...] = ("spotify", "supervisor", "api_docs")
    idea_by: tuple[AUTHOR] = ("harsh",)
    config_by: tuple[AUTHOR] = ("harsh",)
    code_by: tuple[AUTHOR] = ("harsh",)
    config_complete: bool = True
    code_complete: bool = True
    review_complete: bool = True
    difficulty: int = 2
    deprecated: bool = False
    return_on_yield: bool = False
    parameters: Munch[str, list[Any]] = Munch()

    def _setup(
        self,
        main_user: MainUser,
        models: ModelCollection,
        apis: ApiCollection,
        create: Creator,
        pm: Munch[str, SearchParameter],
        data: TaskData,
    ) -> Iterator[SetupResult]:
        """Create a playlist containing two target-artist songs and decoys."""
        spotify_user = models.spotify.User.find_from(main_user)
        if spotify_user is None:
            yield Fail(1)
            return
        artists = list(models.spotify.Artist.all())
        target_artist = None
        for artist in artists:
            songs = [
                song
                for song in models.spotify.Song.all()
                if artist.id in (song.artist_ids or [])
            ]
            if len(songs) >= 2:
                target_artist = artist
                target_songs = songs[:2]
                break
        if target_artist is None:
            yield Fail(2)
            return
        target_ids = {song.id for song in target_songs}
        other_songs = [
            song for song in models.spotify.Song.all() if song.id not in target_ids
        ][:2]
        if not other_songs:
            yield Fail(3)
            return
        title = f"msh-artist-cleanup-{random.randint(1000, 9999)}"
        playlist = apis.spotify.create_playlist(
            title=title,
            access_token=apis.spotify.access_token_from(spotify_user),
        )
        all_songs = target_songs + other_songs
        for song in all_songs:
            apis.spotify.add_song_to_playlist(
                playlist_id=playlist["playlist_id"],
                song_id=song.id,
                access_token=apis.spotify.access_token_from(spotify_user),
            )
        data.public = Munch(playlist_title=title, artist_name=target_artist.name)
        data.private = Munch(
            playlist_id=playlist["playlist_id"],
            target_song_ids=[song.id for song in target_songs],
            remaining_song_ids=[song.id for song in other_songs],
        )
        data.instruction_template = (
            'In my Spotify playlist "{playlist_title}", remove every song by the '
            'artist "{artist_name}" and keep all other songs unchanged. Do not '
            "modify any other playlist."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find playlist and remove only songs by the named artist."""
        access_token = apis.spotify.access_token_from(main_user)
        playlists = find_all_from_pages(
            apis.spotify.show_playlist_library,
            page_limit=20,
            access_token=access_token,
        )
        playlist = next(p for p in playlists if p["title"] == public_data.playlist_title)
        details = apis.spotify.show_playlist(
            playlist_id=playlist["playlist_id"],
            access_token=access_token,
        )
        for song in details["songs"]:
            if any(
                artist["name"] == public_data.artist_name
                for artist in song.get("artists", [])
            ):
                apis.spotify.remove_song_from_playlist(
                    playlist_id=playlist["playlist_id"],
                    song_id=song["id"],
                    access_token=access_token,
                )
        return None

    def evaluation(
        self,
        test: TestTracker,
        public_data: Munch,
        private_data: Munch,
        main_user: MainUser,
        models: ModelCollectionPair,
        ground_truth_answer: AnswerType,
        predicted_answer: AnswerType,
    ) -> None:
        # assert only playlist-song links changed.
        test.case(
            models.changed_model_names(),
            "all in",
            ["spotify.PlaylistSong"],
        )
        added, updated, removed = models.changed_records("spotify.PlaylistSong")
        test.case(len(added), "==", 0)
        test.case(len(updated), "==", 0)
        test.case(
            set_of(removed, "song_id"),
            "==",
            set(private_data.target_song_ids),
        )
        # assert remaining songs exact.
        playlist = models.end.spotify.Playlist.by_id(private_data.playlist_id)
        test.case(
            sorted(song.id for song in playlist.songs),
            "==",
            sorted(private_data.remaining_song_ids),
        )
