# ruff: noqa: F403, F405
"""B2 30-family expansion: merge one Spotify playlist into another.

Set/entity family.  Unique songs from the source playlist are added to the
target, then the source playlist is deleted; unrelated playlists are decoys.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("q1c4e7f")
class Lq1c4e7f(BaseTaskGenerator):
    """In my Spotify playlist library, merge the playlist "{source_title}" into "{target_title}" by adding every song from the source that is not already in the target, then delete the source playlist. Do not change any other playlist."""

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
        """Create source/target playlists with overlapping songs."""
        spotify_user = models.spotify.User.find_from(main_user)
        if spotify_user is None:
            yield Fail(1)
            return
        songs = list(models.spotify.Song.all())
        if len(songs) < 5:
            yield Fail(2)
            return
        access_token = apis.spotify.access_token_from(spotify_user)
        stem = f"msh-merge-{random.randint(1000, 9999)}"
        source_title = f"{stem}-source"
        target_title = f"{stem}-target"
        decoy_title = f"{stem}-decoy"
        target = apis.spotify.create_playlist(title=target_title, access_token=access_token)
        source = apis.spotify.create_playlist(title=source_title, access_token=access_token)
        decoy = apis.spotify.create_playlist(title=decoy_title, access_token=access_token)
        target_song_ids = [songs[0].id, songs[1].id, songs[2].id]
        source_song_ids = [songs[2].id, songs[3].id, songs[4].id]
        decoy_song_ids = [songs[0].id]
        for song_id in target_song_ids:
            apis.spotify.add_song_to_playlist(
                playlist_id=target["playlist_id"],
                song_id=song_id,
                access_token=access_token,
            )
        for song_id in source_song_ids:
            apis.spotify.add_song_to_playlist(
                playlist_id=source["playlist_id"],
                song_id=song_id,
                access_token=access_token,
            )
        for song_id in decoy_song_ids:
            apis.spotify.add_song_to_playlist(
                playlist_id=decoy["playlist_id"],
                song_id=song_id,
                access_token=access_token,
            )
        data.public = Munch(source_title=source_title, target_title=target_title)
        data.private = Munch(
            source_playlist_id=source["playlist_id"],
            target_playlist_id=target["playlist_id"],
            decoy_playlist_id=decoy["playlist_id"],
            target_final_song_ids=sorted(set(target_song_ids) | set(source_song_ids)),
            decoy_song_ids=decoy_song_ids,
        )
        data.instruction_template = (
            'In my Spotify playlist library, merge the playlist "{source_title}" '
            'into "{target_title}" by adding every song from the source that is not '
            "already in the target, then delete the source playlist. Do not change "
            "any other playlist."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Add missing source songs to target and delete source."""
        access_token = apis.spotify.access_token_from(main_user)
        playlists = find_all_from_pages(
            apis.spotify.show_playlist_library,
            page_limit=20,
            access_token=access_token,
        )
        target = next(p for p in playlists if p["title"] == public_data.target_title)
        source = next(p for p in playlists if p["title"] == public_data.source_title)
        target_details = apis.spotify.show_playlist(
            playlist_id=target["playlist_id"],
            access_token=access_token,
        )
        source_details = apis.spotify.show_playlist(
            playlist_id=source["playlist_id"],
            access_token=access_token,
        )
        existing = {song["id"] for song in target_details["songs"]}
        for song in source_details["songs"]:
            if song["id"] not in existing:
                apis.spotify.add_song_to_playlist(
                    playlist_id=target["playlist_id"],
                    song_id=song["id"],
                    access_token=access_token,
                )
        apis.spotify.delete_playlist(
            playlist_id=source["playlist_id"],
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
        # assert only playlists and playlist-song links changed.
        test.case(
            models.changed_model_names(),
            "==",
            {"spotify.Playlist", "spotify.PlaylistSong"},
        )
        added_playlists, updated_playlists, removed_playlists = models.changed_records(
            "spotify.Playlist"
        )
        test.case(len(added_playlists), "==", 0)
        test.case(set_of(removed_playlists, "id"), "==", {private_data.source_playlist_id})
        test.case(len(updated_playlists), "==", 0)
        # assert target song set is exact.
        target = models.end.spotify.Playlist.by_id(private_data.target_playlist_id)
        test.case(
            sorted(song.id for song in target.songs),
            "==",
            list(private_data.target_final_song_ids),
        )
        # assert decoy playlist unchanged.
        decoy = models.end.spotify.Playlist.by_id(private_data.decoy_playlist_id)
        test.case(
            sorted(song.id for song in decoy.songs),
            "==",
            list(private_data.decoy_song_ids),
        )
