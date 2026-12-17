#!/usr/bin/env python3
"""Negative/alternative checks for the Spotify playlist merge family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="q1c4e7f_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    start = task.model_collection
    source_song_ids = [song.id for song in start.spotify.Playlist.by_id(private.source_playlist_id).songs]
    target_song_ids = [song.id for song in start.spotify.Playlist.by_id(private.target_playlist_id).songs]
    missing_song_ids = [song_id for song_id in source_song_ids if song_id not in target_song_ids]

    def add(models, song_ids):
        for song_id in song_ids:
            if models.spotify.PlaylistSong.find_one(
                playlist_id=private.target_playlist_id, song_id=song_id
            ) is None:
                models.spotify.PlaylistSong.create_save(
                    playlist_id=private.target_playlist_id,
                    song_id=song_id,
                )

    def finish(models, song_ids, delete_source=True):
        add(models, song_ids)
        if delete_source:
            models.spotify.Playlist.by_id(private.source_playlist_id).delete()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        finish(models, missing_song_ids[:1], delete_source=False)

    def keep_source(models, main_user, private_data, public_data):
        finish(models, missing_song_ids, delete_source=False)

    def duplicate_existing(models, main_user, private_data, public_data):
        finish(models, missing_song_ids)
        used = set(source_song_ids) | set(target_song_ids) | set(private.decoy_song_ids)
        extra = next(song for song in models.spotify.Song.all() if song.id not in used)
        models.spotify.PlaylistSong.create_save(
            playlist_id=private.target_playlist_id,
            song_id=extra.id,
        )

    def edit_decoy(models, main_user, private_data, public_data):
        finish(models, missing_song_ids)
        decoy = models.spotify.Playlist.by_id(private.decoy_playlist_id)
        decoy.title = decoy.title + " [wrong]"
        decoy.save()

    def alternative_valid(models, main_user, private_data, public_data):
        finish(models, list(reversed(missing_song_ids)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "keep_source": keep_source,
        "duplicate_existing": duplicate_existing,
        "edit_decoy": edit_decoy,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL SPOTIFY-MERGE NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()
