#!/usr/bin/env python3
"""Negative/alternative checks for the Spotify artist-cleanup family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="q2b7e4c_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.target_song_ids)
    remaining_ids = list(private.remaining_song_ids)

    def remove(models, song_ids):
        for song_id in song_ids:
            record = models.spotify.PlaylistSong.find_one(
                playlist_id=private.playlist_id, song_id=song_id
            )
            assert record is not None
            record.delete()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        remove(models, target_ids[:1])

    def remove_remaining(models, main_user, private_data, public_data):
        remove(models, target_ids)
        remove(models, remaining_ids[:1])

    def edit_playlist(models, main_user, private_data, public_data):
        remove(models, target_ids)
        playlist = models.spotify.Playlist.by_id(private.playlist_id)
        playlist.title = "wrong"
        playlist.save()

    def alternative_valid(models, main_user, private_data, public_data):
        remove(models, list(reversed(target_ids)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "remove_remaining": remove_remaining,
        "edit_playlist": edit_playlist,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL SPOTIFY-ARTIST NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()
