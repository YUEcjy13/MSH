import sys
from msh.artifacts import ArtifactStore, RunManifest, config_hash
store = ArtifactStore(sys.argv[1]); run_id = sys.argv[2]
manifest = RunManifest(run_id=run_id, description="B2 MSH smoke round", config_hash=config_hash({"split": "b2"}))
store.run_dir(run_id).mkdir(parents=True, exist_ok=False)
store.write_json(run_id, "manifest.json", manifest.to_dict())
