# Harness source provenance

- `f3a331d:research/solver-mandatory-corpus/run.py`: first 188 cases, SHA256 `78ac3423060e18ac36e83cd312737fb0ff9979b9dd6387931d7fd3a50db525fc`.
- `10e1f6a:research/solver-mandatory-corpus/run.py`: initial cross-pair campaign, SHA256 `decfdcbc6203d84e33fc60bcbf3fe37b7f4bd89f1fc958fc4ad8e0106b8e0593`.
- [Checkpoint revision before deadline correction](d85c152994ff0e9167ce6fa7ae5ca92cb3f8ebc467a2a5c2a086d59860056880.txt): exact bytes of the intermediate harness used by eight case workers. It adds incremental checkpoints and phase recording. The filename is its verified SHA256.
- [Deadline-corrected replay revision](b9097f7a9948508c5dc61ecb0a9268bddcb0b29ceb46021cee5f8e37495a61b8.txt): SHA256 `b9097f7a9948508c5dc61ecb0a9268bddcb0b29ceb46021cee5f8e37495a61b8`.
- The final `run.py` additionally fixes nonlinear row scales at the common anchor. `shared_scale_checks.json` reapplies those scales to previously saved candidates; no verdict changed in the 108 affected final-point checks.

The text archive is provenance rather than an alternate entry point. Copy it to the original harness path to run that historical revision. All revisions use identical production library sources and numerical gates. Resource/overrun replays retain their aborted initial campaign in the final case record.
