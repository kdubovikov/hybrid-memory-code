# Data

| file | contents | used by |
|---|---|---|
| `shared_prompts/*.json` | fixed prompt lists shared by several experiments (fact sources, questions, filler sentences) | `hybridmem`, `experiments/ladders`, `experiments/open_weight` |
| `wikipedia/passive_decay_documents.json` | English Wikipedia passages used as filler in the passive-decay and identity runs | `experiments/identities` |
| `wikipedia/rank_documents.json` | English Wikipedia documents of the read-span and rank experiment | `experiments/identities/read_span_and_rank` |
| `wikipedia/rebuild_articles.json`, `rebuild_articles_dev.json` | English Wikipedia articles used as context in the state-rebuild prompts (scored and development sets) | `experiments/state_rebuild` |
| `sib200/` (not shipped) | SIB-200 TSV files (`Davlan/sib200`, train and dev, for eng_Latn, fra_Latn, deu_Latn, spa_Latn, rus_Cyrl) | `hybridmem/language_classes.py` and the first-token experiments |

Get SIB-200 with `bash scripts/download_sib200.sh` (needs `huggingface-cli` / `hf`, about 30 MB). Set `HYBRIDMEM_DATA`
to use a different folder. Wikipedia text is CC BY-SA 4.0 (see `THIRD_PARTY_NOTICES.md`). The CPU analyses do not
need SIB-200.
