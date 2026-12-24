#!/usr/bin/env bash
# Re-run every CPU analysis on the saved outputs and check that each output is reproduced byte for byte.
# Main experiments write into results/ in place (git then shows any change); state-rebuild analyses write to work/rerun/
# and are compared with the shipped analysis files.  The analyses are independent of each other, so JOBS of them run at
# the same time (default: 8, or the number of cores if smaller).  Total: about 6 minutes with 8 jobs, 25 minutes with JOBS=1.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-0}"   # deterministic PDF metadata for the figure
OUT=work/rerun; mkdir -p "$OUT"
JOBS="${JOBS:-$(( $(nproc 2>/dev/null || echo 1) < 8 ? $(nproc 2>/dev/null || echo 1) : 8 ))}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"   # one core per job
FAILED="$OUT/failed.txt"; : > "$FAILED"
slot() { while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done; }
md5() { md5sum < "$1" | cut -c1-10; }
report() {  # report <name> <expected md5> <file> <seconds>
  local got; got=$(md5 "$3")
  if [ "$got" = "$2" ]; then echo "same  $1  $3  ($4 s)"; else echo "DIFF  $1  $3  expected $2 got $got"; echo "$1" >> "$FAILED"; fi
}
run_one() {  # run_one <name> <expected md5> <output file> <command...>
  local name=$1 want=$2 file=$3 t0=$SECONDS; shift 3
  if "$@" > "$OUT/$name.log" 2>&1; then report "$name" "$want" "$file" $((SECONDS - t0)); else echo "FAIL  $name (see $OUT/$name.log)"; echo "$name" >> "$FAILED"; fi
}
check() {  # check <name> <shipped file> <rerun file or "-" (written in place)> <command...>
  local name=$1 shipped=$2 rerun=$3 want; shift 3; want=$(md5 "$shipped")
  [ "$rerun" = "-" ] && rerun=$shipped
  slot; run_one "$name" "$want" "$rerun" "$@" &
}
# Section 4 / Appendix B
check ladders_deltarule results/masked_state_swap_deltarule/an_scored.json - $PY -m experiments.ladders.masked_state_swap_deltarule.analyze scored
check ladders_diagonal  results/masked_state_swap_diagonal/an_scored.json  - $PY -m experiments.ladders.masked_state_swap_diagonal.analyze scored
check ladders_pilot     results/masked_state_swap_pilot/an_scored.json     - $PY -m experiments.ladders.masked_state_swap_pilot.analyze scored
check raw_margins       results/amplitude_and_conv_checks/rawtab.json      - $PY -m experiments.ladders.amplitude_and_conv_checks.raw_margins_table
check conv_window       results/amplitude_and_conv_checks/an_conv.json     - $PY -m experiments.ladders.amplitude_and_conv_checks.analyze_conv_window
# Section 5 / Appendix C
check first_token_routing     results/first_token_routing/an_scored.json     - $PY -m experiments.open_weight.first_token_routing.analyze score results/first_token_routing olmo_base olmo_sft q4_base q4_chat q9_chat
check intermediate_properties results/intermediate_properties/an_scored.json - $PY -m experiments.open_weight.intermediate_properties.analyze score results/intermediate_properties olmo_base olmo_sft q4_base q4_chat q9_chat
check reply_token_test        results/reply_token_test/an_scored.json        - $PY -m experiments.open_weight.reply_token_test.analyze score results/reply_token_test q4_chat olmo_sft
check repetition_test         results/repetition_test/an_scored.json         - $PY -m experiments.open_weight.repetition_test.analyze score results/repetition_test olmo qwen
check generation_patching     results/generation_patching/an_h2h.json        - $PY -m experiments.open_weight.generation_patching.analyze score results/generation_patching q4_chat q9_chat olmo_sft
check persona                 results/retrieval_and_persona/an_pers.json     - $PY -m experiments.open_weight.retrieval_and_persona.analyze pers results/retrieval_and_persona q4_chat q9_chat olmo_sft
check retrieval               results/retrieval_and_persona/an_copy.json     - $PY -m experiments.open_weight.retrieval_and_persona.analyze copy results/retrieval_and_persona q4_chat q9_chat olmo_sft
check noise_diag_d1           results/noise_diagnostics/an_ns_d1.json        - $PY -m experiments.open_weight.noise_diagnostics.analyze results/noise_diagnostics d1
check noise_diag_d2           results/noise_diagnostics/an_ns_d2.json        - $PY -m experiments.open_weight.noise_diagnostics.analyze results/noise_diagnostics d2
# Appendix A
for d in d1 d2; do
  check edit_identity_$d results/edit_identity/an_$d.json - $PY -m experiments.identities.edit_identity.analyze --dir results/edit_identity --draw $d --arch g13,olmo
done
for m in main pilot; do   # main is the longest single analysis (about 3 min), pilot 30 s
  check rank_$m results/read_span_and_rank/an_$m.json - $PY -m experiments.identities.read_span_and_rank.analyze $m
done
F=results/frozen_network
for m in 4 9; do for n in 1 2; do
  for pair in frde ende; do check frozen_lang${m}_n${n}_$pair $F/lang${m}_n$n.json.$pair.an.json - $PY -m experiments.identities.frozen_network.analyze draw $F/lang${m}_n$n.json $pair; done
  check frozen_lists${m}_n$n $F/lists${m}_n$n.json.lists.an.json - $PY -m experiments.identities.frozen_network.analyze draw $F/lists${m}_n$n.json lists
done; done
for d in 1 2; do for v in lang fact; do
  check frozen_mamba_d${d}_$v $F/mamba_d$d.json.$v.an.json - $PY -m experiments.identities.frozen_network.analyze mamba $F/mamba_d$d.json $v
done; done
# tab:storage (effective attention) and the topic contrast
for k in deltarule diagonal pilot; do
  check storage_$k results/masked_state_swap_$k/an_ea.json - $PY -m experiments.ladders.masked_state_swap_$k.analyze ea
done
check topic_contrast results/masked_state_swap_diagonal/an_posthoc.json - $PY -m experiments.ladders.masked_state_swap_diagonal.posthoc
# Section 5.1 / Appendix D (flat imports: run as files)
SR=results/state_rebuild
rb() { local name=$1 run=$2 shipped=$3 rerun=$4; shift 4; check "$name" "$shipped" "$rerun" env REBUILD_RUN_DIR=$SR/$run "$@"; }
rb tail_replay       tail_replay       $SR/tail_replay/analysis/analysis_final.json            $OUT/tr_final.json  $PY experiments/state_rebuild/analyze_tail_replay.py $SR/tail_replay/results $OUT/tr_final.json
rb tail_replay_draw3 tail_replay_draw3 $SR/tail_replay_draw3/analysis/analysis_rep3.json       $OUT/rep3.json      $PY experiments/state_rebuild/analyze_tail_replay_draw3.py $SR/tail_replay_draw3/results $OUT/rep3.json
rb tail_replay_pooled tail_replay_large $SR/tail_replay_large/analysis/analysis_scale_final.json $OUT/scale_final.json $PY experiments/state_rebuild/analyze_tail_replay_pooled.py $OUT/scale_final.json
rb donor_and_recent  tail_replay_large $SR/tail_replay_large/analysis/posthoc_tables_final.json $OUT/posthoc_tables.json $PY experiments/state_rebuild/analyze_donor_and_recent_tokens.py $OUT/posthoc_tables.json
rb tail_replay_draw4 tail_replay_draw4 $SR/tail_replay_draw4/analysis/analysis_rep4.json       $OUT/rep4.json      $PY experiments/state_rebuild/analyze_tail_replay_draw4.py $SR/tail_replay_draw4/results $OUT/rep4.json
rb gate_spans        gate_spans        $SR/gate_spans/analysis/gatefront_results.json          $OUT/gatefront_results.json $PY experiments/state_rebuild/analyze_gate_spans.py $SR/gate_spans/results $OUT/gatefront
rb gate_spans_draw2  gate_spans_draw2  $SR/gate_spans_draw2/analysis/gfr_results.json          $OUT/gfr_results.json $PY experiments/state_rebuild/analyze_gate_spans_draw2.py $SR/gate_spans_draw2/results $OUT/gfr --old $SR/gate_spans/results
rb secret_code       secret_code       $SR/secret_code/analysis/analysis_final.json            $OUT/guard.json     $PY experiments/state_rebuild/analyze_secret_code.py --results $SR/secret_code/results --out $OUT/guard
rb secret_code_w1    secret_code_w1    $SR/secret_code_w1/analysis/analysis_main.json          $OUT/guardm.json    $PY experiments/state_rebuild/analyze_secret_code_w1.py --resA $SR/secret_code_w1/results/A --resB $SR/secret_code_w1/results/B --wording $SR/secret_code_w1/wording_frozen.json --out $OUT/guardm
rb secret_code_draw2 secret_code_draw2 $SR/secret_code_draw2/analysis_rep131.json              $OUT/rep131.json    $PY experiments/state_rebuild/analyze_secret_code_draw2.py --run1 $SR/secret_code/results --run2 $SR/secret_code_draw2/results --out $OUT/rep131
rb qwen38_draw5      qwen38_draw5      $SR/qwen38_draw5/analysis/final_r5.json                 $OUT/final_r5.json  $PY experiments/state_rebuild/analyze_qwen38_draw5.py $OUT/final_r5.json
rb conversation_settings_draw3 conversation_settings_draw3 $SR/conversation_settings_draw3/analysis/rep3.json $OUT/rp_rep3.json $PY experiments/state_rebuild/analyze_conversation_settings_draw3.py $SR/conversation_settings_draw3/results $OUT/rp_rep3
rb qwen38_and_masking qwen38_and_masking $SR/qwen38_and_masking/analysis/final.json            $OUT/relay_final.json $PY experiments/state_rebuild/analyze_qwen38_and_masking.py $OUT/relay_final.json
rb conversation_settings conversation_settings $SR/conversation_settings/analysis/analysis_final.json $OUT/rp.json $PY experiments/state_rebuild/analyze_conversation_settings.py $SR/conversation_settings/results $OUT/rp
check short_prompt_27b results/short_prompt_27b/analysis.txt $OUT/short_prompt_27b.log $PY -m experiments.open_weight.short_prompt_27b.analyze verdict results/short_prompt_27b/articles_1k results/short_prompt_27b/dictionary
wait
# independent recomputations; they also read the analysis outputs above, so they start when those are finished
check audit_generation results/audits/h2h_recompute.txt - $PY -m experiments.open_weight.audits.audit_generation_patching
check audit_retrieval_persona results/audits/s2_recompute.txt - $PY -m experiments.open_weight.audits.audit_retrieval_and_persona
for d in d1 d2; do   # prints "ALL MATCH" when the recomputation agrees with an_ns_<draw>.json
  slot; { $PY -m experiments.open_weight.noise_diagnostics.check results/noise_diagnostics $d > "$OUT/noise_check_$d.log" 2>&1 && grep -q "ALL MATCH" "$OUT/noise_check_$d.log" \
    && echo "same  noise_check_$d  (recomputation agrees)" || { echo "DIFF  noise_check_$d (see $OUT/noise_check_$d.log)"; echo "noise_check_$d" >> "$FAILED"; }; } &
done
wait
# tables and figure (they read the analysis outputs above); compared with the paper's tables in tests/expected_tables
$PY scripts/make_tables.py > "$OUT/make_tables.log" 2>&1 || { echo "FAIL  make_tables"; echo make_tables >> "$FAILED"; }
$PY scripts/make_rebuild_tables.py > "$OUT/make_rebuild_tables.log" 2>&1 || { echo "FAIL  make_rebuild_tables"; echo make_rebuild_tables >> "$FAILED"; }
for t in tests/expected_tables/T*.md; do
  n=$(basename "$t")
  if diff -q <(grep -v '^<!-- sources:' "$t") <(grep -v '^<!-- sources:' "results/tables/$n") > /dev/null; then echo "same  results/tables/$n"; else echo "DIFF  results/tables/$n"; echo "$n" >> "$FAILED"; fi
done
$PY scripts/make_figure_ladders.py > "$OUT/make_figure.log" 2>&1 && echo "made  results/figures/fig_ladders.pdf" || { echo "FAIL  make_figure_ladders"; echo make_figure >> "$FAILED"; }
if [ -s "$FAILED" ]; then echo "FAILED: $(tr '\n' ' ' < "$FAILED")"; exit 1; fi
echo "all outputs reproduced"
