#!/bin/bash
# everything after the scores, each step in its own process; a step that is finished leaves a mark and is skipped the next time
cd "$(dirname "$0")"; R=$(cd .. && pwd)/
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
O=${TENNIS_OUT:-${R}out/}; N=${NICE:-0}; mkdir -p ${O}done
room() { while [ "$(free -m | awk 'NR==2{print $7}')" -lt "$1" ]; do sleep 10; done; }
step() { local n=$1; shift; [ -f ${O}done/$n ] && return; echo "== $n $(date +%H:%M)"; room 3300; nice -n $N python3 "$@" && touch ${O}done/$n; }
while [ ! -f ${O}facts.json ] || pgrep -f "run_a1.py|eval_a1.py|facts.py" > /dev/null && [ ! -f ${O}done/go ]; do sleep 10; done; touch ${O}done/go
if [ -z "$TENNIS_TOUR" ]; then
  step strangers run_more.py strangers; step which_stroke run_more.py stroke
  for m in Table Markov LR Tree XGB LGB CAT HGB MLP GRU TRF NB RF ET EBM KNN; do step reasons_$m run_reasons.py $m; done
  step again run_reasons.py again LR XGB LGB CAT MLP GRU TRF
  step value run_value.py; step depth run_depth.py; step amateur_table amateur.py; step amateur run_amateur.py
  step players_choice run_players.py choice; step players_best run_players.py best
  step truth truth.py; step ablate run_more.py ablate; step seeds run_more.py seeds; step own run_more.py own
  for m in LGB_s1 LGB_s2 CAT_s1 CAT_s2 MLP_s1 MLP_s2 GRU_s1 GRU_s2 LR_s1 LR_s2; do step reasons_$m run_reasons.py $m; done
  step curve run_more.py curve
else
  for m in LR XGB LGB CAT HGB MLP GRU TRF Tree EBM; do step reasons_$m run_reasons.py $m; done
  step value run_value.py
fi
echo "== all done $(date +%H:%M)"
