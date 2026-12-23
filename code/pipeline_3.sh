#!/bin/bash
# side checks, after pipeline_2.sh for men and for women; a step that is finished leaves a mark and is skipped the next time
cd "$(dirname "$0")"; R=$(cd .. && pwd)/
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0; O=${R}out/; W=${R}out_w/
step() { local n=$1; shift; [ -f ${O}done/$n ] && return; echo "== $n $(date +%H:%M)"; python3 "$@" && touch ${O}done/$n; }
women() { local n=$1; shift; [ -f ${W}done/$n ] && return; echo "== women: $n $(date +%H:%M)"; TENNIS_OUT=$W TENNIS_TOUR=w python3 "$@" && touch ${W}done/$n; }
step missing extras.py missing; step rules run_rules.py; women rules run_rules.py; step effects effects.py
step cols2 columns.py LR Tree XGB LGB CAT HGB MLP RF ET EBM; step cols_again columns.py LGB_again MLP_again XGB_again CAT_again LR_again; step cols_refit2 columns.py LGB_s1 LGB_s2 CAT_s1 CAT_s2 MLP_s1 MLP_s2 LR_s1 LR_s2
step transfer2 extras.py transfer; step full run_more.py full; step tune2 extras.py tune
step agreement agreement.py; women agreement agreement.py
# the filmed balls: flights to rows, what models expect, the coach under other assumptions, the language model's shots flown
[ -f film_export.mjs ] && node film_export.mjs && python3 amateur.py && python3 run_amateur.py && node coach_depth.mjs 100 && node gpt_coach.mjs && python3 gpt_eval.py
echo "== all done $(date +%H:%M)"
