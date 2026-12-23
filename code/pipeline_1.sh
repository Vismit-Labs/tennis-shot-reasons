#!/bin/bash
# from the charts to the scores of all models; TENNIS_OUT and TENNIS_TOUR choose men (default) or women
cd "$(dirname "$0")"; R=$(cd .. && pwd)/
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
O=${TENNIS_OUT:-${R}out/}; N=${NICE:-0}
room() { while [ "$(free -m | awk 'NR==2{print $7}')" -lt "$1" ]; do sleep 10; done; }      # waits until there is enough memory
echo "== charts $(date +%H:%M)"; [ -f ${O}pred/.ready ] || { room 3500; nice -n $N python3 parse_charts.py && nice -n $N python3 features.py > ${O}features.txt && nice -n $N python3 prep.py && mkdir -p ${O}pred ${O}fit && touch ${O}pred/.ready; }
echo "== scores $(date +%H:%M)"; for m in Shares Table Markov NB LR Tree MLP LGB XGB CAT HGB GRU RF ET KNN TRF EBM; do [ -f ${O}pred/$m.json ] || { room 3500; nice -n $N python3 run_a1.py $m; }; done
room 3000; nice -n $N python3 eval_a1.py; nice -n $N python3 facts.py
echo "== scores done $(date +%H:%M)"
