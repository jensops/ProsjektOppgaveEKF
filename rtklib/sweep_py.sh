#!/bin/bash
# bruk: sweep_py.sh "navn|set1 set2 ..." ...   - kjorer hver variant pa alle tre telefoner, maks 11 parallelt
T=2020-12-10-22-52-us-ca-sjc-c
n=0
for spec in "$@"; do
  name=${spec%%|*}; sets=${spec#*|}
  for p in pixel5 pixel4 mi8; do
    eval python rtklib/run_py.py $name --phone $p --set $sets > /dev/null 2>&1 &
    n=$((n+1)); if [ $((n%11)) -eq 0 ]; then wait; fi
  done
done
wait
printf "%-22s %8s %8s %8s %8s\n" variant pixel5 pixel4 mi8 snitt
for spec in "$@"; do
  name=${spec%%|*}; line=""; 
  for p in pixel5 pixel4 mi8; do s=$(python rtklib_eval.py $T $p --pos rtklib/pyruns/$name/$p.pos 2>/dev/null | tail -1 | grep -o "score= *[0-9.]*" | grep -o "[0-9.]*$"); line="$line $s"; done
  echo "$name $line" | awk '{printf "%-22s %8s %8s %8s %8.2f\n",$1,$2,$3,$4,($2+$3+$4)/3}'
done
