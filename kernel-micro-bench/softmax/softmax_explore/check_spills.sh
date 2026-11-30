#!/usr/bin/env bash
# check_spills.sh <object.o> <function...>
# Reports, per function: distinct ymm registers used, and ymm loads/stores to the stack (spills).
obj=$1; shift
for fn in "$@"; do
  body=$(objdump -d --no-show-raw-insn "$obj" | awk -v f="<$fn>:" '$2==f{p=1;next} /^$/{p=0} p')
  nreg=$(grep -o 'ymm[0-9]*' <<<"$body" | sort -u | wc -l)
  spill=$(grep -cE 'ymm[0-9]+.*\(%r[sb]p\)|\(%r[sb]p\).*ymm[0-9]+' <<<"$body")
  printf "%-28s ymm used: %2d   ymm stack accesses: %d\n" "$fn" "$nreg" "$spill"
done
