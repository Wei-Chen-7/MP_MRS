#!/usr/bin/env bash
# From a fresh clone to every figure.
#   bash make_all.sh           figures from the tables in results/, download included (about 2 minutes)
#   bash make_all.sh full      first compute every table again from the spectra (about 2.5 hours on 4 cores)
#   bash make_all.sh checks    run every check (about 4 hours on 4 cores)
set -euo pipefail
cd "$(dirname "$0")"

[ -d .venv ] || bash setup.sh
source .venv/bin/activate
python download_data.py

case "${1:-figures}" in
full)
    python fit_all.py                       # least squares: methods A and B
    for v in no_shifts knots_0.24 knots_0.8; do python fit_all.py $v; done
    python fit_nuts.py                      # the full posterior: method C
    python repair.py                        # learn from the other experiments: D, E, and G in part
    rm -f results/fits_stress.csv results/nuts_stress.csv
    ;;
checks)
    python check_reader.py                  # every file can be read
    python check_model.py                   # a simulated spectrum comes back
    python check_gains.py                   # the gains of the paper of the data
    python coverage.py                      # the statistics, on numbers with known answers
    python conformal.py                     # the conformal method, on simulated groups
    python check_simulated.py 1000          # least squares has the right coverage on simulated spectra
    python check_after.py                   # the gain may wait until after the fit
    python check_nuts.py 200                # NUTS has the right coverage on simulated spectra
    python check_worst.py                   # the NUTS runs that look worst, sampled again
    python check_repair.py                  # the repairs, on simulated experiments
    exit
    ;;
esac

python score_all.py                         # coverage, width, score -> results/
python rivals.py                            # two simple rivals of the repairs (added after the results)
python explore_errors.py                    # what the errors look like (slope and offset), no method uses it
python stress.py                            # the stress set (fits it if its tables are not there)
for figure in fig_literature fig_noise fig_e3 fig_coverage fig_why fig_repair fig_stress; do python $figure.py; done
