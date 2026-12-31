#!/bin/bash
# Run every example on the doraemon production at S3DF (develop container).
#   bash examples/doraemon/run_examples.sh [wire|pixel]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
RO=${1:-wire}
singularity exec -B /sdf,/lscratch /sdf/group/neutrino/images/develop.sif bash -c "
set -euo pipefail
export PYTHONPATH=$REPO/src:$HERE
cd $HERE
for ex in step_labl hits_labl step_hits_labl keypoints no_labl light; do
  echo \"===== \$ex ($RO)\"
  python \$ex.py $RO
done
if [ $RO = wire ]; then
  echo \"===== sensor_noise\"
  python sensor_noise.py
fi
if [ $RO = pixel ]; then
  echo \"===== sensor_labl\"
  python sensor_labl.py
fi"
