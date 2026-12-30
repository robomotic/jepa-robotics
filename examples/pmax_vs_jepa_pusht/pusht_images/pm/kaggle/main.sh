#!/bin/bash
# From a blank Kaggle GPU session to the last result. SMOKE=1 runs every stage in a tiny version.
set -o pipefail; R=/tmp/r; W=/kaggle/working; S=$W/src; L=$W/logs; mkdir -p $R/swm/{datasets,checkpoints/pusht/lewm} $L $W/videos $W/checkpoints; cd $R; say(){ echo "$(date -u +%T) $*" | tee -a $L/main.log; }
export STABLEWM_HOME=$R/swm LEWM_ROOT=$R PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
say START smoke=${SMOKE:-0}; nvidia-smi -L | tee -a $L/main.log
U=https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst; H5=swm/datasets/pusht_expert_train.h5
pip install -q zstandard >/dev/null 2>&1
( curl -sSL --retry 5 $U | tee >(sha256sum > $L/sha) | python -c "import zstandard,sys; zstandard.ZstdDecompressor().copy_stream(sys.stdin.buffer, open('$H5','wb'), read_size=1<<22, write_size=1<<22)" && echo ok > $L/dl_ok ) 2> $L/dl.err & DL=$!
git clone -q https://github.com/lucas-maes/le-wm && git -C le-wm checkout -q 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac || { say FATAL le-wm; exit 1; }
unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv -q --python 3.10 venv > $L/env.log 2>&1 && . venv/bin/activate && python -V 2>&1 | grep -q 'Python 3.10' && uv pip install -q --python $R/venv/bin/python -r $S/requirements.txt >> $L/env.log 2>&1 || { say FATAL env $(python -V 2>&1) $(which python); head -c 600 $L/env.log; exit 1; }
hf download quentinll/lewm-pusht --local-dir swm/hf_pusht > $L/hf.log 2>&1; cp swm/hf_pusht/{config.json,weights.pt} swm/checkpoints/pusht/lewm/ || { say FATAL weights; tail -3 $L/hf.log; exit 1; }
python -c "import torch;assert torch.cuda.device_count()==2;print(torch.__version__)" || { say FATAL cuda; exit 1; }; say ENV ok
wait $DL; sleep 1; [ -f $L/dl_ok ] && grep -q 7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318 $L/sha || { say FATAL download; cat $L/dl.err $L/sha; exit 1; }; say DATA ok sha256 matches
python $S/convert.py $R ${SMOKE:+120000} > $L/conv.log 2>&1 && grep -q DONE $L/conv.log || { say FATAL convert; tail -5 $L/conv.log; exit 1; }; say CONVERT ok "$(tail -2 $L/conv.log | tr '\n' ' ')"
ev(){ local o=$1 s=$2 sz=$3 g=$4 r v n=${1////_}; (cd le-wm; CUDA_VISIBLE_DEVICES=$g python eval.py --config-name=pusht.yaml policy=$o seed=$s eval.img_size=$sz > $L/ev_${n}_$s.log 2>&1); r=$(grep -oE "success_rate': [0-9.]+" $L/ev_${n}_$s.log | grep -oE '[0-9.]+$'); say EVAL $o $s ${r:-FAILED}; v=swm/$(dirname $o); mkdir -p $W/videos/${n}_$s; mv $v/*.mp4 $W/videos/${n}_$s/ 2>/dev/null; }
ev pusht/lewm 42 224 0; G=$(grep -oE "success_rate': [0-9]+" $L/ev_pusht_lewm_42.log | grep -oE '[0-9]+$'); [ "${G:-0}" -ge 80 ] || { say FATAL published model scores ${G:-nothing}, expected 80 or more; tail -5 $L/ev_pusht_lewm_42.log; exit 1; }
N=${SMOKE:+40}; N=${N:-18000}
job(){ local g=$1 o=$2 w=$3 clip=$4 fsig=$5 s; say TRAIN $o gpu$g
  CUDA_VISIBLE_DEVICES=$g CLIP=$clip FSIG=$fsig python $S/train_pm.py pm $w $N 0 $o 3e-4 > $L/tr_$o.log 2>&1 && say " trained $o $(grep -c '^{' $L/tr_$o.log) log lines, $(tail -2 $L/tr_$o.log | head -1 | grep -oE '"t": [0-9]+') s" || { say " TRAIN FAILED $o"; tail -4 $L/tr_$o.log; return; }
  mkdir -p $W/checkpoints/$o; cp -r swm/checkpoints/$o/final swm/checkpoints/$o/log.json $W/checkpoints/$o/
  if [ -n "$SMOKE" ] && [ "$clip$fsig" != sep1 ]; then return; fi
  for s in 100 101; do ev $o/final $s 112 $g; [ -n "$SMOKE" ] && break; done
  CUDA_VISIBLE_DEVICES=$g python $S/probe.py $o/final 2> $L/probe_$o.err | grep '^{"model' >> $L/probe.log || { say " PROBE FAILED $o"; tail -3 $L/probe_$o.err; }; say PROBE $o "$(tail -1 $L/probe.log | cut -c1-200)"; }
( while sleep 1200; do for f in $L/tr_*.log; do say " progress $(basename $f .log) $(grep '^{' $f | tail -1 | grep -oE '"step": [0-9]+|"std": [0-9.]{6}|"t": [0-9]+' | tr '\n' ' ')"; done; done ) & HB=$!
case "${QUEUE:-all}" in
 A) ( job 0 pm_w54.8_fsig 54.8 joint 1; job 0 pm_w54.8_base 54.8 joint 0 ) & ( job 1 pm_w54.8_sep 54.8 sep 0; job 1 pm_w54.8_both 54.8 sep 1 ) & ;;
 B) job 0 pm_w4.5 4.5 joint 0 & job 1 pm_w6.7 6.7 joint 0 & ;;
 *) ( job 0 pm_w54.8_fsig 54.8 joint 1; job 0 pm_w4.5 4.5 joint 0; job 0 pm_w54.8_base 54.8 joint 0 ) & ( job 1 pm_w54.8_sep 54.8 sep 0; job 1 pm_w6.7 6.7 joint 0; job 1 pm_w54.8_both 54.8 sep 1 ) & ;;
esac
wait $(jobs -p | grep -v "^$HB$"); kill $HB; df -h $W | tail -1; say ALLDONE
