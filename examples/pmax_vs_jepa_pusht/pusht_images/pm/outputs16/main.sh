#!/bin/bash
# From a blank Kaggle GPU session to the last result. SMOKE=1 runs every stage in a tiny version.
set -o pipefail; R=/tmp/r; W=/kaggle/working; S=$W/src; L=$W/logs; mkdir -p $R/swm/{datasets,checkpoints/pusht/lewm} $L $W/videos $W/checkpoints; cd $R; say(){ echo "$(date -u +%T) $*" | tee -a $L/main.log; }
export STABLEWM_HOME=$R/swm LEWM_ROOT=$R PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
say START smoke=${SMOKE:-0}; nvidia-smi -L | tee -a $L/main.log
U=https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst; H5=swm/datasets/pusht_expert_train.h5
pip install -q zstandard >/dev/null 2>&1
# resumes after a broken connection
( Z=p.zst; for t in $(seq 12); do curl -sSL -C - --retry 5 -o $Z $U && break; echo "attempt $t stopped at $(stat -c %s $Z)"; sleep 10; done; sha256sum $Z > $L/sha; python -c "import zstandard; zstandard.ZstdDecompressor().copy_stream(open('$Z','rb'), open('$H5','wb'), read_size=1<<22, write_size=1<<22)" && echo ok > $L/dl_ok; rm -f $Z ) > $L/dl.err 2>&1 & DL=$!
git clone -q https://github.com/lucas-maes/le-wm && git -C le-wm checkout -q 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac || { say FATAL le-wm; exit 1; }
unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv -q --python 3.10 venv > $L/env.log 2>&1 && . venv/bin/activate && python -V 2>&1 | grep -q 'Python 3.10' && uv pip install -q --python $R/venv/bin/python -r $S/requirements.txt >> $L/env.log 2>&1 || { say FATAL env $(python -V 2>&1) $(which python); head -c 600 $L/env.log; exit 1; }
hf download quentinll/lewm-pusht --local-dir swm/hf_pusht > $L/hf.log 2>&1; cp swm/hf_pusht/{config.json,weights.pt} swm/checkpoints/pusht/lewm/ || { say FATAL weights; tail -3 $L/hf.log; exit 1; }
python -c "import torch;assert torch.cuda.device_count()==2;print(torch.__version__)" || { say FATAL cuda; exit 1; }; say ENV ok
wait $DL; sleep 1; [ -f $L/dl_ok ] && grep -q 7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318 $L/sha || { say FATAL download; cat $L/dl.err $L/sha; exit 1; }; say DATA ok sha256 matches
python $S/convert.py $R  > $L/conv.log 2>&1 && grep -q DONE $L/conv.log || { say FATAL convert; tail -5 $L/conv.log; exit 1; }; say CONVERT ok "$(tail -2 $L/conv.log | tr '\n' ' ')"
ev(){ local o=$1 s=$2 sz=$3 g=$4 r v n=${1////_}; (cd le-wm; CUDA_VISIBLE_DEVICES=$g python eval.py --config-name=pusht.yaml policy=$o seed=$s eval.img_size=$sz > $L/ev_${n}_$s.log 2>&1); r=$(grep -oE "success_rate': [0-9.]+" $L/ev_${n}_$s.log | grep -oE '[0-9.]+$'); say EVAL $o $s ${r:-FAILED}; v=swm/$(dirname $o); mkdir -p $W/videos/${n}_$s; mv $v/*.mp4 $W/videos/${n}_$s/ 2>/dev/null; }
ev pusht/lewm 42 224 0; G=$(grep -oE "success_rate': [0-9]+" $L/ev_pusht_lewm_42.log | grep -oE '[0-9]+$'); [ "${G:-0}" -ge 80 ] || { say FATAL published model scores ${G:-nothing}, expected 80 or more; tail -5 $L/ev_pusht_lewm_42.log; exit 1; }
# 16 outputs: PMIN (weight 4.5) on GPU 0, SIGReg with the same sigmoid on GPU 1
export DIM=16
tr1(){ CUDA_VISIBLE_DEVICES=$1 python $S/train_pm.py $2 $3 $4 0 $5 3e-4 > $L/tr_$5.log 2>&1 || { say " TRAIN FAILED $5"; tail -4 $L/tr_$5.log | cut -c1-600; return 1; }; }
prb(){ CUDA_VISIBLE_DEVICES=$1 python $S/probe.py $2/final 2> $L/probe_$2.err | grep '^{"model' >> $L/$3 || { say " PROBE FAILED $2"; tail -3 $L/probe_$2.err; return 1; }; say PROBE "$(grep "$2/" $L/$3 | cut -c1-330)"; }
pre(){ tr1 $1 $2 $3 40 pre_$4 && ev pre_$4/final 100 112 $1 && grep -q "success_rate" $L/ev_pre_$4_final_100.log && prb $1 pre_$4 probe_pre.log && echo ok > $L/pre_ok_$4; }
pre 0 pm 4.5 pm16 & P0=$!; pre 1 sigb .09 sigb16 & wait $P0 $!
[ -f $L/pre_ok_pm16 ] && [ -f $L/pre_ok_sigb16 ] || { say FATAL 40-step pretest failed; exit 1; }; say PRETEST ok "$(grep -h outputs $L/tr_pre_*.log | tr '\n' ' ')"
job(){ local g=$1 o=$4 s; say TRAIN $o gpu$g; tr1 $g $2 $3 18000 $o || return; say " trained $o"
  mkdir -p $W/checkpoints/$o; cp -r swm/checkpoints/$o/final swm/checkpoints/$o/log.json $W/checkpoints/$o/; prb $g $o probe.log
  for s in 100 101 42 1 2; do ev $o/final $s 112 $g; done; }
( while sleep 1200; do for f in $L/tr_{pm16,sigb16}*.log; do say " progress $(basename $f .log) $(grep '^{' $f | tail -1 | grep -oE '"step": [0-9]+|"pred": [0-9.]{7}|"std": [0-9.]{6}|"saturated": [0-9.]{5}|"dead": [0-9.]{5}' | tr '\n' ' ')"; done; done ) & HB=$!
job 0 pm 4.5 pm16_w4.5_s0 & J0=$!; job 1 sigb .09 sigb16_s0 & J1=$!
wait $J0 $J1; kill $HB; say ALLDONE
