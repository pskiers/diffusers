#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=72:00:00
#SBATCH --account=hpc-kamildeja-1773916679
#SBATCH --partition=lem-gpu-short
#SBATCH --gres=gpu:hopper:1
#SBATCH --output=/lustre/pd03/hpc-kamildeja-1773916679/pawel/diffusers/examples/trm_diffusion/slurm_outputs/stdout/output_%j.out
#SBATCH --error=/lustre/pd03/hpc-kamildeja-1773916679/pawel/diffusers/examples/trm_diffusion/slurm_outputs/stderr/error_%j.err
#SBATCH --extra=FORCE_RM_TMPDIR

# MiniT2I-style painter + thinker (models/mmdit_painter.py) on Sudoku and CLEVR,
# one run per job, on one H100 with the configs' own batch sizes:
#   sbatch slurm_scripts/wcss_mmdit.sh <run> [extra train_trm.py overrides...]
#   resume: sbatch slurm_scripts/wcss_mmdit.sh <run> run.resume_from_checkpoint=runs/<output dir>/checkpoint_step-N.pt
# Stage 1 (painters):  mnist_painter  clevr_painter
#   clevr_painter_w<width>  clevr_painter with width <width> (12 blocks, 64-dim heads; clevr_painter is 512, 79M):
#     painter-alone scaling for the rebuttal, e.g. w768 (~175M), w1024 (~310M). Output: clevr_mmdit_painter_w<width>
# Stage 2 (thinkers, once the painter's checkpoint_final.pt exists):
#   mnist_thinker  mnist_thinker_steer1  mnist_thinker_cnn  mnist_thinker_steercond
#   clevr_thinker  clevr_thinker_steercond
#   clevr_thinker_cnn[_steer<k>][_tn<std>][_bsx<k>][_fp32][_act][_cond]: the Sudoku MM-DiT recipe on the CLEVR
#     painter (experiment=clevr_thinker_mmdit_cnn: objects + x_t through a CNN, every block 0-11 steered, painter
#     blinded, bf16); _steer<k> steers blocks k-11 only, _bsx<k> = batch 768 -> 768k (256 x 3k), _cond keeps the
#     painter's own condition; _lr<x> / _wd<x> set the thinker's lr / weight decay (default 1e-4 / 0.3);
#     _tx0 the thinker's CNN reads the clean target x0 in place of x_t (train.thinker_sees_x0=x_noisy: a
#     distillation teacher; the painter's input is unchanged); _distX / _distXc distillation students
#     (mode=thinker_act_distill, no painter in training) of the `_tx0` teacher @15k, blinded / conditioned (_cond iff Xc);
#     _dpw<w> (with _distX/_distXc) adds w * the painter's loss under the student's steering (train.distill_painter_weight);
#     _cvx<b> / _cvt<b> (with _distX/_distXc) a CVAE student: latent z (64-d) from a training-only posterior reading x0 /
#     the teacher's code, KL weight b (train.distill_cvae_*); z ~ N(0, I) per image at sampling; _zt (with _cvx/_cvt)
#     decodes z into one offset per token (train.distill_cvae_z_decoder=per_token) instead of one shared offset;
#     _kt<nats> (with _cvx<b>/_cvt<b>, b > 0) a KL budget: beta starts at b and adapts so the KL sits at <nats> per
#     sample (train.distill_cvae_kl_target); _lp (with _cvx/_cvt) a learned prior p(z | student encoding, t) in place
#     of N(0, I) (train.distill_cvae_prior=learned);
#     _dw<w> (with _distX/_distXc) weights the distillation loss by w (train.distill_weight): _dw0 _dpw1 = the
#     painter's loss alone, the teacher still feeding _cvt's posterior;
#     _sc steers the painter's condition stream too (translator.steer_cond: the thinker's object tokens onto the
#     painter's object tokens), _sco the condition stream only (translator.steer_image=false);
#     _joint the painter trained jointly with the thinker from scratch (as the p16 _joint below), 200k steps;
#     _cur<n>rd the x0 -> x_t curriculum (as the p16 _cur<n>rd) with CLEVR's own CLEVR_RD_KNOTS, eval also at the
#     current lam (val/x0lam_clevr_*);
#     _tn/_fp32/_act as for the p16 thinkers below
# Oracle-screen follow-ups (Sudoku, steering from block 1):
#   mnist_thinker_uncond_tshift  painter conditioning nulled + training t shifted noisy
#   mnist_thinker_tshift         training t shifted noisy only
#   mnist_thinker_uncond         painter conditioning nulled only
#   mnist_thinker_cnn12_uncond   thinker reads puzzle + x_t through the CNN of the working grid12 run
#                                (W&B s26ed73n: factor 12, 144 tokens) instead of painter states; painter nulled
#   mnist_thinker_cnn12_cond     the same, painter keeps its puzzle conditioning
#   One change each from mnist_thinker_cnn12_uncond:
#   mnist_thinker_cnn12_uncond_temb   translator gets a timestep embedding (as both working translators)
#   mnist_thinker_cnn12_uncond_chain  translator = DiT-direct's IP construction (shared Linear, per-block
#                                     to_v + zero-init to_out), no timestep embedding
#   mnist_thinker_cnn12_uncond_chain_temb  both: DiT-direct's IP translator incl. its timestep embedding
#                                     (only its bridge differs: normalized here, raw logits there)
#   mnist_thinker_cnn12_uncond_x0     stage-2 loss = x0 MSE (velocity MSE x (1-t)^2); its loss values are
#                                     not comparable to the other runs', its accuracies are
# Patch-16 painter variants (patches aligned with the 9x9 cells, as the working DiT painter) —
# stage 1 then stage 2, each thinker run = DiT-direct's recipe on our side (CNN over puzzle + x_t,
# 81 tokens; IP-chain translator with timestep embedding; steering from block 1; painter blinded):
#   mnist_painter_p16{,_uncond,_tcond,_ddpm,_all}   then   mnist_thinker_p16{,_uncond,_tcond,_ddpm,_all}
#   (none)  patch 16 only (control)
#   _uncond painter trained unconditionally (condition always dropped)
#   _tcond  painter timestep-conditioned (adaLN-Zero)
#   _ddpm   painter trained with DDPM x0 prediction (100-step cosine, uniform t), sampled as the working runs
#   _all    _uncond + _tcond + _ddpm: the closest MM-DiT replica of the working DiT-direct painter
#   _small  painter depth 3, width 512, 8 heads (the working DiT painter's size)
#   _nocond no condition stream at all (NullCondTokenizer): an unconditional, single-stream painter
#   _ln     DiT normalization: LayerNorm instead of RMSNorm, no QK-norm
#   _io     DiT input/output: plain patch embedding (no 128-dim bottleneck), [0,1] pixels, no zero-init output
#   _range01  only the [0,1] model range of _io (digits half as contrasted against the noise as in [-1,1])
#   _gelu   DiT's MLP (4x, tanh-GELU) instead of SwiGLU;  _norope  no rotary embeddings (sin/cos positions only)
#   e.g. the DiT-ified MM-DiT: mnist_painter_p16_all_small_nocond_io_ln_gelu_norope
#   thinker-only: _steer0 (steer every block, from block 0), _fp32 (painter in fp32 in stage 2),
#           _ditopt (DiT-direct's encoder/translator optimizer: lr 3e-5, warmup 1000, eps 3.84e-6),
#           _act (ACT training loop, mode=thinker_act + halt head, as DiT-direct),
#           _cond (the painter keeps its own condition instead of being blinded),
#           _hidden (the thinker reads the painter's hidden states after the read block, as in T2I,
#                    instead of the CNN over puzzle + x_t; needs a painter with a condition stream),
#           _steer<k> (k = 1..9: the painter's first k blocks are the read-only head, blocks k..depth-1 are steered;
#                    default 1),
#           _hcnn (the thinker's CNN reads the puzzle and the painter's hidden image tokens after the read-only head
#                  (painter_hidden, projected to 32 channels and upsampled) in place of x_t; the puzzle still enters
#                  through the CNN, unlike _hidden, so it works on _nocond painters; condition_encoder=
#                  painter_hidden_spatial),
#           _kv (steer through attention: per steered block, key/value tokens from the thinker that the
#                image tokens attend to without rotary embeddings, translator=painter_attention, instead
#                of residuals added to the token stream),
#           _kvrope (as _kv, but the steering attention uses the painter's 2D RoPE on queries and keys),
#           _to<k> (steer only blocks [steer start, k), e.g. _to4 with the default start 1: blocks 1-3),
#           _gclip (clip each sample's gradient into the thinker's output to the micro-batch median),
#           _tmax60 (thinker stage trained on DDPM steps 0-60 only, off the noisiest; needs a _ddpm/_all painter),
#           _gtmin<k> (samples with DDPM step < k send no gradient to the thinker; steering stays on),
#           _bsx<k> (effective thinker batch x k via gradient accumulation, 768 -> 768k; each step k x slower,
#                    so pass a smaller train.num_steps for the same number of samples),
#           _tn<std> (training-only Gaussian noise of std <std> on the residual translator's input, after the
#                    normalizing bridge, so a faint cue in the thinker output doesn't suffice; e.g. _tn0.3, _tn1),
#           _bd<keep> (training-only block dropout: each steered block's residual kept with probability <keep>,
#                    per sample, unscaled; all blocks steer in eval; e.g. _bd0.5)
#           _vw (thinker objective: the x0 MSE weighted by SNR(t) + 1, v-prediction-like; needs a _ddpm/_all painter),
#           _vws (as _vw for the translator only: the thinker's gradient stays the plain x0 MSE's),
#           _adamw (thinker optimizer AdamW with eps 1e-12 instead of AdamATan2),
#           _nhh (the halt head of mnist_painter_halt_newhalthead_thr_1: BCE labels with margin 1e-4, threshold -1,
#                 halting the step the head says so; needs _act),
#           _phh (the pair-head recipe of mnist_painter_halt_pairhead_singlestage_nsup16, W&B y86cr9av: BCE labels
#                 with margin 1e-4, continue bias -1, threshold 0, one-step lookahead; labels from the loss with
#                 translator noise / block dropout off, train.act_halt_label_clean; needs _act)
#           _seex0 (the thinker's condition image is the solved image instead of the puzzle, in training and eval:
#                   can the painter's gradient teach a steering code when the answer is trivial to read?
#                   painter must stay blinded, so not with _cond)
#           _tx0 (train.thinker_sees_x0=condition: only the thinker's condition image is the solved image, the
#                 painter keeps the puzzle, so it works with _cond; blinded it equals _seex0 up to float rounding)
#           _mix<p> (with _tx0: only a fraction p of training samples, drawn per ACT episode, read the solved image,
#                    the rest the puzzle; eval reads the puzzle. One stage, painter's loss only)
#           _cur<n> (curriculum x0 -> x_t: the thinker's CNN reads x0 + lam (x_t - x0) in place of x_t, lam = step / n
#                    capped at 1, so x0 at step 0 and x_t from step n on; eval reads x_t, and again at the current
#                    lam (val/x0lam_*). Not with _tx0 / _seex0)
#           _cur<n>rd (as _cur<n>, lam shaped so the fraction of readable digits in the thinker's input falls linearly
#                    over the n steps: RD_KNOTS, 0 -> .52 in the first 5%, then ~linear to 1)
#           _lam<p> (the _cur input at the constant lam 0.<p> throughout, e.g. _lam75; eval reads x_t and x0 + lam (x_t - x0)
#                    (val/x0lam_*). Not with _cur / _tx0 / _seex0)
#           _joint (painter trained jointly with the thinker from scratch: no stage-1 checkpoint, the painter stage's
#                  recipe for its parameters (optim_cfg, grad clip 1, condition dropout 0.1 for CFG), 100k steps as stage 1)
#           _jointpt (as _joint, but the painter starts from its stage-1 checkpoint; fresh thinker)
#           _jointw (as _jointpt, but every weight from the two-stage _cond_act run @10k, whose thinker learned
#                   nothing: a thinker-only warm-up before joint training; only mnist_thinker_p16_cond_act_jointw)
#           _pair<w> (with _act ... _tx0: mode=thinker_act_paired, one stage: every sample through the same thinker as
#                     a teacher reading the solved image (painter's loss) and a student reading the puzzle (w * MSE to
#                     the teacher's bridged code, teacher side detached); eval reads the puzzle)
#           _klt<nats> (with _gram<beta>: KL budget, beta adapted from <beta> so the KL sits at <nats> per token)
#           _epair<w> (with _act ... _tx0: mode=thinker_act_emapair, as _pair<w> but the student matches an EMA copy
#                      (decay 0.999) of the teacher; teacher and student share weights unless _esep)
#           _esep (with _epair: separate teacher encoder + thinker, trained only by the painter's loss)
#           _pred<h> (with _epair: a residual per-token MLP predictor, hidden <h>, on the student's logits)
#           _cm<β> (with _esep: adds β * MSE(teacher code, detached student code) to the teacher's loss, so the
#                   teacher pays for code the student cannot reproduce)
#           _hm<margin> (halt-head BCE label margin in absolute loss units, overriding _phh/_nhh's 1e-4; the
#                        distillation loss is ~70x the UNet painter's, so 1e-4 there labels noise)
#           _nohalt (halt threshold -1e9: the head never halts, every episode runs n_sup steps)
#           _rhalt<p> (with _dist*: the head is ignored, each sample halts after every step with probability p)
#           _distA / _distB (mode=thinker_act_distill: trained only to reproduce a frozen `_seex0` teacher's
#                   steering code through its frozen translator, no painter in training; A = the no-lever seex0
#                   run @20k, B = the tn2 seex0 run @5k; needs _act before it and the p16_all painter)
#           _distX / _distXc (as _distA, teacher = the no-lever `_tx0` run on the plain p16 painter @5k: X blinded,
#                   Xc conditioned; the student's painter must match the teacher's: no painter suffix, _cond iff Xc)
#           _gram<beta> (mode=thinker_act_gram: GRAM stochastic thinker, z_H = u + eps after every H-cycle; posterior
#                   on the solved image in training, prior in eval (logged as prior samples and, suffix _pmean, prior
#                   mean); loss + beta * KL with balancing 0.8 and 0.5 free nats per token; halt labels from the
#                   prior-mean pass; needs _act before it). _gramch: one std per channel instead of per token
#                   _pstate: the training trajectory carries the prior's noise, as at inference; the posterior only
#                   shapes the last transition's read-out and the KL (no answer leaks into the state)
#           _lr<x>, _wd<x> (thinker lr / weight decay; defaults 1e-4 / 0.3)
#   suffixes compose, e.g. mnist_painter_p16_all_small_nocond -> mnist_thinker_p16_all_small_nocond_steer0_fp32
#   Thinkers on a _ddpm/_all painter are evaluated with DDPM, 5 steps, `trailing` timestep spacing (the first step
#   at t=99) and CFG 2: on 10 reference checkpoints this beat the earlier 20 steps with diffusers' default `leading`
#   spacing (first step t=95) by 0 to +0.08 puzzle acc (2026-11-05, results/thinker_steering_seex0/). Runs before
#   then used the old setting; add sampling.num_inference_steps=20 ++diffusion.timestep_spacing=leading to match them.
#   Thinkers on flow painters are evaluated with 5 Euler steps instead of 50: same puzzle acc (.467 vs .469), cell
#   acc .699 vs .728, ~10x faster; add sampling.num_inference_steps=50 to match runs before 2026-11-05.
# Measured (A100, freshly initialized painter): thinker batch 384 fits, peak 30.6 GB.
# Bisection on the working DiT-direct painter: mnist_thinker_dit_residual_steer{0,1}[_logits][_ditopt]
#   = our steering pipeline (CNN thinker, IP-chain translator with timestep embedding, our optimizer)
#   on the frozen pixel DiT of mnist_thinker_dit_direct, steering blocks 0-2 or 1-2; _logits/_ditopt
#   switch the translator input / encoder+translator optimizer to DiT-direct's; _act trains with the
#   ACT loop (mode=thinker_act + halt head) as DiT-direct did. mnist_thinker_dit_direct_base = DiT-direct
#   itself (W&B rxd1mal3) with the thinker_base loop instead.
# Control on the working setup: clevr_unet_condpainter = the CLEVR centroid-mask run
# (W&B 0il6x2cq) without force_unconditional_painter.
# The thinker experiments use translator.bridge_mode=normalized and thinker weight
# decay 0.3 (runs/*_norm*): with raw outputs and weight decay 1.0 the thinker's
# output shrank to ~4% of its initial size and the steering stayed ~0
# (runs/mnist_thinker_mmdit, runs/clevr_thinker_mmdit).
#
# Measured on one H100 (one training micro-batch, torch.compile, peak memory):
#   mnist_painter   256     19.0 GB  0.19 s   -> ~5 h  (100k steps)
#   clevr_painter   256     33.8 GB  0.33 s   -> ~9 h  (100k steps)
#   mnist_thinker   384x2   37.0 GB  4.75 s   -> ~33 h (cnn: 29.9 GB, 3.30 s -> ~23 h)
#   clevr_thinker   256x3   32.2 GB  6.02 s   -> ~47 h
# Sampling during evals costs ~4.0 s (Sudoku, batch 384) / ~2.6 s (CLEVR, batch
# 256) per Euler step, so evals use fewer samples than the defaults (thinkers: 1024
# samples every 5k steps, ~5 min each).

# DRY_RUN=1 bash slurm_scripts/wcss_mmdit.sh <run>: print the train_trm.py command and exit (no environment setup,
# no data copy, no training).
ROOT=/lustre/pd03/hpc-kamildeja-1773916679/pawel/diffusers
if [[ -z $DRY_RUN ]]; then
  source /usr/local/sbin/modules.sh
  module load Python/3.10.4-GCCcore-11.3.0
  module load CUDA/12.4.0
  source /lustre/pd03/hpc-kamildeja-1773916679/pawel/diffusers/trm_torch26_env/bin/activate
  export SCRATCH=$TMPDIR
  export HF_HOME=$ROOT/examples/trm_diffusion/cache_dir
  export TOKENIZERS_PARALLELISM=false
  cd $ROOT/examples/trm_diffusion
fi

RUN=$1
XARGS=("${@:2}")  # extra train_trm.py overrides, e.g. run.resume_from_checkpoint=runs/<run>/checkpoint_step-10000.pt
MNIST_PAINTER=runs/mnist_mmdit_painter/checkpoint_final.pt
CLEVR_PAINTER=runs/clevr_mmdit_painter/checkpoint_final.pt
DIST_A=runs/mnist_thinker_mmdit_p16_all_fp32_act_seex0_chain_temb/checkpoint_step-20000.pt
DIST_B=runs/mnist_thinker_mmdit_p16_all_fp32_act_tn2_seex0_chain_temb/checkpoint_step-5000.pt
DIST_X=runs/mnist_thinker_mmdit_p16_act_tx0_chain_temb/checkpoint_step-5000.pt
DIST_XC=runs/mnist_thinker_mmdit_p16_cond_act_tx0_chain_temb/checkpoint_step-5000.pt
WARM_COND=runs/mnist_thinker_mmdit_p16_cond_act_chain_temb/checkpoint_step-10000.pt
# _cur<n>rd's lam at ramp fractions 0, .05, .., 1: the fraction of digits readable in the thinker's input falls linearly
# (experiments/diagnostics/digit_readability_by_noise.py, CNN reader, results/digit_readability_by_noise/20261208_184111)
RD_KNOTS="[0,0.518,0.592,0.638,0.673,0.703,0.729,0.753,0.775,0.796,0.816,0.835,0.854,0.872,0.890,0.909,0.927,0.945,0.963,0.981,1]"
# CLEVR's: the fraction of GT relations readable in the null-condition painter's one-step x0 from the thinker's input
# falls linearly (experiments/diagnostics/painter_readability_by_noise.py --task clevr,
# results/painter_readability_by_noise/20261209_134122_clevr)
# Sudoku's from the same painter proxy (--task sudoku, results/painter_readability_by_noise/20261209_134122_sudoku)
SUDOKU_PP_KNOTS="[0,0.78,0.805,0.824,0.839,0.853,0.865,0.877,0.887,0.898,0.908,0.917,0.927,0.936,0.945,0.955,0.964,0.973,0.982,0.991,1]"
CLEVR_RD_KNOTS="[0,0.542,0.667,0.727,0.767,0.797,0.821,0.841,0.859,0.875,0.89,0.903,0.916,0.928,0.939,0.95,0.961,0.971,0.981,0.991,1]"
CLEVR_DIST_X=runs/clevr_thinker_mmdit_cnn_tn1_act_lr5e-5_wd0.6_tx0/checkpoint_step-15000.pt
CLEVR_DIST_XC=runs/clevr_thinker_mmdit_cnn_cond_tn1_act_lr5e-5_wd0.6_tx0/checkpoint_step-15000.pt
MNIST_EVAL="eval.eval_every=5000 eval_callbacks.0.num_samples=1024"
CLEVR_EVAL="eval.eval_every=5000 eval_callbacks.1.n_samples=1024"
MNIST_S1="painter.steer_from_block=1 translator.num_blocks=7"
MNIST_CNN12="condition_encoder.factor=12 translator.grid=12 thinker.seq_len=144 train.batch_size=192 train.gradient_accumulation_steps=4"
# Named follow-ups of the readability ramp mnist_thinker_mmdit_p16_cond_act_cur90000rd_chain_temb (RD): each resumes
# one of RD's checkpoints (optimizer, EMA and step count kept; the learning rate follows the cosine of train.num_steps,
# RD's own 120k unless stated) and changes only the thinker's input from that step on:
#   mnist_thinker_curriculum_jump_from_lambda<l>       RD's checkpoint at lam <l> (0_75 @30k, 0_79 @40k, 0_88 @60k),
#                                                      then x_t (lam 1)
#   mnist_thinker_curriculum_continue_lambda_const<l>  the same checkpoint, then lam held at its value there
#   mnist_thinker_mmdit_p16_cond_act_cur90000rd_chain_temb_60000  RD's 120k checkpoint, 60k more steps at lam 1:
#                                                      num_steps 180000, so the learning rate restarts at ~25% of peak
#                                                      (cosine over 180k at step 120k) and decays to 0
#   mnist_thinker_mmdit_p16_cond_act_cur90000rd_chain_temb_180000  the _60000 run's final (180k) checkpoint, 120k more
#                                                      steps at lam 1: num_steps 300000 (learning rate restarts at ~35%)
#   mnist_thinker_mmdit_cur90000rd_distribution_60000    the distribution run's 120k checkpoint, 60k more steps at lam 1,
#                                                      same learning-rate schedule as _60000 (num_steps 180000)
#   mnist_thinker_mmdit_cur90000rd_distribution          RD from scratch (120k), each sample's lam ~ N(RD's lam, std^2),
#                                                      std = min(.1, 1 - lam), clipped to [0, 1] (train.thinker_x0_lam_std)
#   mnist_thinker_mmdit_cur90000rd_painter_proxy         RD from scratch (120k) with SUDOKU_PP_KNOTS in place of RD_KNOTS
# and on CLEVR:
#   clevr_thinker_mmdit_cur90000rd  clevr_thinker_cnn_cond_act_lr5e-5_wd0.6 (the x_t thinker of W&B cpic4ha4) with the
#                                   _cur90000rd ramp on CLEVR_RD_KNOTS, 120k steps
NAME=""
RD_RUN=runs/mnist_thinker_mmdit_p16_cond_act_cur90000rd_chain_temb
case $RUN in
  mnist_thinker_curriculum_jump_from_lambda*|mnist_thinker_curriculum_continue_lambda_const*)
    NAME=$RUN
    case ${RUN##*lambda} in  # RD's step and its exact lam there (RD_KNOTS)
      0_75|_const0_75) k=30000; lam=7453 ;;
      0_79|_const0_79) k=40000; lam=7937 ;;
      0_88|_const0_88) k=60000; lam=878 ;;
      *) echo "$RUN: no RD checkpoint for lambda ${RUN##*lambda} (0_75, 0_79, 0_88)" >&2; exit 1 ;;
    esac
    if [[ $RUN == *jump* ]]; then RUN=mnist_thinker_p16_cond_act; else RUN=mnist_thinker_p16_cond_act_lam$lam; fi
    XARGS=(run.resume_from_checkpoint=$RD_RUN/checkpoint_step-$k.pt train.num_steps=120000 "${XARGS[@]}") ;;
  mnist_thinker_mmdit_p16_cond_act_cur90000rd_chain_temb_60000)
    NAME=$RUN; RUN=mnist_thinker_p16_cond_act_cur90000rd
    XARGS=(run.resume_from_checkpoint=$RD_RUN/checkpoint_step-120000.pt train.num_steps=180000 "${XARGS[@]}") ;;
  mnist_thinker_mmdit_p16_cond_act_cur90000rd_chain_temb_180000)  # the _60000 run's final (180k) checkpoint, to 300k
    NAME=$RUN; RUN=mnist_thinker_p16_cond_act_cur90000rd
    XARGS=(run.resume_from_checkpoint=${RD_RUN}_60000/checkpoint_final.pt train.num_steps=300000 "${XARGS[@]}") ;;
  mnist_thinker_mmdit_cur90000rd_distribution_60000)  # the distribution run's 120k checkpoint, as _60000 does for RD
    NAME=$RUN; RUN=mnist_thinker_p16_cond_act_cur90000rd
    XARGS=(+train.thinker_x0_lam_std=0.1 run.resume_from_checkpoint=runs/mnist_thinker_mmdit_cur90000rd_distribution/checkpoint_step-120000.pt
      train.num_steps=180000 "${XARGS[@]}") ;;
  mnist_thinker_mmdit_cur90000rd_distribution)  # RD's recipe from scratch, each sample's lam ~ N(RD's lam, min(.1, 1 - lam)^2)
    NAME=$RUN; RUN=mnist_thinker_p16_cond_act_cur90000rd
    XARGS=(+train.thinker_x0_lam_std=0.1 train.num_steps=120000 "${XARGS[@]}") ;;
  mnist_thinker_mmdit_cur90000rd_painter_proxy)  # RD's recipe, the ramp shaped by the painter proxy (SUDOKU_PP_KNOTS)
    NAME=$RUN; RUN=mnist_thinker_p16_cond_act_cur90000rd
    XARGS=(++train.thinker_x0_ramp_knots=$SUDOKU_PP_KNOTS train.num_steps=120000 "${XARGS[@]}") ;;
  clevr_thinker_mmdit_cur90000rd)  # the CLEVR x_t thinker recipe (cond, act, lr 5e-5, wd .6) + CLEVR_RD_KNOTS ramp
    NAME=$RUN; RUN=clevr_thinker_cnn_cond_act_lr5e-5_wd0.6_cur90000rd
    XARGS=(train.num_steps=120000 "${XARGS[@]}") ;;
  clevr_cvae_*)  # clevr_cvae_<teachercode|x0>_<distill|painterloss>_<n01|learned>prior_kl<nats>: the per-token-z
    # CVAE student (_distXc ... _zt) with a KL budget of <nats> per sample; beta starts at 1e-3 (distill) / 1e-5
    # (painter loss, ~500x smaller per nat: results/cvae_per_token_z/20261209_114736)
    NAME=$RUN; IFS=_ read -r _ _ post obj prior kl extra <<< "$RUN"
    bad() { echo "$NAME: expected clevr_cvae_<teachercode|x0>_<distill|painterloss>_<n01|learned>prior_kl<nats>" >&2; exit 1; }
    case $post in teachercode) cv=cvt ;; x0) cv=cvx ;; *) bad ;; esac
    case $obj in distill) cv="${cv}0.001"; dw="" ;; painterloss) cv="${cv}0.00001"; dw="_dpw1_dw0" ;; *) bad ;; esac
    case $prior in n01prior) lp="" ;; learnedprior) lp="_lp" ;; *) bad ;; esac
    [[ $kl == kl[0-9]* && -z $extra ]] || bad
    RUN=clevr_thinker_cnn_cond_act_lr5e-5_wd0.6_distXc_${cv}_zt${dw}_kt${kl#kl}${lp} ;;
esac
train() {
  local out=${NAME:-$RUN}
  if [[ -n $DRY_RUN ]]; then echo python train_trm.py data.num_workers=8 run.output_dir=runs/$out "$@" "${XARGS[@]}"; exit 0; fi
  python train_trm.py data.num_workers=8 run.output_dir=runs/$out "$@" "${XARGS[@]}"
}
# CLEVR runs read the dataset from the job's $TMPDIR, not lustre: images/train, images/val and scenes (~16 GB; not
# the zip or the questions)
clevr_train() {
  [[ -n $DRY_RUN ]] && train data.clevr_root=\$SCRATCH/clevr "$@"
  local src=data/clevr/CLEVR_v1.0 dst=$SCRATCH/clevr/CLEVR_v1.0 t0=$SECONDS
  mkdir -p $dst/images && cp -r $src/scenes $dst/ && cp -r $src/images/train $src/images/val $dst/images/ \
    || { echo "CLEVR copy to $dst failed" >&2; exit 1; }
  echo "CLEVR copied to $dst in $(( SECONDS - t0 )) s"
  train data.clevr_root=$SCRATCH/clevr "$@"
}

case $RUN in
  mnist_painter)
    RUN=mnist_mmdit_painter
    train experiment=mnist_mmdit_painter eval.eval_every=10000 eval_callbacks.0.num_samples=1024 ;;
  clevr_painter)
    RUN=clevr_mmdit_painter
    clevr_train experiment=clevr_mmdit_painter eval.eval_every=10000 eval_callbacks.1.n_samples=1024 ;;
  clevr_painter_w[0-9]*)
    W=${RUN#clevr_painter_w}
    RUN=clevr_mmdit_painter_w$W
    clevr_train experiment=clevr_mmdit_painter painter.net.hidden_size=$W painter.net.num_heads=$(( W / 64 )) \
      eval.eval_every=10000 eval_callbacks.1.n_samples=1024 ;;
  mnist_thinker)  # as T2I: reads the painter's hidden states after block 4, steers the image stream of blocks 4-7
    RUN=mnist_thinker_mmdit_norm
    train experiment=mnist_thinker_mmdit painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_steer1)  # reads after block 1, steers blocks 1-7 (same painter checkpoint)
    RUN=mnist_thinker_mmdit_norm_steer1
    train experiment=mnist_thinker_mmdit painter.steer_from_block=1 translator.num_blocks=7 \
      painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_cnn)  # reads the raw puzzle + x_t through the working runs' CNN encoder instead
    RUN=mnist_thinker_mmdit_cnn
    train experiment=mnist_thinker_mmdit_cnn painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_steercond)  # + steers the puzzle (condition) stream
    RUN=mnist_thinker_mmdit_norm_steercond
    train experiment=mnist_thinker_mmdit translator.steer_cond=true painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_uncond_tshift)
    RUN=mnist_thinker_mmdit_s1_uncond_mu-1.6
    train experiment=mnist_thinker_mmdit $MNIST_S1 +train.force_unconditional_painter=true painter.t_logit_mean=-1.6 \
      painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_tshift)
    RUN=mnist_thinker_mmdit_s1_mu-1.6
    train experiment=mnist_thinker_mmdit $MNIST_S1 painter.t_logit_mean=-1.6 painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_uncond)
    RUN=mnist_thinker_mmdit_s1_uncond
    train experiment=mnist_thinker_mmdit $MNIST_S1 +train.force_unconditional_painter=true \
      painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_cnn12_uncond)  # batch 192x4: 384 per micro-batch did not fit a 40 GB A100
    RUN=mnist_thinker_mmdit_cnn12_s1_uncond
    train experiment=mnist_thinker_mmdit_cnn $MNIST_S1 $MNIST_CNN12 +train.force_unconditional_painter=true \
      painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_cnn12_cond)
    RUN=mnist_thinker_mmdit_cnn12_s1_cond
    train experiment=mnist_thinker_mmdit_cnn $MNIST_S1 $MNIST_CNN12 painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_cnn12_uncond_temb)
    RUN=mnist_thinker_mmdit_cnn12_s1_uncond_temb
    train experiment=mnist_thinker_mmdit_cnn $MNIST_S1 $MNIST_CNN12 +train.force_unconditional_painter=true \
      translator.with_timestep_emb=true painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_cnn12_uncond_chain)
    RUN=mnist_thinker_mmdit_cnn12_s1_uncond_chain
    train experiment=mnist_thinker_mmdit_cnn $MNIST_S1 $MNIST_CNN12 +train.force_unconditional_painter=true \
      translator.hidden_dim=384 painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_cnn12_uncond_chain_temb)
    RUN=mnist_thinker_mmdit_cnn12_s1_uncond_chain_temb
    train experiment=mnist_thinker_mmdit_cnn $MNIST_S1 $MNIST_CNN12 +train.force_unconditional_painter=true \
      translator.hidden_dim=384 translator.with_timestep_emb=true painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_thinker_cnn12_uncond_x0)
    RUN=mnist_thinker_mmdit_cnn12_s1_uncond_x0
    train experiment=mnist_thinker_mmdit_cnn $MNIST_S1 $MNIST_CNN12 +train.force_unconditional_painter=true \
      painter.loss_weighting=x0 painter.checkpoint=$MNIST_PAINTER $MNIST_EVAL ;;
  mnist_painter_p16*|mnist_thinker_p16*)
    # suffixes after _p16 compose, e.g. mnist_thinker_p16_all_small_nocond_steer0_fp32;
    # painter suffixes pick the painter checkpoint, thinker-only ones (_steer0, _fp32) do not
    DDPM="diffusion=ddpm sampling=cfg painter.objective=ddpm painter.time_cond_scale=1"
    PSIDE="painter.net.patch_size=16"; STAGE1=""; STAGE2=""; PV=""; TV=""; WIDTH=384; DEPTH=8; STEER=1
    DIST_PV=""; DIST_COND=""  # the distillation teacher's painter suffix and whether it kept the painter's condition
    BLIND="+train.force_unconditional_painter=true"; NOCOND=0; KV=0; ISDDPM=0
    THINKER_IN="experiment=mnist_thinker_mmdit_cnn"  # CNN over puzzle + x_t (as the working puzzle runs)
    STEER_TO=""; JOINT=""
    for tok in $(echo "${RUN##*_p16}" | tr '_' ' '); do
      case $tok in
        uncond) STAGE1="$STAGE1 painter.label_drop_rate=1.0"; PV="${PV}_$tok" ;;
        tcond) PSIDE="$PSIDE painter.net.time_cond=true"; PV="${PV}_$tok" ;;
        ddpm) PSIDE="$PSIDE $DDPM"; STAGE2="$STAGE2 translator.timestep_scale=1"; ISDDPM=1; PV="${PV}_$tok" ;;
        all) STAGE1="$STAGE1 painter.label_drop_rate=1.0"; PSIDE="$PSIDE painter.net.time_cond=true $DDPM"
             STAGE2="$STAGE2 translator.timestep_scale=1"; ISDDPM=1; PV="${PV}_$tok" ;;
        small) PSIDE="$PSIDE painter.net.depth=3 painter.net.hidden_size=512 painter.net.num_heads=8 painter.net.head_dim=64"
               STAGE1="$STAGE1 painter.steer_from_block=1"  # config default 4 is invalid for 3 blocks
               WIDTH=512; DEPTH=3; PV="${PV}_$tok" ;;
        nocond) NOCOND=1
                PSIDE="$PSIDE painter.cond_tokenizer._target_=models.mmdit_painter.NullCondTokenizer painter.net.preamble_depth=0"
                PV="${PV}_$tok" ;;
        ln) PSIDE="$PSIDE painter.net.norm=layer painter.net.qk_norm=false"; PV="${PV}_$tok" ;;
        io) PSIDE="$PSIDE painter.net.patch_embed=plain painter.model_range=\"[0,1]\" painter.net.zero_init_output=false"
            PV="${PV}_$tok" ;;
        range01) PSIDE="$PSIDE painter.model_range=\"[0,1]\""; PV="${PV}_$tok" ;;
        gelu) PSIDE="$PSIDE painter.net.mlp=gelu"; PV="${PV}_$tok" ;;
        norope) PSIDE="$PSIDE painter.net.rope=false"; PV="${PV}_$tok" ;;
        steer0) STEER=0; TV="${TV}_$tok" ;;
        steer[1-9]) STEER=${tok#steer}; TV="${TV}_$tok" ;;  # read after blocks [0, k), steer blocks k..depth-1
        hcnn) STAGE2="$STAGE2 condition_encoder=painter_hidden_spatial condition_encoder.painter_dim=$WIDTH"
              TV="${TV}_$tok" ;;  # the CNN reads the puzzle + the painter's hidden image tokens instead of x_t
        fp32) STAGE2="$STAGE2 painter.painter_dtype=null"; TV="${TV}_$tok" ;;
        ditopt) STAGE2="$STAGE2 painter.optim_cfg.lr=3e-5 painter.optim_cfg.warmup_steps=1000 +painter.optim_cfg.eps=3.84e-6"
                TV="${TV}_$tok" ;;  # DiT-direct's encoder/translator optimizer
        act) STAGE2="$STAGE2 mode=thinker_act thinker.with_halt_head=true"; TV="${TV}_$tok" ;;  # ACT training loop, as DiT-direct
        cond) BLIND=""; TV="${TV}_$tok" ;;  # the painter keeps its own condition (default: blinded)
        hidden) TV="${TV}_$tok"  # thinker reads the painter's hidden states, as in T2I: 9x9 image + 81 puzzle tokens
                THINKER_IN="experiment=mnist_thinker_mmdit condition_encoder.img_grid=9 condition_encoder.pool=1 thinker.seq_len=162 translator.grid=9" ;;
        kv) KV=1; TV="${TV}_$tok" ;;
        kvrope) KV=1; STAGE2="$STAGE2 translator.rope=true"; TV="${TV}_$tok" ;;
        to[0-9]*) STEER_TO=${tok#to}; TV="${TV}_$tok" ;;
        gclip) STAGE2="$STAGE2 +train.steer_grad_clip=1.0"; TV="${TV}_$tok" ;;
        tmax60) STAGE2="$STAGE2 painter.train_t_max=60"; TV="${TV}_$tok" ;;
        gtmin[0-9]*) STAGE2="$STAGE2 +train.steer_grad_t_min=${tok#gtmin}"; TV="${TV}_$tok" ;;  # no thinker grad from t < k
        bsx[0-9]*) STAGE2="$STAGE2 train.gradient_accumulation_steps=$(( 2 * ${tok#bsx} ))"; TV="${TV}_$tok" ;;  # batch 384 x 2k
        tn[0-9]*) STAGE2="$STAGE2 translator.input_noise_std=${tok#tn}"; TV="${TV}_$tok" ;;  # noise on the translator input
        bd[0-9]*) STAGE2="$STAGE2 translator.block_keep_prob=${tok#bd}"; TV="${TV}_$tok" ;;  # per-sample block dropout
        vw) STAGE2="$STAGE2 painter.loss_weighting=v"; TV="${TV}_$tok" ;;
        vws) STAGE2="$STAGE2 painter.loss_weighting=v +train.steer_grad_unweighted=true"; TV="${TV}_$tok" ;;
        adamw) STAGE2="$STAGE2 +thinker.optim_cfg.optimizer=adamw +thinker.optim_cfg.eps=1e-12"; TV="${TV}_$tok" ;;
        nhh) STAGE2="$STAGE2 +train.act_halt_label_margin=1e-4 train.act_halt_threshold=-1 +train.act_halt_lookahead=false"
             TV="${TV}_$tok" ;;
        phh) STAGE2="$STAGE2 +train.act_halt_label_margin=1e-4 train.act_continue_bias_init=-1.0 +train.act_halt_label_clean=true"
             TV="${TV}_$tok" ;;
        seex0) STAGE2="$STAGE2 +data.train_dataset.condition_is_solution=true +data.val_dataset.condition_is_solution=true"
               TV="${TV}_$tok" ;;
        tx0) STAGE2="$STAGE2 +train.thinker_sees_x0=condition"; TV="${TV}_$tok" ;;
        mix[0-9]*) STAGE2="$STAGE2 +train.thinker_x0_prob=${tok#mix}"; TV="${TV}_$tok" ;;
        cur[0-9]*rd) n=${tok#cur}; STAGE2="$STAGE2 +train.thinker_sees_x0=x_noisy +train.thinker_x0_ramp_steps=${n%rd}"
                     STAGE2="$STAGE2 +train.thinker_x0_ramp_knots=$RD_KNOTS +eval_callbacks.0.also_at_ramp_lam=true"
                     TV="${TV}_$tok" ;;
        cur[0-9]*) STAGE2="$STAGE2 +train.thinker_sees_x0=x_noisy +train.thinker_x0_ramp_steps=${tok#cur}"
                   STAGE2="$STAGE2 +eval_callbacks.0.also_at_ramp_lam=true"; TV="${TV}_$tok" ;;
        lam[0-9]*) STAGE2="$STAGE2 +train.thinker_sees_x0=x_noisy +train.thinker_x0_lam=0.${tok#lam}"
                   STAGE2="$STAGE2 +eval_callbacks.0.also_at_ramp_lam=true"; TV="${TV}_$tok" ;;
        joint) JOINT="painter.freeze=false painter.checkpoint=null painter.label_drop_rate=0.1 +train.painter_grad_clip=1.0"
               JOINT="$JOINT train.num_steps=100000"; TV="${TV}_$tok" ;;
        jointpt|jointw) JOINT="painter.freeze=false painter.label_drop_rate=0.1 +train.painter_grad_clip=1.0"
                        JOINT="$JOINT train.num_steps=100000"
                        [[ $tok == jointw ]] && JOINT="$JOINT +train.init_checkpoint=$WARM_COND"; TV="${TV}_$tok" ;;
        pair[0-9]*) STAGE2="$STAGE2 mode=thinker_act_paired +train.pair_match_weight=${tok#pair}"; TV="${TV}_$tok" ;;
        klt[0-9]*) STAGE2="$STAGE2 +train.gram_kl_target=${tok#klt}"; TV="${TV}_$tok" ;;
        epair[0-9]*) STAGE2="$STAGE2 mode=thinker_act_emapair +train.pair_match_weight=${tok#epair}"; TV="${TV}_$tok" ;;
        esep) STAGE2="$STAGE2 +train.pair_shared=false"; TV="${TV}_$tok" ;;
        pred[0-9]*) STAGE2="$STAGE2 +train.pair_predictor_hidden=${tok#pred}"; TV="${TV}_$tok" ;;
        cm[0-9]*) STAGE2="$STAGE2 +train.pair_commit_weight=${tok#cm}"; TV="${TV}_$tok" ;;
        hm[0-9]*) STAGE2="$STAGE2 ++train.act_halt_label_margin=${tok#hm}"; TV="${TV}_$tok" ;;
        nohalt) STAGE2="$STAGE2 train.act_halt_threshold=-1e9"; TV="${TV}_$tok" ;;
        rhalt[0-9]*) STAGE2="$STAGE2 +train.act_random_halt_prob=${tok#rhalt}"; TV="${TV}_$tok" ;;
        distA) STAGE2="$STAGE2 mode=thinker_act_distill +train.distill_teacher_checkpoint=$DIST_A"; TV="${TV}_$tok"
               DIST_PV=_all; DIST_COND=0 ;;
        distB) STAGE2="$STAGE2 mode=thinker_act_distill +train.distill_teacher_checkpoint=$DIST_B"; TV="${TV}_$tok"
               DIST_PV=_all; DIST_COND=0 ;;
        distX) STAGE2="$STAGE2 mode=thinker_act_distill +train.distill_teacher_checkpoint=$DIST_X"; TV="${TV}_$tok"
               DIST_PV=""; DIST_COND=0 ;;
        distXc) STAGE2="$STAGE2 mode=thinker_act_distill +train.distill_teacher_checkpoint=$DIST_XC"; TV="${TV}_$tok"
                DIST_PV=""; DIST_COND=1 ;;
        gramch) STAGE2="$STAGE2 +thinker.gram_sigma=channel"; TV="${TV}_$tok" ;;
        pstate) STAGE2="$STAGE2 +thinker.gram_state=p"; TV="${TV}_$tok" ;;
        gram[0-9]*) STAGE2="$STAGE2 mode=thinker_act_gram thinker._target_=models.gram_thinkers.GramSpatialTRM"
                    STAGE2="$STAGE2 +train.gram_beta=${tok#gram} +train.act_halt_label_clean=true"; TV="${TV}_$tok" ;;
        lr[0-9]*) STAGE2="$STAGE2 thinker.optim_cfg.lr=${tok#lr}"; TV="${TV}_$tok" ;;
        wd[0-9]*) STAGE2="$STAGE2 thinker.optim_cfg.weight_decay=${tok#wd}"; TV="${TV}_$tok" ;;
        *) echo "unknown variant '$tok' in $RUN" >&2; exit 1 ;;
      esac
    done
    PAINTER_CKPT=runs/mnist_mmdit_painter_p16$PV/checkpoint_final.pt
    if [[ $RUN == mnist_painter_p16* ]]; then
      [[ -n $TV ]] && { echo "$TV are thinker-stage variants, not painter ones" >&2; exit 1; }
      RUN=mnist_mmdit_painter_p16$PV
      train experiment=mnist_mmdit_painter $PSIDE $STAGE1 eval.eval_every=10000 eval_callbacks.0.num_samples=1024
    else
      # the thinker always sees the puzzle (no condition dropout); the painter is blinded instead
      if [[ $KV == 1 ]]; then RUN=mnist_thinker_mmdit_p16$PV${TV}_temb; TRANS="translator=painter_attention"
      else RUN=mnist_thinker_mmdit_p16$PV${TV}_chain_temb; TRANS=""; fi
      [[ $NOCOND == 1 && $TV == *_hidden* ]] && {
        echo "$RUN: _hidden needs a painter with a condition stream (its hidden states carry the puzzle)" >&2; exit 1; }
      [[ $ISDDPM == 0 && $TV == *_tmax60* ]] && { echo "$RUN: _tmax60 needs a _ddpm or _all painter" >&2; exit 1; }
      [[ $TV == *_seex0* && -z $BLIND ]] && { echo "$RUN: _seex0 with _cond would show the painter the answer" >&2; exit 1; }
      [[ $TV == *_seex0* && $TV == *_tx0* ]] && { echo "$RUN: _seex0 and _tx0 are two ways to the same input" >&2; exit 1; }
      [[ $TV == *_cur[0-9]* && ( $TV == *_tx0* || $TV == *_seex0* ) ]] && {
        echo "$RUN: _cur<n> replaces x_t, not with _tx0 / _seex0" >&2; exit 1; }
      [[ $TV == *_lam[0-9]* && ( $TV == *_cur[0-9]* || $TV == *_tx0* || $TV == *_seex0* ) ]] && {
        echo "$RUN: _lam<p> replaces x_t, not with _cur / _tx0 / _seex0" >&2; exit 1; }
      [[ $TV == *_joint* && $TV == *_dist* ]] && {
        echo "$RUN: _joint trains the painter; _dist<teacher> assumes its frozen one" >&2; exit 1; }
      [[ $TV == *_jointw* && "$PV$TV" != _cond_act_jointw ]] && {
        echo "$RUN: _jointw warm-starts from ..._p16_cond_act @10k: only mnist_thinker_p16_cond_act_jointw" >&2; exit 1; }
      [[ ( $TV == *_mix[0-9]* || $TV == *_pair[0-9]* ) && $TV != *_tx0* ]] && {
        echo "$RUN: _mix<p> / _pair<w> need _tx0 (the teacher's view)" >&2; exit 1; }
      [[ $TV == *_pair[0-9]* && $TV != *_act_*pair* ]] && { echo "$RUN: _pair<w> needs _act before it" >&2; exit 1; }
      [[ $TV == *_pair[0-9]* && $TV == *_mix[0-9]* ]] && { echo "$RUN: _pair<w> reads both views, not _mix" >&2; exit 1; }
      [[ $TV == *_epair[0-9]* && ( $TV != *_act_*epair* || $TV != *_tx0* || $TV == *_mix[0-9]* || $TV == *_pair[0-9]* ) ]] && {
        echo "$RUN: _epair<w> needs _act before it and _tx0, and not _mix / _pair" >&2; exit 1; }
      [[ ( $TV == *_esep* || $TV == *_pred[0-9]* ) && $TV != *_epair[0-9]* ]] && {
        echo "$RUN: _esep / _pred<h> need _epair<w>" >&2; exit 1; }
      [[ $TV == *_cm[0-9]* && $TV != *_esep* ]] && { echo "$RUN: _cm<β> needs _esep" >&2; exit 1; }
      [[ $TV == *_klt[0-9]* && $TV != *_gram[0-9]* ]] && { echo "$RUN: _klt<nats> needs _gram<beta>" >&2; exit 1; }
      [[ ( $TV == *_hm[0-9]* || $TV == *_nohalt* || $TV == *_rhalt[0-9]* ) && $TV != *_act_* ]] && {
        echo "$RUN: _hm / _nohalt / _rhalt need _act (the halt head)" >&2; exit 1; }
      [[ $TV == *_rhalt[0-9]* && $TV != *_dist* ]] && { echo "$RUN: _rhalt<p> is implemented for _dist* only" >&2; exit 1; }
      [[ $TV == *_gram* && $TV != *_act_*gram* ]] && { echo "$RUN: _gram<beta> needs _act before it" >&2; exit 1; }
      [[ $TV == *_gramch* && $TV != *_gram[0-9]* ]] && { echo "$RUN: _gramch needs _gram<beta>" >&2; exit 1; }
      [[ $TV == *_pstate* && $TV != *_gram[0-9]* ]] && { echo "$RUN: _pstate needs _gram<beta>" >&2; exit 1; }
      [[ $TV == *_dist* && $TV != *_act_*dist* ]] && { echo "$RUN: _dist<teacher> needs _act before it" >&2; exit 1; }
      [[ -n $DIST_COND && $PV != "$DIST_PV" ]] && {
        echo "$RUN: the teacher's painter is mnist_mmdit_painter_p16$DIST_PV, not ..._p16$PV" >&2; exit 1; }
      [[ $DIST_COND == 1 && -n $BLIND ]] && { echo "$RUN: _distXc's teacher kept the painter's condition: add _cond" >&2; exit 1; }
      [[ $DIST_COND == 0 && -z $BLIND ]] && { echo "$RUN: this teacher had the painter blinded: drop _cond" >&2; exit 1; }
      # eval samples with 5 steps; DDPM painters also start at t=99 (see the header)
      if [[ $ISDDPM == 1 ]]; then STAGE2="$STAGE2 sampling.num_inference_steps=5 +diffusion.timestep_spacing=trailing"
      else STAGE2="$STAGE2 sampling.num_inference_steps=5"; fi
      train $THINKER_IN $TRANS painter.checkpoint=$PAINTER_CKPT $PSIDE $STAGE2 \
        painter.steer_from_block=$STEER painter.steer_to_block=${STEER_TO:-null} \
        translator.num_blocks=$(( ${STEER_TO:-$DEPTH} - STEER )) translator.painter_grid=9 \
        translator.hidden_dim=$WIDTH translator.with_timestep_emb=true \
        $BLIND painter.label_drop_rate=0.0 $JOINT $MNIST_EVAL
    fi ;;
  mnist_thinker_dit_residual_*)
    # bisection: our steering pipeline on the working DiT-direct painter (ResidualSteeredDiTPainter);
    # suffixes: _steer0|_steer1 (required), _logits (raw translator input, as DiT-direct), _ditopt
    # (DiT-direct's encoder/translator optimizer) — with both, the translator matches DiT-direct's
    STEER=""; EXTRA=""
    for tok in $(echo "${RUN#mnist_thinker_dit_residual_}" | tr '_' ' '); do
      case $tok in
        steer0) STEER=0 ;;
        steer1) STEER=1 ;;
        logits) EXTRA="$EXTRA translator.bridge_mode=logits" ;;
        ditopt) EXTRA="$EXTRA painter.optim_cfg.lr=3e-5 painter.optim_cfg.warmup_steps=1000 +painter.optim_cfg.eps=3.84e-6" ;;
        act) EXTRA="$EXTRA mode=thinker_act thinker.with_halt_head=true" ;;
        *) echo "unknown variant '$tok' in $RUN" >&2; exit 1 ;;
      esac
    done
    [[ -z $STEER ]] && { echo "$RUN: needs _steer0 or _steer1" >&2; exit 1; }
    train experiment=mnist_thinker_dit_residual painter.checkpoint=runs/mnist_dit_painter_pixel/checkpoint_final.pt \
      painter.steer_from_block=$STEER translator.num_blocks=$((3 - STEER)) $EXTRA $MNIST_EVAL ;;
  mnist_thinker_dit_direct_base)
    # W&B rxd1mal3 (mnist_thinker_dit_direct, the working DiT run) exactly, but with the thinker_base
    # training loop our runs use instead of thinker_act + halt head: the fair reference for them
    train experiment=mnist_thinker_dit_direct painter.checkpoint=runs/mnist_dit_painter_pixel/checkpoint_final.pt \
      condition_encoder=x0_hint_v1 condition_encoder.threshold=80 +condition_encoder.enabled=false \
      condition_encoder.inner.with_timestep_emb=false thinker.optim_cfg.weight_decay=0.3 train.seed=1 $MNIST_EVAL ;;
  clevr_unet_condpainter)  # exactly W&B 0il6x2cq's config, but the painter keeps its object conditioning
    RUN=clevr_thinker_v1_centroidmaskfused_x0hint_t80_sliced_biggrid_condpainter
    clevr_train experiment=clevr_thinker_v1_controlnet painter.checkpoint=runs/clevr_unet_big/checkpoint_step-80000.pt \
      "backbone.block_out_channels=[128,256,512]" condition_encoder=object_feature_v1_centroidmask_presence_fused_x0hint \
      condition_encoder.threshold=80 translator=controlnet_clevr_v1_sliced "translator.painter_channels=[128,256,512]" \
      thinker.seq_len=266 data.include_centroid_mask=true data.centroid_mask_presence_only=true ;;
  clevr_thinker)
    RUN=clevr_thinker_mmdit_norm
    clevr_train experiment=clevr_thinker_mmdit painter.checkpoint=$CLEVR_PAINTER $CLEVR_EVAL ;;
  clevr_thinker_steercond)
    RUN=clevr_thinker_mmdit_norm_steercond
    clevr_train experiment=clevr_thinker_mmdit translator.steer_cond=true painter.checkpoint=$CLEVR_PAINTER $CLEVR_EVAL ;;
  clevr_thinker_cnn*)
    STAGE2=""; TV=""; BLIND="+train.force_unconditional_painter=true"
    for tok in $(echo "${RUN#clevr_thinker_cnn}" | tr '_' ' '); do
      case $tok in
        steer[0-9]*) STAGE2="$STAGE2 painter.steer_from_block=${tok#steer} translator.num_blocks=$(( 12 - ${tok#steer} ))"
                     TV="${TV}_$tok" ;;
        tn[0-9]*) STAGE2="$STAGE2 translator.input_noise_std=${tok#tn}"; TV="${TV}_$tok" ;;
        bsx[0-9]*) STAGE2="$STAGE2 train.gradient_accumulation_steps=$(( 3 * ${tok#bsx} ))"; TV="${TV}_$tok" ;;
        fp32) STAGE2="$STAGE2 painter.painter_dtype=null"; TV="${TV}_$tok" ;;
        act) STAGE2="$STAGE2 mode=thinker_act thinker.with_halt_head=true"; TV="${TV}_$tok" ;;
        cond) BLIND=""; TV="${TV}_$tok" ;;
        sc) STAGE2="$STAGE2 translator.steer_cond=true"; TV="${TV}_$tok" ;;
        sco) STAGE2="$STAGE2 translator.steer_cond=true translator.steer_image=false"; TV="${TV}_$tok" ;;
        joint) STAGE2="$STAGE2 painter.freeze=false painter.checkpoint=null painter.label_drop_rate=0.1"
               STAGE2="$STAGE2 +train.painter_grad_clip=1.0 train.num_steps=200000"; TV="${TV}_$tok" ;;
        lr[0-9]*) STAGE2="$STAGE2 thinker.optim_cfg.lr=${tok#lr}"; TV="${TV}_$tok" ;;
        wd[0-9]*) STAGE2="$STAGE2 thinker.optim_cfg.weight_decay=${tok#wd}"; TV="${TV}_$tok" ;;
        tx0) STAGE2="$STAGE2 +train.thinker_sees_x0=x_noisy"
             STAGE2="$STAGE2 +eval_callbacks.0.with_target_image=true +eval_callbacks.1.with_target_image=true"
             TV="${TV}_$tok" ;;
        cur[0-9]*rd) n=${tok#cur}; STAGE2="$STAGE2 +train.thinker_sees_x0=x_noisy +train.thinker_x0_ramp_steps=${n%rd}"
                     STAGE2="$STAGE2 +train.thinker_x0_ramp_knots=$CLEVR_RD_KNOTS +eval_callbacks.1.with_target_image=true"
                     STAGE2="$STAGE2 +eval_callbacks.1.also_at_ramp_lam=true"; TV="${TV}_$tok" ;;
        distX|distXc) [[ $tok == distX ]] && T=$CLEVR_DIST_X || T=$CLEVR_DIST_XC
                      STAGE2="$STAGE2 mode=thinker_act_distill +train.distill_teacher_checkpoint=$T"
                      STAGE2="$STAGE2 +train.distill_teacher_sees_x0=x_noisy"; TV="${TV}_$tok" ;;
        dpw[0-9]*) STAGE2="$STAGE2 +train.distill_painter_weight=${tok#dpw}"; TV="${TV}_$tok" ;;
        cvx[0-9]*) STAGE2="$STAGE2 +train.distill_cvae_posterior=x0 +train.distill_cvae_kl_weight=${tok#cvx}"; TV="${TV}_$tok" ;;
        cvt[0-9]*) STAGE2="$STAGE2 +train.distill_cvae_posterior=teacher_code +train.distill_cvae_kl_weight=${tok#cvt}"
                   TV="${TV}_$tok" ;;
        zt) STAGE2="$STAGE2 +train.distill_cvae_z_decoder=per_token"; TV="${TV}_$tok" ;;
        dw[0-9]*) STAGE2="$STAGE2 +train.distill_weight=${tok#dw}"; TV="${TV}_$tok" ;;
        kt[0-9]*) STAGE2="$STAGE2 +train.distill_cvae_kl_target=${tok#kt}"; TV="${TV}_$tok" ;;
        lp) STAGE2="$STAGE2 +train.distill_cvae_prior=learned"; TV="${TV}_$tok" ;;
        *) echo "unknown variant '$tok' in $RUN" >&2; exit 1 ;;
      esac
    done
    RUN=clevr_thinker_mmdit_cnn$TV
    [[ $TV =~ _cv[xt][0-9] && $TV != *_dist* ]] && { echo "$RUN: _cvx/_cvt need _distX/_distXc" >&2; exit 1; }
    [[ $TV == *_dist* && $TV != *_act_*dist* ]] && { echo "$RUN: _distX/_distXc need _act before them" >&2; exit 1; }
    [[ $TV == *_dpw[0-9]* && $TV != *_dist* ]] && { echo "$RUN: _dpw<w> needs _distX/_distXc" >&2; exit 1; }
    [[ $TV == *_zt* && ! $TV =~ _cv[xt][0-9] ]] && { echo "$RUN: _zt needs _cvx<b> / _cvt<b>" >&2; exit 1; }
    [[ $TV =~ _kt[0-9] && ! $TV =~ _cv[xt][0-9] ]] && { echo "$RUN: _kt<nats> needs _cvx<b> / _cvt<b>" >&2; exit 1; }
    [[ $TV =~ _kt[0-9] && $TV =~ _cv[xt]0(_|$) ]] && { echo "$RUN: _kt<nats> needs b > 0 (beta's start)" >&2; exit 1; }
    [[ $TV =~ _lp(_|$) && ! $TV =~ _cv[xt][0-9] ]] && { echo "$RUN: _lp needs _cvx<b> / _cvt<b>" >&2; exit 1; }
    [[ $TV =~ _dw0(_|$) && $TV != *_dpw[0-9]* ]] && { echo "$RUN: _dw0 needs _dpw<w> (else nothing is trained)" >&2; exit 1; }
    [[ $TV =~ _distXc(_|$) && -n $BLIND ]] && { echo "$RUN: _distXc's teacher kept the painter's condition: add _cond" >&2; exit 1; }
    [[ $TV =~ _distX(_|$) && -z $BLIND ]] && { echo "$RUN: _distX's teacher had the painter blinded: drop _cond" >&2; exit 1; }
    [[ $TV == *_joint* && $TV == *_dist* ]] && { echo "$RUN: _joint trains the painter; _dist assumes its frozen one" >&2; exit 1; }
    [[ $TV =~ _cur[0-9]+rd && ( $TV == *_tx0* || $TV == *_dist* || $TV == *_joint* ) ]] && {
      echo "$RUN: _cur<n>rd replaces x_t (not with _tx0) on the frozen painter (not with _dist / _joint)" >&2; exit 1; }
    clevr_train experiment=clevr_thinker_mmdit_cnn painter.checkpoint=$CLEVR_PAINTER $BLIND $STAGE2 $CLEVR_EVAL ;;
  *)
    echo "unknown run '$RUN' (see the header of $0)" >&2; exit 1 ;;
esac
