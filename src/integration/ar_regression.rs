//! End-to-end AR **training** path: [`AutoRegressive::forward_regression`] (teacher-forced).
//!
//! This is the Regime-B objective wired up on a real forward: it shifts `z[0..T-1]` against the
//! next-tick soft code targets `probs[1..T]`, reduces the per-channel soft cross-entropy, and
//! returns the per-(batch, tick, channel) CE on the inner backend (the fn is autodiff-only — it
//! calls `.inner()` unconditionally). So it is exercised only on the autodiff device, and we
//! confirm the loss is finite and backpropagates to the AR's input projection.

use super::*;

const LPC: usize = 2; // latents per channel
const CODEBOOK: usize = 4;
const SEQ: usize = 3;

#[test]
fn teacher_forced_ar_loss_backpropagates_and_reports_per_channel_ce() {
    let device = Device::default().autodiff();
    let cfg = tiny_ar_config(LPC, CODEBOOK);
    let model = cfg.init(&device);
    let io = cfg.inner_io.clone();

    let io_dim = 16 * LPC; // AR input width
    let early = 16 * CODEBOOK; // AR output width (per-channel codebook categoricals)
    let inputs = Tensor::<3>::zeros([1, SEQ, io_dim], &device).add_scalar(0.1);
    // per-channel uniform soft targets (each channel's CODEBOOK entries sum to 1).
    let target_probs =
        Tensor::<3>::zeros([1, SEQ, early], &device).add_scalar(1.0 / CODEBOOK as f32);

    let (out, ce_per_channel, _caches) = model.forward_regression(
        inputs,
        None,
        target_probs,
        None,
        ar_caches(&cfg, 1, &device),
        io,
    );

    // loss keeps the autodiff graph; the per-channel CE comes back on the inner backend.
    assert!(out.loss.device().is_autodiff());
    assert!(all_finite(&out.loss));
    assert!(!ce_per_channel.device().is_autodiff());
    // next-tick shift ⇒ SEQ-1 target ticks, one CE per channel.
    assert_eq!([1, SEQ - 1, 16], ce_per_channel.dims());

    // gradients flow back to the AR's input projection.
    let grads = out.loss.backward();
    let g = model
        .in_proj
        .weight
        .val()
        .grad(&grads)
        .expect("AR in_proj should receive a gradient");
    assert!(all_finite(&g));
    assert_eq!(model.in_proj.weight.val().dims(), g.dims());
}

#[test]
fn shared_alphabet_rims_are_hand_derivable() {
    // Both factored rims with pinned weights, checked against the documented formulas:
    // input `slot ↦ slot·E` (shared embed), output `logits[ch, c] = q_ch·E'_c + b_c`
    // (shared readout). Plain device — the rims are memoryless per-slot maps.
    use burn::module::Param;
    let device = Device::default();
    let cfg = tiny_ar_config_factored(2, 4, 1); // lpc = 2, K = 4, d_z = 1
    let mut model = cfg.init(&device);

    // Input rim: E = [[2], [3]] ⇒ slot [z0, z1] ↦ 2·z0 + 3·z1. Channel ch feeds [1, ch].
    model.latent_embed.as_mut().unwrap().weight =
        Param::from_tensor(Tensor::<2>::from_floats([[2.0], [3.0]], &device));
    let mut x = vec![0.0f32; 16 * 2];
    for ch in 0..16 {
        x[2 * ch] = 1.0;
        x[2 * ch + 1] = ch as f32;
    }
    let x = Tensor::<1>::from_floats(x.as_slice(), &device).reshape([1, 1, 32]);
    let emb = model.embed_latents3(x);
    assert_eq!([1, 1, 16], emb.dims());
    for (ch, v) in emb.into_data().iter::<f32>().enumerate() {
        assert!((v - (2.0 + 3.0 * ch as f32)).abs() < 1e-5);
    }

    // Output rim: E' columns are the 4 codes, W = [[1,0,0,2],[0,1,0,0]], b = [.1,.2,.3,.4];
    // channel ch's query q = [ch, 1] ⇒ logits = [ch+0.1, 1.2, 0.3, 2·ch+0.4].
    let unembed = model.code_unembed.as_mut().unwrap();
    unembed.weight = Param::from_tensor(Tensor::<2>::from_floats(
        [[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 0.0]],
        &device,
    ));
    unembed.bias = Some(Param::from_tensor(Tensor::<1>::from_floats(
        [0.1, 0.2, 0.3, 0.4],
        &device,
    )));
    let mut q = vec![0.0f32; 16 * 2];
    for ch in 0..16 {
        q[2 * ch] = ch as f32;
        q[2 * ch + 1] = 1.0;
    }
    let q = Tensor::<1>::from_floats(q.as_slice(), &device).reshape([1, 1, 32]);
    let logits = model.expand_codes3(q);
    assert_eq!([1, 1, 16 * 4], logits.dims());
    let logits: Vec<f32> = logits.into_data().iter::<f32>().collect();
    for ch in 0..16 {
        let expected = [ch as f32 + 0.1, 1.2, 0.3, 2.0 * ch as f32 + 0.4];
        for c in 0..4 {
            assert!((logits[4 * ch + c] - expected[c]).abs() < 1e-5);
        }
    }
}

#[test]
fn tied_code_readout_is_the_frozen_codebook_and_the_shared_rims_train() {
    // The tie overwrites the shared readout with codebookᵀ and freezes it: after a full
    // teacher-forced backward, gradients must reach the shared input embed, the query
    // projection, and the per-code bias — and must NOT reach the tied alphabet.
    // Replicates the exact train topology: model on the CHECKPOINTING autodiff device,
    // codebook arriving from the PLAIN inference device — burn-dispatch panics on ops
    // mixing checkpointing strategies (a `from_inner` lift keeps the source's strategy
    // and trips "Autodiff strategy mismatch: Balanced vs None"), so the tie must
    // re-create the tensor on the model's own device.
    let device = Device::default().autodiff().gradient_checkpointing();
    let cfg = tiny_ar_config_factored(LPC, CODEBOOK, 3);
    let codebook = Tensor::<2>::from_floats(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]], // [K = 4, lpc = 2]
        &Device::default(),
    );
    let model = cfg.init(&device).tie_code_unembed(codebook.clone());
    let io = cfg.inner_io.clone();

    // the readout weight IS the transposed codebook (compared host-side — the weight
    // lives on the checkpointing autodiff device, the reference on the plain one).
    let w = model.code_unembed.as_ref().unwrap().weight.val();
    assert_eq!([LPC, CODEBOOK], w.dims());
    let wd: Vec<f32> = w.into_data().iter::<f32>().collect();
    let expected: Vec<f32> = codebook.transpose().into_data().iter::<f32>().collect();
    assert!(wd.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-6));

    let inputs = Tensor::<3>::zeros([1, SEQ, 16 * LPC], &device).add_scalar(0.1);
    let target_probs =
        Tensor::<3>::zeros([1, SEQ, 16 * CODEBOOK], &device).add_scalar(1.0 / CODEBOOK as f32);
    let (out, _ce, _caches) = model.forward_regression(
        inputs,
        None,
        target_probs,
        None,
        ar_caches(&cfg, 1, &device),
        io,
    );
    assert!(all_finite(&out.loss));

    let grads = out.loss.backward();
    let ge = model
        .latent_embed
        .as_ref()
        .unwrap()
        .weight
        .val()
        .grad(&grads);
    let ge = ge.expect("shared latent embed should receive a gradient");
    assert!(all_finite(&ge));
    assert_eq!([LPC, 3], ge.dims());
    let gq = model.early_out_proj.weight.val().grad(&grads);
    assert!(
        gq.expect("query projection should receive a gradient")
            .dims()
            == [2, 16 * LPC]
    );
    let unembed = model.code_unembed.as_ref().unwrap();
    let gb = unembed.bias.as_ref().unwrap().val().grad(&grads);
    let gb = gb.expect("per-code bias should receive a gradient");
    assert_eq!([CODEBOOK], gb.dims());
    // frozen: the tied alphabet gets NO gradient.
    assert!(unembed.weight.val().grad(&grads).is_none());
}

#[test]
fn the_two_gate_copy_rim_trains_and_keeps_its_frozen_pieces_frozen() {
    // prev_copy on the exact train topology (checkpointing autodiff device, tie + β
    // sourced from plain-device AE tensors): the teacher-forced loss must backprop into
    // the gate projection and the temporal rims, while the copy path's frozen pieces
    // (tied alphabet, β) receive no gradient.
    let device = Device::default().autodiff().gradient_checkpointing();
    let cfg = tiny_ar_config_factored(LPC, CODEBOOK, 3).with_prev_copy(true);
    let codebook = Tensor::<2>::from_floats(
        [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [-1.0, 0.0]], // [K = 4, lpc = 2]
        &Device::default(),
    );
    let model = cfg
        .init(&device)
        .tie_code_unembed(codebook)
        .source_copy_scale(Tensor::<1>::zeros([1], &Device::default()));
    let io = cfg.inner_io.clone();

    let inputs = Tensor::<3>::zeros([1, SEQ, 16 * LPC], &device).add_scalar(0.1);
    let target_probs =
        Tensor::<3>::zeros([1, SEQ, 16 * CODEBOOK], &device).add_scalar(1.0 / CODEBOOK as f32);
    let (out, ce, _caches) = model.forward_regression(
        inputs,
        None,
        target_probs,
        None,
        ar_caches(&cfg, 1, &device),
        io,
    );
    assert!(all_finite(&out.loss));
    assert!(all_finite(&ce));

    let grads = out.loss.backward();
    let gg = model
        .path_gate_proj
        .as_ref()
        .unwrap()
        .weight
        .val()
        .grad(&grads);
    let gg = gg.expect("the two-gate projection should receive a gradient");
    assert_eq!([2, 32], gg.dims());
    assert!(all_finite(&gg));
    assert!(
        model.early_out_proj.weight.val().grad(&grads).is_some(),
        "the gated temporal path must still train"
    );
    // frozen: neither the tied alphabet nor β accumulate gradient.
    let unembed = model.code_unembed.as_ref().unwrap();
    assert!(unembed.weight.val().grad(&grads).is_none());
    assert!(
        model
            .copy_scale
            .as_ref()
            .unwrap()
            .val()
            .grad(&grads)
            .is_none()
    );
}
