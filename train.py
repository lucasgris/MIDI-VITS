import os
import json
import argparse
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler

import commons
import utils
from data_utils import MidiAudioLoader, MidiAudioCollate
from models import SynthesizerTrn, MultiPeriodDiscriminator
from losses import generator_loss, discriminator_loss, feature_loss, kl_loss
from mel_processing import mel_spectrogram_torch, spec_to_mel_torch

torch.backends.cudnn.benchmark = True
global_step = 0


def main():
    """Single GPU Training"""
    assert torch.cuda.is_available(), "CPU training is not allowed."
    hps = utils.get_hparams()

    logger = utils.get_logger(hps.model_dir)
    logger.info(hps)
    utils.check_git_hash(hps.model_dir)

    writer = SummaryWriter(log_dir=hps.model_dir)
    writer_eval = SummaryWriter(log_dir=os.path.join(hps.model_dir, "eval"))

    torch.manual_seed(hps.train.seed)
    device = torch.device("cuda")

    # Load dataset
    train_dataset = MidiAudioLoader(hps.data.training_files, hps)
    collate_fn = MidiAudioCollate(hps)
    train_loader = DataLoader(
        train_dataset, num_workers=16, shuffle=True, pin_memory=True,
        batch_size=hps.train.batch_size, collate_fn=collate_fn
    )

    eval_dataset = MidiAudioLoader(hps.data.validation_files, hps)
    eval_loader = DataLoader(
        eval_dataset, num_workers=0, shuffle=False, batch_size=hps.train.batch_size,
        pin_memory=True, drop_last=False, collate_fn=collate_fn
    )

    # Load models
    net_g = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        **hps.model
    ).to(device)

    net_d = MultiPeriodDiscriminator(getattr(hps.model, 'use_spectral_norm', False)).to(device)

    optim_g = torch.optim.AdamW(
        net_g.parameters(), hps.train.learning_rate,
        betas=hps.train.betas, eps=hps.train.eps
    )
    optim_d = torch.optim.AdamW(
        net_d.parameters(), hps.train.learning_rate,
        betas=hps.train.betas, eps=hps.train.eps
    )

    finetune_decoder_path = getattr(hps.model, 'finetune_decoder_path', None)
    if finetune_decoder_path is not None:
        print(f"Loading pretrained decoder from {finetune_decoder_path}")
        net_g.dec.load_state_dict(torch.load(finetune_decoder_path)['generator'], strict=False)

    try:
        _, _, _, epoch_str = utils.load_checkpoint(utils.latest_checkpoint_path(hps.model_dir, "G_*.pth"), net_g, optim_g)
        _, _, _, epoch_str = utils.load_checkpoint(utils.latest_checkpoint_path(hps.model_dir, "D_*.pth"), net_d, optim_d)
        global_step = (epoch_str - 1) * len(train_loader)
    except:
        epoch_str = 1
        global_step = 0
        
    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=hps.train.lr_decay, last_epoch=epoch_str - 2)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=hps.train.lr_decay, last_epoch=epoch_str - 2)

    scaler = GradScaler(enabled=hps.train.fp16_run)

    for epoch in range(epoch_str, hps.train.epochs + 1):
        train_and_evaluate(epoch, hps, [net_g, net_d], [optim_g, optim_d], [scheduler_g, scheduler_d], scaler, [train_loader, eval_loader], logger, [writer, writer_eval])
        scheduler_g.step()
        scheduler_d.step()


def train_and_evaluate(epoch, hps, nets, optims, schedulers, scaler, loaders, logger, writers):
    global global_step

    net_g, net_d = nets
    optim_g, optim_d = optims
    train_loader, eval_loader = loaders
    writer, writer_eval = writers
    device = torch.device("cuda")

    net_g.train()
    net_d.train()

    for batch_idx, items in enumerate(train_loader):
        try:
            if getattr(hps.model, 'use_spk', False):
                c, spec, y, spk, style_id = items
                g = spk.to(device, non_blocking=True)
            else:
                c, spec, y, style_id = items
                g = None
            
            # Só usar style_id se condicionamento por estilo estiver habilitado
            if getattr(hps.model, 'cond_style', False):
                style_id = style_id.to(device)
            else:
                style_id = None
                
            spec, y = spec.to(device, non_blocking=True), y.to(device, non_blocking=True)
            c = c.to(device, non_blocking=True)

            mel = spec_to_mel_torch(
                spec, hps.data.filter_length, hps.data.n_mel_channels,
                hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax
            )

            with autocast(enabled=hps.train.fp16_run):
                y_hat, ids_slice, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(c, spec, g=g, style_id=style_id)

                y_mel = commons.slice_segments(mel, ids_slice, hps.train.segment_size // hps.data.hop_length)
                y_hat_mel = mel_spectrogram_torch(
                    y_hat.squeeze(1), hps.data.filter_length, hps.data.n_mel_channels,
                    hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
                    hps.data.mel_fmin, hps.data.mel_fmax
                )
                y = commons.slice_segments(y, ids_slice * hps.data.hop_length, hps.train.segment_size)

                y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())
                with autocast(enabled=False):
                    loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(y_d_hat_r, y_d_hat_g)
                    loss_disc_all = loss_disc

            optim_d.zero_grad()
            scaler.scale(loss_disc_all).backward()
            scaler.step(optim_d)
            with autocast(enabled=hps.train.fp16_run):
                y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
                with autocast(enabled=False):
                    loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                    loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                    loss_fm = feature_loss(fmap_r, fmap_g)
                    loss_gen, losses_gen = generator_loss(y_d_hat_g)
                    loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl

            optim_g.zero_grad()
            scaler.scale(loss_gen_all).backward()
            scaler.step(optim_g)
            scaler.update()
        
        except Exception as e:
            print(f"Warning: Error in batch {batch_idx}, skipping batch. Error: {e}")
            # Clear any gradients that might be accumulated
            optim_g.zero_grad()
            optim_d.zero_grad()
            # Continue to next batch
            continue

        if global_step % hps.train.log_interval == 0:
            lr = optim_g.param_groups[0]['lr']
            losses = [loss_disc, loss_gen, loss_fm, loss_mel, loss_kl]
            logger.info(f"Train Epoch: {epoch} [{100. * batch_idx / len(train_loader):.0f}%]")
            logger.info({
                "loss_disc": loss_disc.item(),
                "loss_gen": loss_gen.item(),
                "loss_fm": loss_fm.item(),
                "loss_mel": loss_mel.item(),
                "loss_kl": loss_kl.item(),
                "global_step": global_step,
                "learning_rate": lr
            })
            
            scalar_dict = {"loss/g/total": loss_gen_all, "loss/d/total": loss_disc_all, "learning_rate": lr}
            scalar_dict.update({"loss/g/fm": loss_fm, "loss/g/mel": loss_mel, "loss/g/kl": loss_kl})
            scalar_dict.update({"loss/g/{}".format(i): v for i, v in enumerate(losses_gen)})
            scalar_dict.update({"loss/d_r/{}".format(i): v for i, v in enumerate(losses_disc_r)})
            scalar_dict.update({"loss/d_g/{}".format(i): v for i, v in enumerate(losses_disc_g)})
            image_dict = { 
                "slice/mel_org": utils.plot_spectrogram_to_numpy(y_mel[0].data.cpu().numpy()),
                "slice/mel_gen": utils.plot_spectrogram_to_numpy(y_hat_mel[0].data.cpu().numpy()), 
                "all/mel": utils.plot_spectrogram_to_numpy(mel[0].data.cpu().numpy()),
            }
            utils.summarize(
                writer=writer,
                global_step=global_step, 
                images=image_dict,
                scalars=scalar_dict)

        if global_step % hps.train.eval_interval == 0:
            evaluate(hps, net_g, eval_loader, writer_eval)
            utils.save_checkpoint(net_g, optim_g, hps.train.learning_rate, epoch, os.path.join(hps.model_dir, f"G_{global_step}.pth"))
            utils.save_checkpoint(net_d, optim_d, hps.train.learning_rate, epoch, os.path.join(hps.model_dir, f"D_{global_step}.pth"))
        
        global_step += 1

    logger.info(f"====> Epoch: {epoch}")


def evaluate(hps, generator, eval_loader, writer_eval):
    generator.eval()
    device = torch.device("cuda")

    with torch.no_grad():
        for batch_idx, items in enumerate(eval_loader):
            if getattr(hps.model, 'use_spk', False):
                c, spec, y, g, style_id = items
                g = g.to(device)
            else:
                c, spec, y, style_id = items
                g = None
            
            # Só usar style_id se condicionamento por estilo estiver habilitado
            if getattr(hps.model, 'cond_style', False):
                style_id = style_id.to(device)
            else:
                style_id = None
                
            spec, y = spec.to(device), y.to(device)
            c = c.to(device)

            mel = spec_to_mel_torch(
                spec, hps.data.filter_length, hps.data.n_mel_channels,
                hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax
            )
            y_hat = generator.infer(c, g=g, style_id=style_id)

            y_hat_mel = mel_spectrogram_torch(
                y_hat.squeeze(1).float(),
                hps.data.filter_length,
                hps.data.n_mel_channels,
                hps.data.sampling_rate,
                hps.data.hop_length,
                hps.data.win_length,
                hps.data.mel_fmin,
                hps.data.mel_fmax
            )

            for i in range(min(len(y), getattr(hps.train, 'num_eval_examples', 5))):
                image_dict = {
                    f"gen/mel_{i}": utils.plot_spectrogram_to_numpy(y_hat_mel[i].cpu().numpy()),
                    f"gt/mel_{i}": utils.plot_spectrogram_to_numpy(mel[i].cpu().numpy()),
                    f"midi/{i}": utils.plot_spectrogram_to_numpy(c[i].cpu().numpy())
                }
                audio_dict = {
                    f"gen/audio_{i}": y_hat[i],
                    f"gt/audio_{i}": y[i]
                }
                utils.summarize(
                    writer=writer_eval,
                    global_step=global_step, 
                    images=image_dict,
                    audios=audio_dict,
                    audio_sampling_rate=hps.data.sampling_rate
                )
    generator.train()

if __name__ == "__main__":
    main()
