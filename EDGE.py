import multiprocessing
import os
import pickle
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
import wandb
from accelerate import Accelerator, DistributedDataParallelKwargs, state
from accelerate.state import AcceleratorState
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.dance_dataset import AISTPPDataset
from dataset.preprocess import increment_path
from model.adan import Adan
from model.diffusion import GaussianDiffusion
from model.model import DanceDecoder
from vis import SMPLSkeleton


def wrap(x):
    return {f"module.{key}": value for key, value in x.items()}


def maybe_wrap(x, num_processes):
    # we only need to wrap the model if we are using DDP
    return wrap(x) if num_processes > 1 else x


class EDGE:
    def __init__(
        self,
        feature_type,
        checkpoint_path="",
        is_training=False,
        EMA=True,
        learning_rate=4e-4,
        weight_decay=0.02,
    ):
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
        state = AcceleratorState()
        num_processes = state.num_processes
        self.rank = int(os.environ.get("RANK", 0))
        
        self.start_epoch = 1
        
        use_baseline_feats = feature_type == "baseline"

        pos_dim = 3 # 3d root position
        rot_dim = 24 * 6  # 24 joints, 6dof
        self.repr_dim = repr_dim = pos_dim + rot_dim + 4 # representation dimension: 3d position + 24 joints + 4 binary foot contacts

        music_feature_dim = 35 if use_baseline_feats else 4800 # 35 if using librosa features, 4800 if using jukebox features

        horizon_seconds = 5 # 5 seconds of dance
        FPS = 30 # 30 frames per second
        self.horizon = horizon = horizon_seconds * FPS # 150 frames

        self.accelerator.wait_for_everyone()

        self.normalizer = None
        self.checkpoint = None
        if checkpoint_path != "":
            print(f"Loading checkpoint from {checkpoint_path}")
            self.checkpoint = torch.load(
                checkpoint_path, map_location=self.accelerator.device
            )
            print("Checkpoint loaded successfully")
            print("Loading normalizer from checkpoint")
            self.normalizer = self.checkpoint["normalizer"]

        model = DanceDecoder(
            nfeats=repr_dim, # number of features in the input sequence 
            seq_len=horizon, # sequence length (150 frames)
            latent_dim=512,  # latent dimension
            ff_size=1024,    # feedforward size
            num_layers=8,    # number of layers
            num_heads=8,     # number of attention heads (8 heads per layer)
            dropout=0.1,     # dropout rate
            music_feature_dim=music_feature_dim, # dimension of the conditioning features
            trajectory_feature_dim=3,            # dimension of the trajectory features
            mask_rate=0.25,                      # mask rate for the trajectory features
            activation=F.gelu,                   # activation function
        )

        smpl = SMPLSkeleton(self.accelerator.device)
        diffusion = GaussianDiffusion(
            model,
            horizon,
            repr_dim,
            smpl,
            schedule="cosine",
            n_timestep=1000,
            predict_epsilon=False, # predict noise instead of the original data
            loss_type="l2",
            use_p2=False,
            cond_drop_prob=0.25,
            guidance_weight=2,
            normalizer=self.normalizer,
            accelerator=self.accelerator,
        )

        print(
            "Model has {} parameters".format(sum(y.numel() for y in model.parameters()))
        )

        self.model = self.accelerator.prepare(model)
        self.diffusion = diffusion.to(self.accelerator.device)
        self.diffusion.model = self.model  # Update diffusion to use the wrapped model

        optim = Adan(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.optim = self.accelerator.prepare(optim)

        if self.checkpoint is not None:
            print("Loading model weights from checkpoint")
            # If we are resuming TRAINING, we MUST load the raw model state.
            if is_training:
                print("Loading raw model state from checkpoint")
                weights_to_load = self.checkpoint["model_state_dict"]
                self.model.load_state_dict(wrap(weights_to_load))
            # Otherwise (for inference), we load the EMA weights by default.
            else:
                print("Loading EMA model state from checkpoint")
                weights_to_load = self.checkpoint["ema_state_dict" if EMA else "model_state_dict"]
                self.model.load_state_dict(maybe_wrap(weights_to_load, num_processes))
            print("Model weights loaded successfully")
            
            # Only load the optimizer state if we are resuming TRAINING.
            if is_training:
                print("Loading optimizer state from checkpoint")
                self.optim.load_state_dict(self.checkpoint["optimizer_state_dict"])
            
            # Load the EMA weights if we are resuming TRAINING.
            if is_training and "ema_state_dict" in self.checkpoint:
                print("Loading EMA state from checkpoint")
                self.diffusion.master_model.load_state_dict(self.checkpoint["ema_state_dict"])
                                        
            if is_training and "epoch" in self.checkpoint:
                self.start_epoch = self.checkpoint["epoch"] + 1
            elif is_training:
                # if epoch not in checkpoint, try to infer from filename
                try:
                    filename = os.path.basename(checkpoint_path)
                    epoch_str = filename.split("-")[-1].split(".")[0]
                    self.start_epoch = int(epoch_str) + 1
                    print(f"Epoch not found in checkpoint, inferred start epoch {self.start_epoch} from filename.")
                except (ValueError, IndexError):
                    print("Could not infer epoch from checkpoint filename. Starting from epoch 1.")
                    self.start_epoch = 1

    def eval(self):
        self.diffusion.eval()

    def train(self):
        self.diffusion.train()

    def prepare(self, objects):
        return self.accelerator.prepare(*objects)

    def train_loop(self, opt):
        for k, v in vars(opt).items():
            config = {k: v for k, v in vars(opt).items()}
        config["learning_rate"] = self.optim.defaults["lr"]
        config["weight_decay"] = self.optim.defaults["weight_decay"]
        
        # load datasets
        train_tensor_dataset_path = os.path.join(
            opt.processed_data_dir, f"train_tensor_dataset.pkl"
        )
        test_tensor_dataset_path = os.path.join(
            opt.processed_data_dir, f"test_tensor_dataset.pkl"
        )
        if (
            not opt.no_cache
            and os.path.isfile(train_tensor_dataset_path)
            and os.path.isfile(test_tensor_dataset_path)
        ):
            train_dataset = pickle.load(open(train_tensor_dataset_path, "rb"))
            test_dataset = pickle.load(open(test_tensor_dataset_path, "rb"))
        else:
            train_dataset = AISTPPDataset(
                data_path=opt.data_path,
                backup_path=opt.processed_data_dir,
                train=True,
                force_reload=opt.force_reload,
            )
            test_dataset = AISTPPDataset(
                data_path=opt.data_path,
                backup_path=opt.processed_data_dir,
                train=False,
                normalizer=train_dataset.normalizer,
                force_reload=opt.force_reload,
            )
            # cache the dataset in case
            if self.accelerator.is_main_process:
                pickle.dump(train_dataset, open(train_tensor_dataset_path, "wb"))
                pickle.dump(test_dataset, open(test_tensor_dataset_path, "wb"))

        # set normalizer
        self.normalizer = test_dataset.normalizer
        self.diffusion.normalizer = self.normalizer

        # data loaders
        # decide number of workers based on cpu count
        num_cpus = multiprocessing.cpu_count()
        train_data_loader = DataLoader(
            train_dataset,
            batch_size=opt.batch_size,
            shuffle=True,
            num_workers=8, #min(int(num_cpus * 0.75), 8), # 32
            pin_memory=True,
            drop_last=True,
        )
        test_data_loader = DataLoader(
            test_dataset,
            batch_size=opt.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
        )

        train_data_loader = self.accelerator.prepare(train_data_loader)
        # boot up multi-gpu training. test dataloader is only on main process
        load_loop = (
            partial(tqdm, position=1, desc="Batch")
            if self.accelerator.is_main_process
            else lambda x: x
        )
        if self.accelerator.is_main_process:
            if opt.checkpoint and os.path.exists(opt.checkpoint):
                # if we're resuming, we need to save to the same folder
                save_dir = Path(opt.checkpoint).parent.parent
                # get wandb_id from checkpoint, with fallback for old checkpoints
                wandb_id = self.checkpoint.get("wandb_id", save_dir.name) if self.checkpoint else save_dir.name
                # The experiment name should match the wandb run id to avoid confusion
                opt.exp_name = wandb_id
            else:
                save_dir = str(increment_path(Path(opt.project) / opt.exp_name))
                opt.exp_name = save_dir.split("/")[-1]
                wandb_id = os.path.split(save_dir)[-1]
            
            # If a specific wandb ID is provided, use it
            if opt.wandb_id:
                wandb_id = opt.wandb_id

            wandb.init(
                project=opt.wandb_pj_name,
                name=opt.exp_name,
                config=config,
                id=wandb_id,
                resume="allow",
                settings=wandb.Settings(init_timeout=120)
            )
            save_dir = Path(save_dir)
            wdir = save_dir / "weights"
            wdir.mkdir(parents=True, exist_ok=True)

        self.accelerator.wait_for_everyone()
        for epoch in range(self.start_epoch, opt.epochs + 1):
            
            print(f"\n\n[Rank {self.rank}] Starting Epoch {epoch}", flush=True)
            
            avg_loss = 0
            avg_vloss = 0
            avg_fkloss = 0
            avg_footloss = 0
            avg_trajectoryloss = 0
            
            # train
            self.train()
            for step, (x, cond, filename, wavnames) in enumerate(
                load_loop(train_data_loader)
            ):
                # loss: reconstruction loss, v_loss: velocity loss, fk_loss: joint loss, foot_loss: foot contact loss
                total_loss, (loss, v_loss, fk_loss, foot_loss, trajectory_loss) = self.diffusion(
                    x, cond, t_override=None
                )
                self.optim.zero_grad()
                self.accelerator.backward(total_loss)

                self.optim.step()

                # ema update and train loss update only on main
                if self.accelerator.is_main_process:
                    avg_loss += loss.detach().cpu().numpy()
                    avg_vloss += v_loss.detach().cpu().numpy()
                    avg_fkloss += fk_loss.detach().cpu().numpy()
                    avg_footloss += foot_loss.detach().cpu().numpy()
                    avg_trajectoryloss += trajectory_loss.detach().cpu().numpy()
                    if step % opt.ema_interval == 0:
                        self.diffusion.ema.update_model_average(
                            self.diffusion.master_model, self.diffusion.model
                        )
            # Save model
            if (epoch % opt.save_interval) == 0:
                # everyone waits here for the val loop to finish ( don't start next train epoch early)
                self.accelerator.wait_for_everyone()
                # save only if on main thread
                if self.accelerator.is_main_process:
                    self.eval()
                    # log
                    avg_loss /= len(train_data_loader)
                    avg_vloss /= len(train_data_loader)
                    avg_fkloss /= len(train_data_loader)
                    avg_footloss /= len(train_data_loader)
                    avg_trajectoryloss /= len(train_data_loader)
                    log_dict = {
                        "Train Loss": avg_loss,
                        "V Loss": avg_vloss,
                        "FK Loss": avg_fkloss,
                        "Foot Loss": avg_footloss,
                        "Trajectory Loss": avg_trajectoryloss,
                    }
                    wandb.log(log_dict)
                    ckpt = {
                        "ema_state_dict": self.diffusion.master_model.state_dict(),
                        "model_state_dict": self.accelerator.unwrap_model(
                            self.model
                        ).state_dict(),
                        "optimizer_state_dict": self.optim.state_dict(),
                        "normalizer": self.normalizer,
                        "epoch": epoch,
                        "wandb_id": wandb_id,
                    }
                    torch.save(ckpt, os.path.join(wdir, f"train-{epoch}.pt"))
                    # generate a sample
                    render_count = 2
                    shape = (render_count, self.horizon, self.repr_dim)
                    print("Generating Sample")
                    # draw a music from the test dataset
                    (x, cond, filename, wavnames) = next(iter(test_data_loader))
                    for modal, value in cond.items():
                        cond[modal] = value[:render_count].to(self.accelerator.device)
                    self.diffusion.render_sample(
                        shape,
                        cond,
                        self.normalizer,
                        epoch,
                        os.path.join(opt.render_dir, "train_" + opt.exp_name),
                        name=wavnames[:render_count],
                        sound=True,
                    )
                    print(f"[MODEL SAVED at Epoch {epoch}]")
        if self.accelerator.is_main_process:
            wandb.run.finish()

    def render_sample(
        self, data_tuple, label, render_dir, render_count=-1, fk_out=None, render=True
    ):
        _, cond, wavname = data_tuple
        
        assert len(cond["music"].shape) == 3
        
        if render_count < 0:
            render_count = len(cond["music"])
        shape = (render_count, self.horizon, self.repr_dim)
        
        for modal, value in cond.items():
            if modal == "trajectory":
                cond[modal] = value.to(self.accelerator.device)
            else:
                cond[modal] = value[:render_count].to(self.accelerator.device)
            
        self.diffusion.render_sample(
            shape,
            cond,
            self.normalizer,
            label,
            render_dir,
            name=wavname[:render_count],
            sound=True,
            mode="long",
            fk_out=fk_out,
            render=render
        )
