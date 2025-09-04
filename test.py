from diffusion_policy.dataset.pusht_image_dataset import PushTImageDataset
ds = PushTImageDataset(
    horizon=16,
    max_train_episodes=90,
    pad_after=7,
    pad_before=1,
    seed=42,
    val_ratio=0.02,
    zarr_path='data/pusht/pusht_cchi_v7_replay.zarr'
)
print("Dataset loaded!")