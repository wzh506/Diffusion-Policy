# from diffusion_policy.dataset.pusht_image_dataset import PushTImageDataset
# ds = PushTImageDataset(
#     horizon=16,
#     max_train_episodes=90,
#     pad_after=7,
#     pad_before=1,
#     seed=42,
#     val_ratio=0.02,
#     zarr_path='data/pusht/pusht_cchi_v7_replay.zarr'
# )
# print("Dataset loaded!")


# from diffusers import DiffusionPipeline
# import torch

# pipeline = DiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16)
# pipeline.to("cuda")
# pipeline("An image of a squirrel in Picasso style").images[0]


from torch import autocast
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4", use_auth_token=True)
pipe = pipe.to("cuda")

prompt = "a photo of an astronaut riding a horse on mars"
with autocast("cuda"):
    image = pipe(prompt).images[0]