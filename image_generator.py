from diffusers import StableDiffusionPipeline
import torch

# Load model
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32
)

# Use CPU
pipe = pipe.to("cpu")

# Text Prompt
prompt = "A futuristic city at night with flying cars"

# Generate Image
image = pipe(prompt).images[0]

# Save Image
image.save("generated_image.png")

print("Image generated successfully!")