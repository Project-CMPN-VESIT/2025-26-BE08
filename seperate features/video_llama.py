# import torch
# from transformers import AutoModelForCausalLM, AutoProcessor, AutoModel, AutoImageProcessor

# model_name = "DAMO-NLP-SG/VideoLLaMA3-2B"

# # model = AutoModelForCausalLM.from_pretrained(
# #     model_name,
# #     trust_remote_code=True,
# #     device_map="auto",
# #     torch_dtype=torch.bfloat16,
# #     # attn_implementation="flash_attention_2",
# # )
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     trust_remote_code=True,
#     device_map="auto",
#     # dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
# )
# processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
# video_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/videos/137848.mp4"
# question = "Describe this video in detail."

# # Video conversation
# conversation = [
#     {"role": "system", "content": "You are a helpful assistant."},
#     {
#         "role": "user",
#         "content": [
#             {"type": "video", "video": {"video_path": video_path, "fps": 1, "max_frames": 128}},
#             {"type": "text", "text": question},
#         ]
#     },
# ]

# inputs = processor(conversation=conversation, return_tensors="pt")
# # inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model.to(device)
# inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
# if "pixel_values" in inputs:
#     inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
# output_ids = model.generate(**inputs, max_new_tokens=128)
# response = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
# print(response)


import torch
from transformers import AutoModelForCausalLM, AutoProcessor

model_name = "DAMO-NLP-SG/VideoLLaMA3-2B"

# Since you don't have CUDA GPU, set max_memory for CPU only
max_memory = {"cpu": "15GB"}  # your RAM is ~16GB; leave a bit free

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    device_map="auto",
    max_memory=max_memory,
)

processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

video_path = "C:/Users/Ayush/Desktop/apps/inspix/textbased/videos/137848.mp4"
question = "Describe this video in detail."

conversation = [
    {"role": "system", "content": "You are a helpful assistant."},
    {
        "role": "user",
        "content": [
            {
                "type": "video",
                "video": {
                    "video_path": video_path,
                    "fps": 1,
                    "max_frames": 4,  # reduce frames drastically for CPU
                },
            },
            {"type": "text", "text": question},
        ],
    },
]

inputs = processor(conversation=conversation, return_tensors="pt")

# Do NOT convert inputs to GPU tensors, just leave as is (CPU)
# Also no need to manually move model, accelerate handles that

output_ids = model.generate(**inputs, max_new_tokens=128)

response = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

print("Response:", response)