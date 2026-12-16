import qai_hub as hub
import torch
from transformers import CLIPModel

from ex1_baseline import NAME, GalleryEncoder, QueryEncoder

DEVICE_NAME = "Google Pixel 7 Pro"  # replace with the official device when listed
ALPHA = 0.7                                   # your best alpha from ex1_baseline.py (1.0 for ILIAS)

QUERY_SPECS = dict(image=(1, 3, 512, 512), input_ids=((1, 77), "int32"))
GALLERY_SPECS = dict(image=(1, 3, 512, 512))


def device():
    return hub.Device(DEVICE_NAME)


def traced_encoders(alpha=ALPHA):
    """Return (query_traced, gallery_traced) TorchScript models."""
    clip = CLIPModel.from_pretrained(NAME).eval()
    img = torch.rand(1, 3, 512, 512)
    ids = torch.zeros(1, 77, dtype=torch.int32)
    with torch.no_grad():
        q = torch.jit.trace(QueryEncoder(clip, alpha), (img, ids))
        g = torch.jit.trace(GalleryEncoder(clip), img)
    return q, g


def main():
    q_traced, g_traced = traced_encoders()
    for name, model, specs in [("query_fp32", q_traced, QUERY_SPECS),
                               ("gallery_fp32", g_traced, GALLERY_SPECS)]:
        c = hub.submit_compile_job(model=model, device=device(), name=name,
                                   input_specs=specs, options="--target_runtime tflite")
        p = hub.submit_profile_job(model=c.get_target_model(), device=device(), name=name)
        print(f"{name}: compile job {c.job_id}, profile job {p.job_id}")


if __name__ == "__main__":
    main()