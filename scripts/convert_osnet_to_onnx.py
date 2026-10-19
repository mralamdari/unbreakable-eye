import torch
import torchreid

PTH_PATH = "models/osnet/osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"      # <- path to the .pth you downloaded
ONNX_PATH = "models/osnet/osnet_ain_x1_0_msmt17_256x128.onnx"    # <- output file
MODEL_NAME = "osnet_ain_x1_0_msmt17_256x128"        # <- must match the checkpoint (e.g. osnet_ain_x1_0, osnet_ibn_x1_0, osnet_x1_0...)

model = torchreid.models.build_model(name=MODEL_NAME, num_classes=1000, pretrained=False)
torchreid.utils.load_pretrained_weights(model, PTH_PATH)
model.eval()

dummy_input = torch.randn(1, 3, 256, 128)
torch.onnx.export(model, dummy_input, ONNX_PATH, input_names=["input"], output_names=["embedding"])

print("Saved:", ONNX_PATH)