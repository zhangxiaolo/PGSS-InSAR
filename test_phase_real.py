
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import scipy.io as sio

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import load_config, resolve_device
from utils.dataloader_insar import get_realdata_loader
from utils.phase_vis import save_phase_visualization

PAD_MULTIPLE = 16


def build_3ch_input(phase, quality_model):
    """Build the 3-channel model input using the TorchScript phase quality module."""
    phase = np.asarray(phase, dtype=np.float32)

    t0 = time.time()
    cos_sin = np.stack([np.cos(phase), np.sin(phase)], axis=0)
    phase_t = torch.from_numpy(phase).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        quality = quality_model(phase_t).squeeze(0).squeeze(0).cpu()
    quality_time = time.time() - t0

    inp = np.concatenate([cos_sin, quality.numpy()[np.newaxis, :, :]], axis=0)
    return torch.from_numpy(inp).float(), quality, quality_time


@torch.no_grad()
def process_full_image(image_tensor, model, device, pad_multiple=PAD_MULTIPLE):
    """Run whole-image inference and return the (2, H, W) result and elapsed time."""
    _, H, W = image_tensor.shape
    mod = max(1, int(pad_multiple))
    pad_h = (mod - H % mod) % mod
    pad_w = (mod - W % mod) % mod
    x = image_tensor.unsqueeze(0).to(device)
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()

    out = model(x)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    infer_time = time.time() - t0

    if isinstance(out, (tuple, list)):
        out = out[0]
    out = out[0, :, :H, :W].cpu()
    return out, infer_time


def save_phase_results(input_phase, output_complex, quality, filename, save_dir):
    """Save input phase, denoised phase, and phase quality perception to a .mat file."""
    os.makedirs(save_dir, exist_ok=True)

    if isinstance(input_phase, torch.Tensor):
        input_phase = input_phase.detach().cpu().numpy()
    output_phase = torch.atan2(output_complex[1], output_complex[0]).detach().cpu().numpy()

    if isinstance(quality, torch.Tensor):
        quality = quality.detach().cpu().numpy()

    save_path = os.path.join(save_dir, f"{filename}_results.mat")
    sio.savemat(save_path, {
        'input_phase': input_phase,
        'denoised_phase': output_phase,
        'phase_quality_perception': quality
    })
    return save_path, input_phase, output_phase, quality


def main():
    opt = load_config('test_real_n2n_var',
                      description='MK-UNet InSAR real-data inference (3-channel phase quality perception)')
    print('=' * 60)
    print('PGSS-InSAR Real Data Processing')
    print('=' * 60)

    device = resolve_device(opt)
    if device.type != 'cpu':
        print(f"[warn] CPU TorchScript model only supports CPU; falling back: {device} -> cpu")
        device = torch.device('cpu')

    print(f"\nUsing device: {device}")

    checkpoint_path = os.path.join(opt.output.root, 'last.pt')
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    print('Loading TorchScript model: %s' % checkpoint_path)
    with open(checkpoint_path, 'rb') as f:
        model = torch.jit.load(f, map_location=device)
    model.eval()

    quality_path = os.path.join(opt.output.root, 'phase_quality_perception.pt')
    if not os.path.exists(quality_path):
        raise FileNotFoundError(f"Phase quality module not found: {quality_path}")
    print('Loading TorchScript phase quality module: %s' % quality_path)
    with open(quality_path, 'rb') as f:
        quality_model = torch.jit.load(f, map_location=device)
    quality_model.eval()

    results_dir = os.path.join(opt.data_real.output_dir, 'results')
    vis_dir = os.path.join(opt.data_real.output_dir, 'vis_results')
    os.makedirs(results_dir, exist_ok=True)

    loader = get_realdata_loader(
        data_dir=opt.data_real.data_dir,
        batchsize=1,
        num_workers=0,
    )

    total_quality_time = 0.0
    total_infer_time = 0.0
    total_files = 0

    for batch in tqdm(loader, desc="Processing"):
        phase = batch['phase'][0].numpy()
        filename = batch['filename'][0]

        image, quality, quality_time = build_3ch_input(phase, quality_model)

        print(f"\n[{total_files + 1}] Processing: {filename}")

        output_complex, infer_time = process_full_image(image, model, device)

        total_quality_time += quality_time
        total_infer_time += infer_time
        total_files += 1

        save_path, input_phase, output_phase, quality_np = save_phase_results(
            phase, output_complex, quality, filename, results_dir)

        vis_path = save_phase_visualization(
            input_phase, output_phase, quality_np, filename, vis_dir)

        print(f"  Phase quality perception (incl. cos/sin) : {quality_time:.4f}s")
        print(f"  Inference (forward pass)                  : {infer_time:.4f}s")
        print(f"  Total (per image)                         : {quality_time + infer_time:.4f}s")
        print(f"  Results saved to                          : {os.path.basename(save_path)}")
        print(f"  Visual saved to                           : {os.path.basename(vis_path)}")

    avg_quality = total_quality_time / max(total_files, 1)
    avg_infer = total_infer_time / max(total_files, 1)
    print(f"\n{'='*60}")
    print("PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Total files       : {total_files}")
    print(f"Total quality time: {total_quality_time:.4f}s  (avg {avg_quality:.4f}s / image)")
    print(f"Total infer time  : {total_infer_time:.4f}s  (avg {avg_infer:.4f}s / image)")
    print(f"Grand total       : {total_quality_time + total_infer_time:.4f}s")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
