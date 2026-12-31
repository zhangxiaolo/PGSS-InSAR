import os
import numpy as np
import torch
import torch.utils.data as data
import scipy.io as sio


class InSARRealDataset(data.Dataset):
    def __init__(self, data_dir):
        self.mat_path = os.path.abspath(data_dir)
        if not os.path.isfile(self.mat_path):
            raise FileNotFoundError(f"MAT file not found: {self.mat_path}")
        self.variable_names = ('phase_n', 'ph', 'phase')
        print(f"[RealData] Single file mode: {self.mat_path}")

    def load_mat_phase(self, filepath):
        data = sio.loadmat(filepath)
        for name in self.variable_names:
            if name in data:
                phase = data[name]
                if phase.ndim == 3:
                    phase = phase.squeeze()
                return phase
        for key in data.keys():
            if not key.startswith('__'):
                phase = data[key]
                if phase.ndim == 3:
                    phase = phase.squeeze()
                return phase
        raise ValueError(f"No phase variable found in {filepath}")

    def __getitem__(self, index):
        filename = os.path.splitext(os.path.basename(self.mat_path))[0]
        phase = np.asarray(self.load_mat_phase(self.mat_path), dtype=np.float32)
        return {
            'phase': torch.from_numpy(phase),
            'filename': filename
        }

    def __len__(self):
        return 1


def get_realdata_loader(data_dir, batchsize=1, num_workers=0, pin_memory=True):
    dataset = InSARRealDataset(data_dir=data_dir)
    return data.DataLoader(
        dataset=dataset,
        batch_size=batchsize,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
