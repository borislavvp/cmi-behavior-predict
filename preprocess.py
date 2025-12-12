import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from torch.nn.utils.rnn import pad_sequence


# ============================================================
# HELPER: Encode multiple categorical columns safely
# ============================================================

def fit_or_load_encoder(df, column_name):
    """Fits a LabelEncoder on df[column_name], returns encoded tensor and the encoder object."""
    le = LabelEncoder()
    values = df[column_name].astype(str).fillna("Unknown")
    encoded = le.fit_transform(values)
    return encoded, le


# ============================================================
# DATASET
# ============================================================

class BFRBDataset(Dataset):
    """
    Clean and improved preprocessing for the BFRB dataset:
    - Handles gestures correctly (18 classes)
    - Adds target vs nontarget labels
    - Encodes behavior and phase
    - Produces padded sequences
    """

    IMU_COLS = ['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']
    THERM_COLS = [f'thm_{i}' for i in range(1, 6)]

    def __init__(self, csv_path, seq_length=150, mode='train', max_sequences=None):
        self.df = pd.read_csv(csv_path)
        self.seq_length = seq_length
        self.mode = mode

        print(f"\nLoaded {len(self.df)} rows from {csv_path}")
        print(f"Columns: {self.df.columns.tolist()}")

        # ------------------------------------------------------
        # Encode gesture into 18-class integer
        # ------------------------------------------------------
        if 'gesture' not in self.df.columns:
            raise ValueError("CSV missing 'gesture' column.")

        self.df['gesture_raw'] = self.df['gesture'].astype(str)
        self.df['gesture_id'], self.gesture_encoder = fit_or_load_encoder(self.df, 'gesture')

        print(f"Unique gestures detected: {len(self.gesture_encoder.classes_)}")

        # ------------------------------------------------------
        # Encode phase + behavior (OPTIONAL yet very useful)
        # ------------------------------------------------------
        if 'phase' in self.df.columns:
            self.df['phase_id'], self.phase_encoder = fit_or_load_encoder(self.df, 'phase')
            print(f"Phase classes: {self.phase_encoder.classes_}")

        if 'behavior' in self.df.columns:
            self.df['behavior_id'], self.behavior_encoder = fit_or_load_encoder(self.df, 'behavior')
            print(f"Behavior classes: {self.behavior_encoder.classes_}")

        # ------------------------------------------------------
        # Target / Non-target label from sequence_type
        # ------------------------------------------------------
        if 'sequence_type' in self.df.columns:
            self.df['is_target'] = self.df['sequence_type'].apply(
                lambda x: 1 if str(x).lower().strip() == 'target' else 0
            )
        else:
            print("⚠️ Missing sequence_type — setting all is_target = 0")
            self.df['is_target'] = 0

        # ------------------------------------------------------
        # Group sequences (Correct)
        # ------------------------------------------------------
        self.sequences = list(self.df.groupby('sequence_id'))

        if max_sequences:
            self.sequences = self.sequences[:max_sequences]

        print(f"Created {len(self.sequences)} sequences\n")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq_id, seq_df = self.sequences[idx]

        # Actual sequence length
        L = len(seq_df)

        # ---------------- IMU ----------------
        imu = seq_df[self.IMU_COLS].values.astype(np.float32)
        imu = (imu - imu.mean(axis=0)) / (imu.std(axis=0) + 1e-8)

        # ---------------- Thermopile ---------- 
        therm = seq_df[self.THERM_COLS].values.astype(np.float32)
        therm = (therm - therm.mean(axis=0)) / (therm.std(axis=0) + 1e-8)

        # ---------------- TOF ----------------
        # TODO: Replace with real TOF once provided
        tof = np.random.randn(L, 5, 8, 8).astype(np.float32) * 0.1

        # ---------------- Labels --------------
        # Gesture (majority of sequence)
        gesture = seq_df['gesture_id'].mode().iloc[0]

        # Target vs non-target
        is_target = seq_df['is_target'].mode().iloc[0]

        # Phase + behavior (optional auxiliary tasks)
        phase = seq_df.get('phase_id', pd.Series([0])).mode().iloc[0]
        behavior = seq_df.get('behavior_id', pd.Series([0])).mode().iloc[0]

        return {
            "imu": torch.tensor(imu),
            "therm": torch.tensor(therm),
            "tof": torch.tensor(tof),

            "gesture": torch.tensor(gesture, dtype=torch.long),
            "is_target": torch.tensor(is_target, dtype=torch.long),

            "phase": torch.tensor(phase, dtype=torch.long),
            "behavior": torch.tensor(behavior, dtype=torch.long),

            "length": L,
        }


# ============================================================
# COLLATE (PADDING)
# ============================================================

def collate_fn(batch):
    max_len = max(item["length"] for item in batch)

    def pad_tensor(t):
        L = t.shape[0]
        if L == max_len:
            return t
        pad = torch.zeros(max_len - L, *t.shape[1:], dtype=t.dtype)
        return torch.cat([t, pad], dim=0)

    imu = torch.stack([pad_tensor(item["imu"]) for item in batch])
    therm = torch.stack([pad_tensor(item["therm"]) for item in batch])
    tof = torch.stack([pad_tensor(item["tof"]) for item in batch])

    gestures = torch.stack([item["gesture"] for item in batch])
    is_target = torch.stack([item["is_target"] for item in batch])

    phase = torch.stack([item["phase"] for item in batch])
    behavior = torch.stack([item["behavior"] for item in batch])

    return {
        "imu": imu,
        "therm": therm,
        "tof": tof,
        "gesture": gestures,
        "is_target": is_target,
        "phase": phase,
        "behavior": behavior,
        "seq_len": torch.tensor([item["length"] for item in batch]),
    }


# ============================================================
# DATALOADER CREATION
# ============================================================

def create_dataloaders(csv_path, batch_size=32, max_sequences=None):
    dataset = BFRBDataset(csv_path, max_sequences=max_sequences)

    N = len(dataset)
    train_size = int(0.8 * N)
    val_size = N - train_size

    train_set, val_set = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn
    )

    print(f"Train: {len(train_set)} | Val: {len(val_set)}")

    return train_loader, val_loader, dataset
