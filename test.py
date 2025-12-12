import torch
import argparse

from model import IMUTransformer


def test_data_loading(args):
    print("Testing data loading...\n")
    try:
        from preprocess import create_dataloaders
        train_loader, val_loader, dataset = create_dataloaders(
            args.data, batch_size=8, max_sequences=40
        )

        print("✓ Data loading OK")
        print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

        batch = next(iter(train_loader))
        print("\nBatch shapes:")
        print(" IMU:", batch["imu"].shape)
        print(" Gesture:", batch["gesture"][:5])
        return True

    except Exception as e:
        print("✗ Error:", e)
        import traceback
        traceback.print_exc()
        return False


def quick_train_test(args):
    print("\n===== Quick Training Test =====\n")

    from preprocess import create_dataloaders
    train_loader, val_loader, dataset = create_dataloaders(
        args.data, batch_size=8, max_sequences=120
    )

    model = IMUTransformer(n_gestures=len(dataset.gesture_encoder.classes_))

    # test forward pass
    batch = next(iter(train_loader))
    imu = batch["imu"]
    seq_len = batch["seq_len"]
    out = model(imu, seq_len)
    print("Forward pass OK. Output shape:", out.shape)

    # loss + optimizer
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("\nTraining 2 epochs...\n")

    for epoch in range(2):
        model.train()
        total = 0
        print(f"Epoch {epoch+1}")

        for i, batch in enumerate(train_loader):
            if i >= 15:     # keep fast
                break

            imu = batch["imu"]
            seq_len = batch["seq_len"]
            gesture_true = batch["gesture"]

            logits = model(imu, seq_len)
            loss = criterion(logits, gesture_true)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total += loss.item()

            if i % 5 == 0:
                print(f"  Batch {i} loss={loss.item():.4f}")

        print(f"Epoch {epoch+1} avg loss={(total/15):.4f}\n")

    print("✓ Training test complete!")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='./data/train.csv')
    parser.add_argument('--mode', choices=['load', 'train', 'full'], default='train')
    args = parser.parse_args()

    print("=" * 60)
    print("IMU Transformer – Minimal Test Pipeline")
    print("=" * 60)

    ok = True

    if args.mode == "load":
        ok = test_data_loading(args)

    elif args.mode == "train":
        ok = quick_train_test(args)

    else:
        ok = test_data_loading(args)
        if ok:
            ok = quick_train_test(args)

    if ok:
        print("\nSUCCESS: Pipeline works!")
    else:
        print("\nFAILED")


if __name__ == "__main__":
    main()
