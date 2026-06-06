import os
import shutil


def create_train_dir(base_dir="checkpoints"):
    os.makedirs(base_dir, exist_ok=True)

    existing = [
        d for d in os.listdir(base_dir)
        if d.startswith("train") and d[5:].isdigit()
    ]

    if not existing:
        new_id = 1
    else:
        ids = [int(d[5:]) for d in existing]
        new_id = max(ids) + 1

    train_dir = os.path.join(base_dir, f"train{new_id}")
    os.makedirs(train_dir)

    return train_dir


def save_config(train_dir, config=None):
    if config == 'config':
        shutil.copy("src/config.py", train_dir)
    elif config == 'continue_training':
        shutil.copy("src/continue_training.py", train_dir)
    elif config == 'fine_tuning':
        shutil.copy("src/fine_tuning.py", train_dir)

def log(train_dir, msg):
    print(msg)
    with open(os.path.join(train_dir, "log.txt"), "a") as f:
        f.write(msg + "\n")
