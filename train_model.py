import os
import argparse
import numpy as np
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

def prepare_dirs(dataset_dir):
    dataset_dir = Path(dataset_dir)
    required = [
        dataset_dir / "train" / "real",
        dataset_dir / "train" / "fake",
        dataset_dir / "val" / "real",
        dataset_dir / "val" / "fake",
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"Missing folder: {p}")

def build_model(img_size=224):
    base = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )

    # ✅ CORRECT fine-tuning (NOT all layers)
    for layer in base.layers[:-40]:
        layer.trainable = False
    for layer in base.layers[-40:]:
        layer.trainable = True

    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=base.input, outputs=output)
    model.compile(
        optimizer=Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model

def main(args):
    prepare_dirs(args.dataset)

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        horizontal_flip=True,
        rotation_range=15,
        zoom_range=0.2,
        brightness_range=[0.7, 1.3],
        shear_range=0.15,
    ).flow_from_directory(
        os.path.join(args.dataset, "train"),
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="binary",
    )

    val_gen = ImageDataGenerator(
        rescale=1.0 / 255
    ).flow_from_directory(
        os.path.join(args.dataset, "val"),
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="binary",
    )

    # ✅ CLASS WEIGHTS (IMPORTANT)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_gen.classes),
        y=train_gen.classes,
    )
    class_weights = dict(enumerate(class_weights))
    print("Class weights:", class_weights)

    model = build_model(args.img_size)

    callbacks = [
        ModelCheckpoint(
            "deepfake_model.h5",
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=224)
    args = parser.parse_args()
    main(args)
