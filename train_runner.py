
# train_runner.py 


from Train import train_model


# USER INPUTS FOR TRAINING


IMG_DIR = "/content/drive/MyDrive/Camouflage_Object_VIT/dataset-splitM/Training/images"
MASK_DIR = "/content/drive/MyDrive/Camouflage_Object_VIT/dataset-splitM/Training/GT"

SAVE_MODEL_PATH = "/content/drive/MyDrive/Camouflage_Object_VIT/model.pth"

EPOCHS = 1
BATCH_SIZE = 4
LEARNING_RATE = 1e-4


print(" Starting Training...")
history = train_model(
    img_dir=IMG_DIR,
    mask_dir=MASK_DIR,
    save_path=SAVE_MODEL_PATH,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LEARNING_RATE
)

# PRINT TRAINING SUMMARY
print("\n Training Complete!")
print(f" Model saved to: {SAVE_MODEL_PATH}\n")
print(" Training History:")
for epoch, (loss, iou) in enumerate(history, start=1):
    print(f"Epoch {epoch}: Loss={loss:.4f}, IoU={iou:.4f}")
