
# test_runner.py 


from Test import test_image
import matplotlib.pyplot as plt


# USER INPUTS FOR TESTING


MODEL_PATH = "/content/drive/MyDrive/Camouflage_Object_VIT/model.pth"
INPUT_IMAGE = "/content/drive/MyDrive/Camouflage_Object_VIT/dataset-splitM/Training/images/image100.jpg"
OUTPUT_MASK = "/content/drive/MyDrive/Camouflage_Object_VIT/predictions/output_mask.png"



print(" Running inference.")
mask = test_image(
    model_path=MODEL_PATH,
    img_path=INPUT_IMAGE,
    output_path=OUTPUT_MASK
)

print(f"Output saved at: {OUTPUT_MASK}")

# DISPLAY RESULTS
plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plt.imshow(plt.imread(INPUT_IMAGE))
plt.title("Input Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(mask, cmap="gray")
plt.title("Predicted Mask")
plt.axis("off")

plt.show()
