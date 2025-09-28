import matplotlib.pyplot as plt
from PIL import Image

def plot_predictions(results, img_path, save_path=None):
    """Visualize YOLO predictions"""
    img = Image.open(img_path)
    res = results[0].plot()  # YOLO's built-in plotting
    plt.imshow(res)
    plt.axis("off")
    if save_path:
        plt.savefig(save_path)
    plt.show()
