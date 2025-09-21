import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import torch
from PIL import Image
import open_clip

def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict
def load_image(index):

    image = [[0] * 3 for _ in range(1024)]
    for j in range(3):
        for i in range(1024):
            value = i + 1024 * j
            image[i][j] = df[index][value]

    # print(image)
    image = np.array(image)
    image = image.reshape(32, 32, 3)

    return image
headers = unpickle("C:/Users/fredy/Downloads/Zhang, Qin/cifar-10-batches-py/batches.meta")
data = unpickle('C:/Users/fredy/Downloads/Zhang, Qin/cifar-10-batches-py/data_batch_1')
header_arr = headers[b'label_names']
df = data[b'data']
truth_labels = data[b'labels']

evaluation = []
# print("this is header_arr", header_arr)

'''OpenCLIP Model'''

model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
model.eval()  # model in train mode by default, impacts some models with BatchNorm or stochastic depth active
tokenizer = open_clip.get_tokenizer('ViT-B-32')

text_prompts = [f"a photo of a {cls}" for cls in header_arr]
text_tokens = tokenizer(text_prompts)

with torch.no_grad(), torch.autocast("cuda"):
    text_features = model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

for index in range(1):

    my_image = load_image(index)

    pil_image = Image.fromarray(my_image)

    image = preprocess(pil_image).unsqueeze(0)



    #Ok I don't know what tokenizer actually does but it returns a vector sooooo
    

    with torch.no_grad(), torch.autocast("cuda"):
        image_features = model.encode_image(image)

        # print("This is image_features", image_features)
        
        image_features /= image_features.norm(dim=-1, keepdim=True)

        text_probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)

    # print("this is text_probs", text_probs)

    mx_element = np.argmax(text_probs)

    if mx_element == truth_labels[index]:
        evaluation.append(True)
    else:
        evaluation.append(False)
print("EVAL")
print(np.mean(evaluation))
    # print(f"This is what it thinks it should be {text_prompts[mx_element]}")
    # print(f"And this is what it actually is: {header_arr[truth_labels[1]]}")
    # print(text_tokens)