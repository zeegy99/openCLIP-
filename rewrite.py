import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import torch
from PIL import Image
import open_clip

'''
Cosine similarity: Infeasible 
'''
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

    image = np.array(image)
    image = image.reshape(32, 32, 3)

    return image
def get_embedding(image_index):
    print('2. loading ', image_index)
    my_image = load_image(image_index)
    pil_image = Image.fromarray(my_image)
    image = preprocess(pil_image).unsqueeze(0)

    return image

def cosine_similarity(embedding1, embedding2):
    embedding1 = np.array(embedding1).flatten()
    embedding2 = np.array(embedding2).flatten()
    similarity = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
    return similarity 

def l1_norm(embedding1, embedding2):
    embedding1 = np.array(embedding1).flatten()
    embedding2 = np.array(embedding2).flatten()

    #L1 norm is just \sum_n = 1  ^ m x_n 
    sm1 = 0
    for i in embedding1:
        print("In n1_norm", i)
        sm1 += abs(i)
    
    return sm1


def visualize_image(index):

        image = [[0] * 3 for _ in range(1024)]
        for j in range(3):
            for i in range(1024):
                value = i + 1024 * j
                image[i][j] = df[index][value]

        # print(image)
        image = np.array(image)
        image = image.reshape(32, 32, 3)

        # print("THis is the label", data[b'labels'])
        plt.imshow(image)
        plt.title(f"This is supposed to be a {header_arr[data[b'labels'][index]]}")
        plt.show()
        



headers = unpickle("C:/Users/fredy/Downloads/Zhang, Qin/cifar-10-batches-py/batches.meta")
data = unpickle('C:/Users/fredy/Downloads/Zhang, Qin/cifar-10-batches-py/data_batch_1')
header_arr = headers[b'label_names']
df = data[b'data']
truth_labels = data[b'labels']

embeddings = []
labelings = []
evaluation = []
# print("this is header_arr", header_arr)

'''OpenCLIP Model'''

model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
model.eval()  # model in train mode by default, impacts some models with BatchNorm or stochastic depth active
tokenizer = open_clip.get_tokenizer('ViT-B-32')

text_prompts = [f"a photo of a {cls}" for cls in header_arr]
text_tokens = tokenizer(text_prompts)

with torch.no_grad():
    text_features = model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

for index in range(3):
    print('1. index is', index)
    image = get_embedding(index)


    with torch.no_grad():
        image_features = model.encode_image(image)

        # print("This is image_features", image_features)
        
        image_features /= image_features.norm(dim=-1, keepdim=True)

        # print("This is image_features", image_features)
        embeddings.append(image_features)
        labelings.append(truth_labels[index])
        visualize_image(index)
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

#Need to create a path between every pair:
match_pairs = []
for i in range(0, len(embeddings)):
    for j in range(i+1, len(embeddings)):
        print(f"This is the cosine similarity between index {i} and index {j}: {cosine_similarity(embeddings[i], embeddings[j])}\n \
              Image {i} has label: {labelings[i]}, Image {j} has label: {labelings[j]} ")

        if labelings[i] == labelings[j]:
            match_pairs.append(cosine_similarity(embeddings[i], embeddings[j]))
        
        print("\n This is l1 norm\n", l1_norm(embeddings[i], embeddings[j]))



# '''At what \epsilon value should we deem two images equivalent?'''

'''Well this seems very suspicious b/c images can have very different cosine similarities. This seems impossbile on this 
embedding vector'''

print(f"\n This is my ifnal match_pairs {match_pairs}")


#First lets label a bunch of points? 