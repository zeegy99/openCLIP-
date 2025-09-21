# print("hi")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

'''
This is the CIFAR 10-batch which contains 60k images. This is batch 1 which only contains 10k images
which means there will be 1k images per category
'''
import pandas as pd

def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict


headers = unpickle("C:/Users/fredy/Downloads/Zhang, Qin/cifar-10-batches-py/batches.meta")
data = unpickle('C:/Users/fredy/Downloads/Zhang, Qin/cifar-10-batches-py/data_batch_1')
header_arr = headers[b'label_names']
df = data[b'data']
def load_image(index):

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
    return -1

load_image(15)

#Defining a 


# hashmap = {}

# for i in range(len(data[b'labels'])):
#     item = header_arr[data[b'labels'][i]]
#     if item not in hashmap:
#         hashmap[item] = 1
#     else:
#         hashmap[item] = hashmap.get(item, 0) + 1

# print(hashmap)
# sum = 0
# for i in hashmap.values():
#     sum += i
# print("final sum: ", sum)










