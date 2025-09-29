'''This loads an image!'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pandas as pd
class CIFAR():
    def __init__ (self, index):
        self.index = index
        self.headers = self.unpickle("C:/Users/fredy/Downloads/Zhang, Qin/cifar-10-batches-py/batches.meta")
        self.data = self.unpickle(f'C:/Users/fredy/Downloads/Zhang, Qin/cifar-10-batches-py/data_batch_{self.index}')
        self.header_arr = self.headers[b'label_names'] #[b'airplane', b'automobile', b'bird', b'cat', b'deer', b'dog', b'frog', b'horse', b'ship', b'truck']

        
        self.df = self.data[b'data'] #Df is the rgb colors
    def unpickle(self, file):
        import pickle
        with open(file, 'rb') as fo:
            dict = pickle.load(fo, encoding='bytes')
        return dict
    def load_image(self, index):

        image = [[0] * 3 for _ in range(1024)]
        for j in range(3):
            for i in range(1024):
                value = i + 1024 * j
                image[i][j] = self.df[index][value]

        # print(image)
        image = np.array(image)
        image = image.reshape(32, 32, 3)

        # print("THis is the label", data[b'labels'])
        plt.imshow(image)
        plt.title(f"This is supposed to be a {self.header_arr[self.data[b'labels'][index]]}")
        plt.show()
        return -1




cifar = CIFAR(1)
cifar.load_image(15)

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










