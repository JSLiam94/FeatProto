from Feature_prototype_en import FeaturePrototypeLibrary
import matplotlib.pyplot as plt
import os
import torch
n_classes = 4
prototypes_per_class = 30

# initialize the library
library = FeaturePrototypeLibrary(num_classes=n_classes, prototypes_per_class=prototypes_per_class)


for epoch in range(30):
    # load
    library_path = f"prototype_libs/tcga-luad/prototype_library_epoch_{epoch}.pt"
    try:
        current_library = library.load(library_path)
        

        # print sample_library
        # prototype_id = 5
        # info = current_library.get_prototype_info(prototype_id)
        # print(f"Epoch {epoch} - prototype {prototype_id} class: {info['class']}")
        # print(f"Epoch {epoch} - path: {info['paths']}")
        
        # visualize
        plt = current_library.visualize()
        os.makedirs("Vis", exist_ok=True)
        save_path = f"Vis/prototype_epoch_{epoch}.png"
        plt.savefig(save_path)
        plt.close()
        print(f"Epoch {epoch} is saved at {save_path}")
        
    except Exception as e:
        print(f"epoch {epoch} wrong: {e}")
        continue