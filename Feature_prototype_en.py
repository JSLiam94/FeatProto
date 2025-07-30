import torch
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import pairwise_distances_argmin
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from collections import defaultdict
import torch.nn.functional as F

class FeaturePrototypeLibrary:
    def __init__(self, num_classes, prototypes_per_class, num_wanderers_per_class=5, wander_margin=0.3):
        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class
        self.num_wanderers_per_class = num_wanderers_per_class
        self.wander_margin = wander_margin
        
        self.prototype_library = None  # typical prototypes [num_classes, prototypes_per_class, feature_dim]
        self.wanderer_library = None    # wandering prototypes [num_classes, num_wanderers_per_class, feature_dim]
        self.prototype_ids = None       
        self.wanderer_ids = None        
        self.id_to_type = {}
        self.current_id = 0
        self.feature_dim = None
        self.feature_path_map = defaultdict(list)  # feature_id: [path]
        self.path_to_features = defaultdict(list)  # path: [feature_id]
        self.ema_decay = 0.6
        self.ema_prototypes = None
        self.ema_wanderer = None

    def init_ema(self):
        if self.prototype_library is not None:
            self.ema_prototypes = self.prototype_library.clone().detach()
            self.ema_wanderer = self.wanderer_library.clone().detach()

    def create(self, features, labels, paths):
        """

        :param features: [N, D]
        :param labels: [N](0~num_classes-1)
        :param paths: [N]
        """
        print(f"Create feature prototype library, num_classes: {self.num_classes}, prototypes_per_class: {self.prototypes_per_class}, "
              f"num_wanderers_per_class: {self.num_wanderers_per_class}")
        self.feature_dim = features.shape[1]
        prototype_library = []
        wanderer_library = []
        prototype_ids = []
        wanderer_ids = []

        for class_idx in range(self.num_classes):

            class_mask = (labels == class_idx)
            class_features = features[class_mask]
            class_paths = [paths[i] for i in np.where(class_mask)[0]]
            N_class = len(class_features)
            
            if N_class == 0:

                class_prototypes = torch.randn(1, self.feature_dim)
                class_wanderers = self._generate_wanderers(class_prototypes, n=self.num_wanderers_per_class)
                print(f"类别 {class_idx} 缺少特征，生成随机原型和游走原型")
                class_proto_ids = []
                class_wanderer_ids = []
            else:

                class_features = class_features.unsqueeze(0) if len(class_features.shape) == 1 else class_features
                N_protos = min(self.prototypes_per_class, N_class)
                

                class_center = class_features.mean(dim=0, keepdim=True)
                distances = torch.norm(class_features - class_center, dim=1)
                _, top_indices = torch.topk(-distances, k=N_protos)
                class_prototypes = class_features[top_indices]
                

                class_wanderers, wanderer_paths = self._select_wanderers(
                    class_features, class_center, class_paths, top_indices
                )
                

                class_proto_ids = []
                for proto_idx, feat_idx in enumerate(top_indices):
                    prototype_id = self.current_id
                    self.id_to_type[prototype_id] = "prototype"
                    self.current_id += 1
                    class_proto_ids.append(prototype_id)
                    

                    path = class_paths[feat_idx.item()]
                    self.feature_path_map[prototype_id] = [path]
                    self.path_to_features[path].append(prototype_id)
                

                class_wanderer_ids = []
                for w_idx, w_path in enumerate(wanderer_paths):
                    wanderer_id = self.current_id
                    self.id_to_type[wanderer_id] = "wanderer"
                    self.current_id += 1
                    class_wanderer_ids.append(wanderer_id)
                    

                    self.feature_path_map[wanderer_id] = [w_path]
                    self.path_to_features[w_path].append(wanderer_id)
            
            prototype_library.append(class_prototypes)
            wanderer_library.append(class_wanderers)
            prototype_ids.append(class_proto_ids)
            wanderer_ids.append(class_wanderer_ids)


        self.prototype_library = torch.zeros(
            (self.num_classes, self.prototypes_per_class, self.feature_dim),
            dtype=torch.float32
        )
        self.wanderer_library = torch.zeros(
            (self.num_classes, self.num_wanderers_per_class, self.feature_dim),
            dtype=torch.float32
        )
        
        for class_idx in range(self.num_classes):
            num_protos = len(prototype_library[class_idx])
            self.prototype_library[class_idx, :num_protos] = prototype_library[class_idx]
            
            num_wanderers = len(wanderer_library[class_idx])
            if num_wanderers > 0:
                self.wanderer_library[class_idx, :num_wanderers] = wanderer_library[class_idx]


        self.prototype_ids = np.array([
            np.pad(ids, (0, self.prototypes_per_class - len(ids)), mode='constant', constant_values=-1)
            for ids in prototype_ids
        ])
        self.wanderer_ids = np.array([
            np.pad(ids, (0, self.num_wanderers_per_class - len(ids)), mode='constant', constant_values=-1)
            for ids in wanderer_ids
        ])

        print(f"Created, total: {self.current_id}, "
              f"prototype_library.shape: {self.prototype_library.shape}, "
              f"wanderer_library.shape: {self.wanderer_library.shape}")
        self.init_ema()  
        return self

    def _select_wanderers(self, class_features, class_center, class_paths, exclude_indices):
        """
        :param class_features
        :param class_center
        :param class_paths
        :param exclude_indices
        """
        distances = torch.norm(class_features - class_center, dim=1)
        exclude_mask = torch.ones(len(distances), dtype=torch.bool, device=distances.device)
        exclude_mask[exclude_indices] = False # exclude_indices
        
        valid_distances = distances[exclude_mask]
        valid_features = class_features[exclude_mask]
        valid_paths = [class_paths[i] for i in np.where(exclude_mask.cpu())[0]]
        
        if len(valid_distances) == 0:

            return self._generate_wanderers(class_center, n=self.num_wanderers_per_class)
        
        # [mean_dist - margin, mean_dist + margin]
        mean_dist = valid_distances.mean()
        ideal_min = mean_dist - self.wander_margin
        ideal_max = mean_dist + self.wander_margin
        

        in_range_mask = (valid_distances >= ideal_min) & (valid_distances <= ideal_max)
        in_range_features = valid_features[in_range_mask]
        in_range_paths = [valid_paths[i] for i in np.where(in_range_mask.cpu())[0]]
        
        if len(in_range_features) >= self.num_wanderers_per_class:

            _, top_indices = torch.topk(valid_distances[in_range_mask], k=self.num_wanderers_per_class, largest=False)
            return (in_range_features[top_indices], [in_range_paths[i] for i in top_indices])
        else:

            wanderers = []
            paths = []

            for feat, path in zip(in_range_features, in_range_paths):
                wanderers.append(feat)
                paths.append(path)
            

            num_missing = self.num_wanderers_per_class - len(wanderers)
            if num_missing > 0:
                random_wanderers, random_paths = self._generate_wanderers(
                    class_center, n=num_missing, return_paths=True
                )
                wanderers.extend(random_wanderers)
                paths.extend(random_paths)
            
            return (torch.stack(wanderers), paths)

    def _generate_wanderers(self, center, n=1, return_paths=True):
        """
        :param center
        :param n
        :param return_paths
        """
        with torch.no_grad():
            wanderers = []
            paths = [] if return_paths else None
            
            for i in range(n):

                direction = torch.nn.functional.normalize(torch.randn(1, self.feature_dim), dim=1)
                
                # [margin/2, margin]
                distance = self.wander_margin * (0.5 + torch.rand(1).item() * 0.5)
                wanderer = center + direction * distance
                
                wanderers.append(wanderer.squeeze(0))
                if return_paths:
                    paths.append(f"wanderer_{self.current_id}_{i}")
            
            if return_paths:
                return (torch.stack(wanderers), paths)
            return (torch.stack(wanderers), None)

    def compare_nearest(self, features, use_wanderers=True):
        """
        :param features
        :param use_wanderers
        :return: logits
        """
        if self.prototype_library is None:
            raise ValueError("not initialized!")
        
        device = features.device if isinstance(features, torch.Tensor) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.ema_prototypes = self.ema_prototypes.to(device)
        self.ema_wanderer = self.ema_wanderer.to(device)
        self.prototype_library = self.prototype_library.to(device)
        self.wanderer_library = self.wanderer_library.to(device)
        

        if not isinstance(features, torch.Tensor):
            features = torch.tensor(features, dtype=torch.float32, device=device)
        features = features.to(device)
        
        if features.dim() == 1:
            features = features.unsqueeze(0)
        
        batch_size = features.shape[0]
        logits = torch.zeros(batch_size, self.num_classes, device=device)
        
        for batch_idx in range(batch_size):
            feat = features[batch_idx].unsqueeze(0)  # [1, feature_dim]
            
            for class_idx in range(self.num_classes):

                prototypes = self.ema_prototypes[class_idx]
                if use_wanderers:
                    wanderers = self.wanderer_library[class_idx]

                    valid_wanderers = wanderers[~torch.all(wanderers == 0, dim=1)]
                    prototypes = torch.cat([prototypes, valid_wanderers], dim=0)
                
                if prototypes.numel() == 0:
                    continue
                

                m=2
                prototypes = prototypes.unsqueeze(0) if len(prototypes.shape) == 1 else prototypes
                distances = torch.norm(prototypes - feat, dim=1)  # [num_protos]
                similarity = 1 / (1 + distances.pow(m).mean())
                logits[batch_idx, class_idx] = similarity
        
        return logits
    
    def compare_cos(self, features, use_wanderers=True, explain=False):
        """
        :param features
        :param use_wanderers
        :param explain
        """
        if self.prototype_library is None:
            raise ValueError("not initialized!")
        
        device = features.device if isinstance(features, torch.Tensor) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.prototype_library = self.prototype_library.to(device)
        self.wanderer_library = self.wanderer_library.to(device)
        

        if not isinstance(features, torch.Tensor):
            features = torch.tensor(features, dtype=torch.float32, device=device)
        features = features.to(device)
        
        if features.dim() == 1:
            features = features.unsqueeze(0)
        
        batch_size = features.shape[0]
        logits = torch.zeros(batch_size, self.num_classes, device=device)
        
        if explain:
            similarity_matrix = torch.zeros(batch_size, self.num_classes, self.prototypes_per_class + self.num_wanderers_per_class, device=device)
            nearest_prototype_ids = torch.full((batch_size, self.num_classes), -1, dtype=torch.long, device=device)
            nearest_prototype_types = torch.full((batch_size, self.num_classes), "", dtype=torch.string, device=device)
        

        class_centers = self.prototype_library.mean(dim=1)
        
        for batch_idx in range(batch_size):
            feat = features[batch_idx].unsqueeze(0)  # [1, feature_dim]
            
            for class_idx in range(self.num_classes):

                prototypes = self.prototype_library[class_idx]
                proto_mask = ~torch.all(prototypes == 0, dim=1)
                valid_prototypes = prototypes[proto_mask]
                
                wanderers = self.wanderer_library[class_idx]
                wanderer_mask = ~torch.all(wanderers == 0, dim=1)
                valid_wanderers = wanderers[wanderer_mask]
                
                if use_wanderers:
                    all_prototypes = torch.cat([valid_prototypes, valid_wanderers], dim=0)
                else:
                    all_prototypes = valid_prototypes
                
                if all_prototypes.numel() == 0:
                    continue
                

                similarities = F.cosine_similarity(feat, all_prototypes, dim=1).unsqueeze(0)
 

                if explain:

                    start_idx = 0
                    if len(valid_prototypes) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_prototypes)] = similarities[:len(valid_prototypes)]
                        start_idx += len(valid_prototypes)
                    if use_wanderers and len(valid_wanderers) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_wanderers)] = similarities[len(valid_prototypes):]
                


                if len(similarities) > 0:

                    avg_sim = similarities.mean()
                    

                    max_sim, max_idx = similarities.max(dim=1)
                    max_sim = max_sim.squeeze()
                    

                    center_sim = -torch.cdist(feat, class_centers[class_idx].unsqueeze(0)).squeeze()
                    

                    weight_avg = 0.4
                    weight_max = 0.4
                    weight_center = 0.2
                    final_sim = weight_avg * avg_sim + weight_max * max_sim + weight_center * center_sim
                    

                    logits[batch_idx, class_idx] = final_sim
                    logits[batch_idx, class_idx] = final_sim
                    
                    if explain:

                        if max_idx < len(valid_prototypes):

                            proto_idx = torch.where(proto_mask)[0][max_idx]
                            if len(self.prototype_ids[class_idx]) > proto_idx and self.prototype_ids[class_idx, proto_idx] != -1:
                                nearest_prototype_ids[batch_idx, class_idx] = self.prototype_ids[class_idx, proto_idx]
                                nearest_prototype_types[batch_idx, class_idx] = "prototype"
                        else:

                            wanderer_idx = max_idx - len(valid_prototypes)
                            if len(self.wanderer_ids[class_idx]) > wanderer_idx and self.wanderer_ids[class_idx, wanderer_idx] != -1:
                                    nearest_prototype_ids[batch_idx, class_idx] = self.wanderer_ids[class_idx, wanderer_idx]
                                    nearest_prototype_types[batch_idx, class_idx] = "wanderer"
        
        if explain:
            return {
                "logits": logits,
                "similarity_matrix": similarity_matrix,
                "nearest_prototype_ids": nearest_prototype_ids,
                "nearest_prototype_types": nearest_prototype_types
            }
        return logits
    def compare_exp(self, features, use_wanderers=True, explain=False):
        """
        :param features
        :param use_wanderers
        :param explain
        """
        if self.prototype_library is None:
            raise ValueError("not initialized")
        
        device = features.device if isinstance(features, torch.Tensor) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.prototype_library = self.prototype_library.to(device)
        self.wanderer_library = self.wanderer_library.to(device)
        
        if not isinstance(features, torch.Tensor):
            features = torch.tensor(features, dtype=torch.float32, device=device)
        features = features.to(device)
        
        if features.dim() == 1:
            features = features.unsqueeze(0)
        
        batch_size = features.shape[0]
        logits = torch.zeros(batch_size, self.num_classes, device=device)
        
        if explain:
            similarity_matrix = torch.zeros(batch_size, self.num_classes, self.prototypes_per_class + self.num_wanderers_per_class, device=device)
            nearest_prototype_ids = torch.full((batch_size, self.num_classes), -1, dtype=torch.long, device=device)
            nearest_prototype_types = torch.full((batch_size, self.num_classes), "", dtype=torch.string, device=device)
        

        class_centers = self.prototype_library.mean(dim=1)
        
        for batch_idx in range(batch_size):
            feat = features[batch_idx].unsqueeze(0)  # [1, feature_dim]
            
            for class_idx in range(self.num_classes):

                prototypes = self.prototype_library[class_idx]
                proto_mask = ~torch.all(prototypes == 0, dim=1)
                valid_prototypes = prototypes[proto_mask]
                
                wanderers = self.wanderer_library[class_idx]
                wanderer_mask = ~torch.all(wanderers == 0, dim=1)
                valid_wanderers = wanderers[wanderer_mask]
                
                if use_wanderers:
                    all_prototypes = torch.cat([valid_prototypes, valid_wanderers], dim=0)
                else:
                    all_prototypes = valid_prototypes
                
                if all_prototypes.numel() == 0:
                    continue
                
                # [1, num_prototypes]
                m = 2
                distances = torch.cdist(feat, all_prototypes).squeeze(0)
                similarities = 1 / (1 + distances.pow(m))   # [num_protos]  

                if explain:

                    start_idx = 0
                    if len(valid_prototypes) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_prototypes)] = similarities[:len(valid_prototypes)]
                        start_idx += len(valid_prototypes)
                    if use_wanderers and len(valid_wanderers) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_wanderers)] = similarities[len(valid_prototypes):]
                

                if len(similarities) > 0:

                    avg_sim = similarities.mean()

                    max_sim, max_idx = similarities.max(dim=0)

                    d_ctr = torch.cdist(feat, class_centers[class_idx].unsqueeze(0)).squeeze(0)
                    center_sim = 1 / (1 + d_ctr.pow(m))
                    

                    weight_avg = 0.4
                    weight_max = 0.4
                    weight_center = 0.2
                    final_sim = weight_avg * avg_sim + weight_max * max_sim + weight_center * center_sim
                    
                    logits[batch_idx, class_idx] = final_sim
                    
                    if explain:

                        if max_idx < len(valid_prototypes):

                            proto_idx = torch.where(proto_mask)[0][max_idx]
                            if len(self.prototype_ids[class_idx]) > proto_idx and self.prototype_ids[class_idx, proto_idx] != -1:
                                nearest_prototype_ids[batch_idx, class_idx] = self.prototype_ids[class_idx, proto_idx]
                                nearest_prototype_types[batch_idx, class_idx] = "prototype"
                        else:

                            wanderer_idx = max_idx - len(valid_prototypes)
                            if len(self.wanderer_ids[class_idx]) > wanderer_idx and self.wanderer_ids[class_idx, wanderer_idx] != -1:
                                    nearest_prototype_ids[batch_idx, class_idx] = self.wanderer_ids[class_idx, wanderer_idx]
                                    nearest_prototype_types[batch_idx, class_idx] = "wanderer"
        
        if explain:
            return {
                "logits": logits,
                "similarity_matrix": similarity_matrix,
                "nearest_prototype_ids": nearest_prototype_ids,
                "nearest_prototype_types": nearest_prototype_types
            }
        return logits
    def compare_o(self, features, use_wanderers=True, explain=False):
        """
        :param features
        :param use_wanderers
        :param explain
        """
        if self.ema_prototypes is None:
            raise ValueError("not trained with EMA")
        
        device = features.device if isinstance(features, torch.Tensor) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.ema_prototypes = self.ema_prototypes.to(device)
        self.ema_wanderer = self.ema_wanderer.to(device)
        self.prototype_library = self.prototype_library.to(device)
        self.wanderer_library = self.wanderer_library.to(device)
        
        if not isinstance(features, torch.Tensor):
            features = torch.tensor(features, dtype=torch.float32, device=device)
        features = features.to(device)
        
        if features.dim() == 1:
            features = features.unsqueeze(0)
        
        batch_size = features.shape[0]
        logits = torch.zeros(batch_size, self.num_classes, device=device)
        
        if explain:
            similarity_matrix = torch.zeros(batch_size, self.num_classes, self.prototypes_per_class + self.num_wanderers_per_class, device=device)
            nearest_prototype_ids = torch.full((batch_size, self.num_classes), -1, dtype=torch.long, device=device)
            nearest_prototype_types = torch.full((batch_size, self.num_classes), "", dtype=torch.string, device=device)
        

        class_centers = self.ema_prototypes.mean(dim=1) 
        
        for batch_idx in range(batch_size):
            feat = features[batch_idx].unsqueeze(0)  # [1, feature_dim]
            
            for class_idx in range(self.num_classes):

                prototypes = self.ema_prototypes[class_idx]
                proto_mask = ~torch.all(prototypes == 0, dim=1)
                valid_prototypes = prototypes[proto_mask]
                
                wanderers = self.wanderer_library[class_idx]
                wanderer_mask = ~torch.all(wanderers == 0, dim=1)
                valid_wanderers = wanderers[wanderer_mask]
                
                if use_wanderers:
                    all_prototypes = torch.cat([valid_prototypes, valid_wanderers], dim=0)
                else:
                    all_prototypes = valid_prototypes
                
                if all_prototypes.numel() == 0:
                    continue
                
                # [1, num_prototypes]
                distances = torch.cdist(feat, all_prototypes)
                similarities = -distances.squeeze(0)
                
                if explain:

                    start_idx = 0
                    if len(valid_prototypes) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_prototypes)] = similarities[:len(valid_prototypes)]
                        start_idx += len(valid_prototypes)
                    if use_wanderers and len(valid_wanderers) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_wanderers)] = similarities[len(valid_prototypes):]
                

                if len(similarities) > 0:

                    avg_sim = similarities.mean()

                    max_sim, max_idx = similarities.max(dim=0)

                    center_sim = -torch.cdist(feat, class_centers[class_idx].unsqueeze(0)).squeeze(0)
                    

                    weight_avg = 0.4
                    weight_max = 0.4
                    weight_center = 0.2
                    final_sim = weight_avg * avg_sim + weight_max * max_sim + weight_center * center_sim
                    
                    logits[batch_idx, class_idx] = final_sim
                    
                    if explain:

                        if max_idx < len(valid_prototypes):

                            proto_idx = torch.where(proto_mask)[0][max_idx]
                            if len(self.prototype_ids[class_idx]) > proto_idx and self.prototype_ids[class_idx, proto_idx] != -1:
                                nearest_prototype_ids[batch_idx, class_idx] = self.prototype_ids[class_idx, proto_idx]
                                nearest_prototype_types[batch_idx, class_idx] = "prototype"
                        else:

                            wanderer_idx = max_idx - len(valid_prototypes)
                            if len(self.wanderer_ids[class_idx]) > wanderer_idx and self.wanderer_ids[class_idx, wanderer_idx] != -1:
                                    nearest_prototype_ids[batch_idx, class_idx] = self.wanderer_ids[class_idx, wanderer_idx]
                                    nearest_prototype_types[batch_idx, class_idx] = "wanderer"
        
        if explain:
            return {
                "logits": logits,
                "similarity_matrix": similarity_matrix,
                "nearest_prototype_ids": nearest_prototype_ids,
                "nearest_prototype_types": nearest_prototype_types
            }
        return logits

    def update_old(self, new_features, new_labels, new_paths, threshold=0.7, strategy='replace'):
        """
        :param new_features: [M, D]
        :param new_labels: [M]
        :param new_paths: [M]
        :param threshold
        :param strategy: ('replace' or 'add')
        """
        if self.prototype_library is None:
            raise ValueError("not initialized and should create a new one")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        new_features = new_features.float().to(device)
        new_labels  = new_labels.long().to(device)
        
        for class_idx in range(self.num_classes):
            class_mask = (new_labels == class_idx)
            class_new_features = new_features[class_mask]
            class_new_paths = [new_paths[i] for i in torch.nonzero(class_mask, as_tuple=True)[0]]
            N_new = len(class_new_features)
            new_proto = class_new_features.mean(dim=0)
            
            if N_new == 0:
                continue
            
            class_prototypes = self.prototype_library[class_idx]
            class_wanderers = self.wanderer_library[class_idx]
            class_center = class_prototypes.mean(dim=0, keepdim=True)

            for feat, path in zip(class_new_features, class_new_paths):
                feat = feat.unsqueeze(0)
                

                proto_distances = torch.norm(class_prototypes - feat, dim=1)
                min_proto_dist, min_proto_idx = torch.min(proto_distances, dim=0)
                

                wanderer_distances = torch.norm(class_wanderers - feat, dim=1)
                min_wanderer_dist, min_wanderer_idx = torch.min(wanderer_distances, dim=0)
                

                center_distance = torch.norm(feat - class_center, dim=1).item()
                

                if min_proto_dist > threshold and center_distance < self.wander_margin:

                    if strategy == 'replace':
                        farthest_idx = torch.argmax(proto_distances).item()
                        old_id = self.prototype_ids[class_idx][farthest_idx]
                        new_id = self.current_id
                        self.current_id += 1
                        self.prototype_library[class_idx][farthest_idx] = feat
                        self.prototype_ids[class_idx][farthest_idx] = new_id
                        del self.feature_path_map[old_id]
                        self.feature_path_map[new_id] = [path]
                        self.path_to_features[path].append(new_id)
                    elif strategy == 'add' and len(class_prototypes) < self.prototypes_per_class:

                        prototype_id = self.current_id
                        self.id_to_type[prototype_id] = "prototype"
                        self.prototype_library[class_idx] = torch.cat([class_prototypes, feat], dim=0)
                        self.prototype_ids[class_idx][len(class_prototypes)-1] = prototype_id
                        self.current_id += 1
                        self.feature_path_map[prototype_id] = [path]
                        self.path_to_features[path].append(prototype_id)
                
                elif min_wanderer_dist > threshold and center_distance >= self.wander_margin:

                    if strategy == 'replace':
                        farthest_idx = torch.argmax(wanderer_distances).item()
                        old_id = self.wanderer_ids[class_idx][farthest_idx]
                        new_id = self.current_id
                        self.current_id += 1
                        self.wanderer_library[class_idx][farthest_idx] = feat
                        self.wanderer_ids[class_idx][farthest_idx] = new_id
                        if old_id != -1:         
                            del self.feature_path_map[old_id]
                        self.feature_path_map[new_id] = [path]
                        self.path_to_features[path].append(new_id)
                    elif strategy == 'add' and len(class_wanderers) < self.num_wanderers_per_class:

                        wanderer_id = self.current_id
                        self.id_to_type[wanderer_id] = "wanderer"
                        self.wanderer_library[class_idx] = torch.cat([class_wanderers, feat], dim=0)
                        self.wanderer_ids[class_idx][len(class_wanderers)-1] = wanderer_id
                        self.current_id += 1
                        self.feature_path_map[wanderer_id] = [path]
                        self.path_to_features[path].append(wanderer_id)
                
                if self.ema_prototypes is not None:
                    self.ema_prototypes[class_idx] = (
                        self.ema_decay * self.ema_prototypes[class_idx] + 
                        (1 - self.ema_decay) * new_proto
                ) 
                if self.ema_wanderer is not None:
                    self.ema_wanderer[class_idx] = (
                        self.ema_decay * self.ema_wanderer[class_idx] + 
                        (1 - self.ema_decay) * new_proto
                ) 

        
        print(f"After update, the num of prototypes is : {self.current_id}, "
              f" num of typical prototypes: {self.prototype_library.shape[0] * self.prototypes_per_class}, "
              f"num of wanderer prototypes: {self.wanderer_library.shape[0] * self.num_wanderers_per_class}")

    def update(self, new_features, new_labels, new_paths,
                threshold=0.7, strategy='replace'):

        if self.prototype_library is None:
            raise ValueError("not initialized and should create prototype library first")

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        new_features = new_features.float().to(device)
        new_labels  = new_labels.long().to(device)
        self.ema_prototypes = self.ema_prototypes.to(device)
        self.ema_wanderer = self.ema_wanderer.to(device)

        for class_idx in range(self.num_classes):
            mask = new_labels == class_idx
            class_new_feats = new_features[mask]

            class_new_paths = [new_paths[i] for i in torch.nonzero(mask, as_tuple=True)[0]]
            class_new_center = class_new_feats.mean(dim=0, keepdim=True)
            new_proto = class_new_feats.mean(dim=0)
            
            N_new = len(class_new_feats)
            if N_new == 0:
                continue

            protos = self.ema_prototypes[class_idx].to(device)
            for proto_idx, proto in enumerate(protos):
                proto = proto.unsqueeze(0)               # [1, D]
                dists = torch.norm(class_new_feats - proto, dim=1)   
                min_dist, min_idx = dists.min(dim=0)
                proto_center_distance = torch.norm(class_new_center - proto, dim=1).item()

                if min_dist.item() > threshold and proto_center_distance < self.wander_margin:  
                    chosen_feat  = class_new_feats[min_idx:min_idx+1].cpu()
                    chosen_path  = class_new_paths[min_idx.item()]

                    if strategy == 'replace':
                        old_id = self.prototype_ids[class_idx][proto_idx]
                        new_id = self.current_id
                        self.current_id += 1
                        self.prototype_library[class_idx][proto_idx] = chosen_feat.squeeze(0)
                        self.prototype_ids[class_idx][proto_idx] = new_id
                        if old_id != -1:
                            del self.feature_path_map[old_id]
                        self.feature_path_map[new_id] = [chosen_path]
                        self.path_to_features[chosen_path].append(new_id)

                    elif strategy == 'add' and protos.shape[0] < self.prototypes_per_class:
                        new_id = self.current_id
                        self.current_id += 1
                        self.prototype_library[class_idx] = torch.cat(
                            [self.prototype_library[class_idx], chosen_feat.squeeze(0).unsqueeze(0)], dim=0)
                        self.prototype_ids[class_idx].append(new_id)
                        self.id_to_type[new_id] = "prototype"
                        self.feature_path_map[new_id] = [chosen_path]
                        self.path_to_features[chosen_path].append(new_id)
                
                if self.ema_prototypes is not None:
                    self.ema_prototypes[class_idx] = (
                        self.ema_decay * self.ema_prototypes[class_idx] + 
                        (1 - self.ema_decay) * new_proto
                ) 


            wanders = self.wanderer_library[class_idx].to(device)
            for wand_idx, wand in enumerate(wanders):
                wand = wand.unsqueeze(0)
                dists = torch.norm(class_new_feats - wand, dim=1)
                min_dist, min_idx = dists.min(dim=0)
                wand_center_distance = torch.norm(class_new_center - wand, dim=1).item()

                if min_dist.item() > threshold and wand_center_distance >= self.wander_margin:
                    chosen_feat = class_new_feats[min_idx:min_idx+1].cpu()
                    chosen_path = class_new_paths[min_idx.item()]

                    if strategy == 'replace':
                        old_id = self.wanderer_ids[class_idx][wand_idx]
                        new_id = self.current_id
                        self.current_id += 1
                        self.wanderer_library[class_idx][wand_idx] = chosen_feat.squeeze(0)
                        self.wanderer_ids[class_idx][wand_idx] = new_id
                        if old_id != -1:
                            del self.feature_path_map[old_id]
                        self.feature_path_map[new_id] = [chosen_path]
                        self.path_to_features[chosen_path].append(new_id)

                    elif strategy == 'add' and wanders.shape[0] < self.num_wanderers_per_class:
                        new_id = self.current_id
                        self.current_id += 1
                        self.wanderer_library[class_idx] = torch.cat(
                            [self.wanderer_library[class_idx], chosen_feat.squeeze(0).unsqueeze(0)], dim=0)
                        self.wanderer_ids[class_idx].append(new_id)
                        self.id_to_type[new_id] = "wanderer"
                        self.feature_path_map[new_id] = [chosen_path]
                        self.path_to_features[chosen_path].append(new_id)

                if self.ema_wanderer is not None:
                    self.ema_wanderer[class_idx] = (
                        self.ema_decay * self.ema_wanderer[class_idx] + 
                        (1 - self.ema_decay) * new_proto
                ) 

    def get_prototype_info(self, prototype_id):

        if prototype_id not in self.id_to_type:
            raise ValueError(f" ID={prototype_id} not exist")
        
        proto_type = self.id_to_type[prototype_id]
        
        if proto_type == "prototype":

            for class_idx in range(self.num_classes):
                for proto_idx in range(self.prototypes_per_class):
                    if self.prototype_ids[class_idx, proto_idx] == prototype_id:
                        return {
                            "id": prototype_id,
                            "type": "typical",
                            "class": class_idx,
                            "index": proto_idx,
                            "feature": self.prototype_library[class_idx, proto_idx].tolist(),
                            "paths": self.feature_path_map.get(prototype_id, []),
                            "distance_to_center": torch.norm(
                                self.prototype_library[class_idx, proto_idx] - 
                                self.prototype_library[class_idx].mean(dim=0)
                            ).item()
                        }
        else:  # wanderer

            for class_idx in range(self.num_classes):
                for w_idx in range(self.num_wanderers_per_class):
                    if self.wanderer_ids[class_idx, w_idx] == prototype_id:
                        return {
                            "id": prototype_id,
                            "type": "wandering",
                            "class": class_idx,
                            "index": w_idx,
                            "feature": self.wanderer_library[class_idx, w_idx].tolist(),
                            "paths": self.feature_path_map.get(prototype_id, []),
                            "distance_to_center": torch.norm(
                                self.wanderer_library[class_idx, w_idx] - 
                                self.prototype_library[class_idx].mean(dim=0)
                            ).item()
                        }
        
        return None

    def visualize(self):

        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
        

        if self.prototype_library is None:
            raise ValueError("not initialized")
        

        all_prototypes = torch.cat([
            self.prototype_library.view(-1, self.feature_dim),
            self.wanderer_library.view(-1, self.feature_dim)
        ], dim=0).cpu().numpy()
        

        tsne = TSNE(n_components=2, random_state=42)
        prototypes_2d = tsne.fit_transform(all_prototypes)
        

        proto_count = self.num_classes * self.prototypes_per_class
        proto_2d = prototypes_2d[:proto_count]
        wanderer_2d = prototypes_2d[proto_count:]
        

        plt.figure(figsize=(12, 10))
        

        for class_idx in range(self.num_classes):
            start = class_idx * self.prototypes_per_class
            end = start + self.prototypes_per_class
            points = proto_2d[start:end]
            plt.scatter(points[:, 0], points[:, 1], 
                        label=f'Class {class_idx} (typical)', 
                        alpha=0.7, marker='o')
            
            # ID
            # for i in range(len(points)):
            #     prototype_id = self.prototype_ids[class_idx, i]
            #     if prototype_id != -1:
            #         plt.annotate(str(prototype_id), 
            #                     (points[i, 0], points[i, 1]), 
            #                     fontsize=9, color='black')
        

        for class_idx in range(self.num_classes):
            start = class_idx * self.num_wanderers_per_class
            end = start + self.num_wanderers_per_class
            points = wanderer_2d[start:end]
            plt.scatter(points[:, 0], points[:, 1], 
                        label=f'Class {class_idx} (wander)', 
                        alpha=0.7, marker='x')
            
        
        plt.legend()
        plt.title('Prototype library visualization')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.grid(True)
        return plt

    def save(self, path):
        """保存原型库及映射关系"""
        torch.save({
            "num_classes": self.num_classes,
            "prototypes_per_class": self.prototypes_per_class,
            "num_wanderers_per_class": self.num_wanderers_per_class,
            "wander_margin": self.wander_margin,
            "prototype_library": self.prototype_library,
            "wanderer_library": self.wanderer_library,
            "prototype_ids": self.prototype_ids,
            "wanderer_ids": self.wanderer_ids,
            "id_to_type": self.id_to_type,
            "current_id": self.current_id,
            "feature_path_map": dict(self.feature_path_map),
            "path_to_features": dict(self.path_to_features),
            "feature_dim": self.feature_dim
        }, path)
        print(f"saved to {path}")

    @classmethod
    def load(cls, path):

        data = torch.load(path,weights_only=False)
        instance = cls(
            data["num_classes"], 
            data["prototypes_per_class"],
            data["num_wanderers_per_class"],
            data["wander_margin"]
        )
        instance.prototype_library = data["prototype_library"]
        instance.wanderer_library = data["wanderer_library"]
        instance.prototype_ids = data["prototype_ids"]
        instance.wanderer_ids = data["wanderer_ids"]
        instance.id_to_type = data["id_to_type"]
        instance.current_id = data["current_id"]
        instance.feature_path_map = defaultdict(list, data["feature_path_map"])
        instance.path_to_features = defaultdict(list, data["path_to_features"])
        instance.feature_dim = data["feature_dim"]
        if instance.prototype_library is not None:
            instance.ema_prototypes = instance.prototype_library.clone().detach()
            instance.ema_wanderer = instance.wanderer_library.clone().detach()
        print(f"include {instance.current_id} prototypes "
              f"({instance.num_classes} class, each class {instance.prototypes_per_class} typical proto + {instance.num_wanderers_per_class} wandering proto)")
        return instance


if __name__ == "__main__":

    np.random.seed(42)
    num_samples = 100
    feature_dim = 256
    n_classes = 4
    prototypes_per_class = 5
    wanderers_per_class = 2


    features = torch.randn(num_samples, feature_dim)
    labels = torch.randint(0, n_classes, (num_samples,))
    paths = [f"slide_{i}.png" for i in range(num_samples)]


    library = FeaturePrototypeLibrary(
        num_classes=n_classes, 
        prototypes_per_class=prototypes_per_class,
        num_wanderers_per_class=wanderers_per_class,
        wander_margin=0.3
    )
    library.create(features, labels, paths)


    new_features = torch.randn(10, feature_dim)
    new_labels = torch.randint(0, n_classes, (10,))
    new_paths = [f"new_slide_{i}.png" for i in range(10)]


    library.update(new_features, new_labels, new_paths, threshold=0.8, strategy='replace')

    prototype_id = 5
    info = library.get_prototype_info(prototype_id)
    if info:
        print(f"Prototype {prototype_id} Info:")
        print(f"  Type: {info['type']}")
        print(f"  Class: {info['class']}")
        print(f"  Distance_to_center: {info['distance_to_center']:.4f}")
        print(f"  paths: {info['paths']}")
    else:
        print(f"not found {prototype_id}")

    plt = library.visualize()
    plt.show()


    library.save("prototype_library.pth")

    loaded_library = FeaturePrototypeLibrary.load("prototype_library.pth")


 
