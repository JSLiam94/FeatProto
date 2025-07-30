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
        self.num_wanderers_per_class = num_wanderers_per_class  # 每类游走原型数量
        self.wander_margin = wander_margin  # 游走原型距离中心的边界
        
        self.prototype_library = None  # 常规原型 [num_classes, prototypes_per_class, feature_dim]
        self.wanderer_library = None    # 游走原型 [num_classes, num_wanderers_per_class, feature_dim]
        self.prototype_ids = None       # 常规原型ID
        self.wanderer_ids = None        # 游走原型ID
        self.id_to_type = {}            # ID到类型的映射 ("prototype" 或 "wanderer")
        self.current_id = 0
        self.feature_dim = None
        self.feature_path_map = defaultdict(list)  # feature_id: [path]
        self.path_to_features = defaultdict(list)  # path: [feature_id]
        self.ema_decay = 0.999
        self.ema_prototypes = None  # 存储EMA平滑后的原型,只用于compare环节比较而不作为原型数据
        self.ema_wanderer = None    # 存储EMA平滑后的游走原型,只用于compare环节比较而不作为原型数据

    def init_ema(self):
        if self.prototype_library is not None:
            self.ema_prototypes = self.prototype_library.clone().detach()
            self.ema_wanderer = self.wanderer_library.clone().detach()

    def create(self, features, labels, paths):
        """
        按标签类别创建原型库，包括常规原型和游走原型
        :param features: 特征张量 [N, D]
        :param labels: 标签张量 [N]（0~num_classes-1）
        :param paths: 路径列表 [N]
        """
        print(f"创建原型库，类别数: {self.num_classes}, 每类原型数: {self.prototypes_per_class}, "
              f"每类游走原型数: {self.num_wanderers_per_class}")
        self.feature_dim = features.shape[1]
        prototype_library = []  # 常规原型
        wanderer_library = []   # 游走原型
        prototype_ids = []
        wanderer_ids = []

        for class_idx in range(self.num_classes):
            # 筛选当前类别的特征、标签、路径
            class_mask = (labels == class_idx)
            class_features = features[class_mask]
            class_paths = [paths[i] for i in np.where(class_mask)[0]]
            N_class = len(class_features)
            
            if N_class == 0:
                # 空类别处理：生成随机常规原型和游走原型
                class_prototypes = torch.randn(1, self.feature_dim)
                class_wanderers = self._generate_wanderers(class_prototypes, n=self.num_wanderers_per_class)
                print(f"类别 {class_idx} 缺少特征，生成随机原型和游走原型")
                class_proto_ids = []
                class_wanderer_ids = []
            else:
                # 确保特征为二维张量
                class_features = class_features.unsqueeze(0) if len(class_features.shape) == 1 else class_features
                N_protos = min(self.prototypes_per_class, N_class)
                
                # 计算类中心并选择常规原型（距离中心最近的样本）
                class_center = class_features.mean(dim=0, keepdim=True)
                distances = torch.norm(class_features - class_center, dim=1)
                _, top_indices = torch.topk(-distances, k=N_protos)  # 升序排序
                class_prototypes = class_features[top_indices]
                
                # 选择游走原型（距离中心适中的样本）
                class_wanderers, wanderer_paths = self._select_wanderers(
                    class_features, class_center, class_paths, top_indices
                )
                
                # 分配常规原型ID
                class_proto_ids = []
                for proto_idx, feat_idx in enumerate(top_indices):
                    prototype_id = self.current_id
                    self.id_to_type[prototype_id] = "prototype"
                    self.current_id += 1
                    class_proto_ids.append(prototype_id)
                    
                    # 关联路径
                    path = class_paths[feat_idx.item()]
                    self.feature_path_map[prototype_id] = [path]
                    self.path_to_features[path].append(prototype_id)
                
                # 分配游走原型ID
                class_wanderer_ids = []
                for w_idx, w_path in enumerate(wanderer_paths):
                    wanderer_id = self.current_id
                    self.id_to_type[wanderer_id] = "wanderer"
                    self.current_id += 1
                    class_wanderer_ids.append(wanderer_id)
                    
                    # 关联路径
                    self.feature_path_map[wanderer_id] = [w_path]
                    self.path_to_features[w_path].append(wanderer_id)
            
            prototype_library.append(class_prototypes)
            wanderer_library.append(class_wanderers)
            prototype_ids.append(class_proto_ids)
            wanderer_ids.append(class_wanderer_ids)

        # 初始化原型库张量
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

        # 初始化ID矩阵
        self.prototype_ids = np.array([
            np.pad(ids, (0, self.prototypes_per_class - len(ids)), mode='constant', constant_values=-1)
            for ids in prototype_ids
        ])
        self.wanderer_ids = np.array([
            np.pad(ids, (0, self.num_wanderers_per_class - len(ids)), mode='constant', constant_values=-1)
            for ids in wanderer_ids
        ])

        print(f"原型库创建完成，总原型数: {self.current_id}, "
              f"常规原型形状: {self.prototype_library.shape}, "
              f"游走原型形状: {self.wanderer_library.shape}")
        self.init_ema()  
        return self

    def _select_wanderers(self, class_features, class_center, class_paths, exclude_indices):
        """
        选择距离中心适中的样本作为游走原型
        :param class_features: 类别特征
        :param class_center: 类别中心
        :param class_paths: 类别路径
        :param exclude_indices: 已选常规原型的索引（需要排除）
        :return: 游走原型张量和对应路径
        """
        distances = torch.norm(class_features - class_center, dim=1)
        exclude_mask = torch.ones(len(distances), dtype=torch.bool, device=distances.device)
        exclude_mask[exclude_indices] = False  # 排除已选常规原型
        
        valid_distances = distances[exclude_mask]
        valid_features = class_features[exclude_mask]
        valid_paths = [class_paths[i] for i in np.where(exclude_mask.cpu())[0]]
        
        if len(valid_distances) == 0:
            # 无可用样本，生成随机游走原型
            return self._generate_wanderers(class_center, n=self.num_wanderers_per_class)
        
        # 计算理想距离范围 [mean_dist - margin, mean_dist + margin]
        mean_dist = valid_distances.mean()
        ideal_min = mean_dist - self.wander_margin
        ideal_max = mean_dist + self.wander_margin
        
        # 找到距离在理想范围内的样本
        in_range_mask = (valid_distances >= ideal_min) & (valid_distances <= ideal_max)
        in_range_features = valid_features[in_range_mask]
        in_range_paths = [valid_paths[i] for i in np.where(in_range_mask.cpu())[0]]
        
        if len(in_range_features) >= self.num_wanderers_per_class:
            # 选择足够数量的样本
            _, top_indices = torch.topk(valid_distances[in_range_mask], k=self.num_wanderers_per_class, largest=False)
            return (in_range_features[top_indices], [in_range_paths[i] for i in top_indices])
        else:
            # 数量不足时，补充随机生成的游走原型
            wanderers = []
            paths = []
            
            # 先添加范围内的样本
            for feat, path in zip(in_range_features, in_range_paths):
                wanderers.append(feat)
                paths.append(path)
            
            # 生成缺失数量的随机游走原型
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
        生成随机游走原型（距离中心适中）
        :param center: 类别中心
        :param n: 生成数量
        :param return_paths: 是否返回路径
        :return: 游走原型张量和路径列表
        """
        with torch.no_grad():
            wanderers = []
            paths = [] if return_paths else None
            
            for i in range(n):
                # 生成随机方向向量
                direction = torch.nn.functional.normalize(torch.randn(1, self.feature_dim), dim=1)
                
                # 控制距离在 [margin/2, margin] 范围内
                distance = self.wander_margin * (0.5 + torch.rand(1).item() * 0.5)
                wanderer = center + direction * distance
                
                wanderers.append(wanderer.squeeze(0))
                if return_paths:
                    paths.append(f"wanderer_{self.current_id}_{i}")
            
            if return_paths:
                return (torch.stack(wanderers), paths)
            return (torch.stack(wanderers), None)

    def compare(self, features, use_wanderers=True):
        """
        比对特征与原型库，支持使用游走原型
        :param features: 输入特征
        :param use_wanderers: 是否使用游走原型
        :return: 类别logits
        """
        if self.prototype_library is None:
            raise ValueError("原型库未初始化")
        
        device = features.device if isinstance(features, torch.Tensor) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.ema_prototypes = self.ema_prototypes.to(device)
        self.ema_wanderer = self.ema_wanderer.to(device)
        self.prototype_library = self.prototype_library.to(device)
        self.wanderer_library = self.wanderer_library.to(device)
        
        # 处理输入特征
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
                # 合并常规原型和游走原型
                prototypes = self.ema_prototypes[class_idx]
                if use_wanderers:
                    wanderers = self.ema_wanderer[class_idx]
                    # 过滤掉全零的游走原型（空类别情况）
                    valid_wanderers = wanderers[~torch.all(wanderers == 0, dim=1)]
                    prototypes = torch.cat([prototypes, valid_wanderers], dim=0)
                
                if prototypes.numel() == 0:
                    continue
                
                # 计算特征突出距离相似度
                m=2
                prototypes = prototypes.unsqueeze(0) if len(prototypes.shape) == 1 else prototypes
                distances = torch.norm(prototypes - feat, dim=1)  # [num_protos]
                similarity = 1 / (1 + distances.pow(m).mean())
                logits[batch_idx, class_idx] = similarity
        
        return logits
    
    def compare_cos(self, features, use_wanderers=True, explain=False):
        """
        比对特征与原型库，支持使用游走原型并提供解释性输出
        :param features: 输入特征
        :param use_wanderers: 是否使用游走原型
        :param explain: 是否返回解释信息
        :return: 分类logits或解释字典
        """
        if self.prototype_library is None:
            raise ValueError("原型库未初始化")
        
        device = features.device if isinstance(features, torch.Tensor) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.prototype_library = self.prototype_library.to(device)
        self.wanderer_library = self.wanderer_library.to(device)
        
        # 处理输入特征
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
        
        # 预计算类别中心
        class_centers = self.prototype_library.mean(dim=1)  # 仅使用常规原型计算中心
        
        for batch_idx in range(batch_size):
            feat = features[batch_idx].unsqueeze(0)  # [1, feature_dim]
            
            for class_idx in range(self.num_classes):
                # 合并常规原型和游走原型
                prototypes = self.prototype_library[class_idx]
                proto_mask = ~torch.all(prototypes == 0, dim=1)  # 过滤空原型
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
                
                # 计算余弦相似度
                similarities = F.cosine_similarity(feat, all_prototypes, dim=1).unsqueeze(0)
 

                if explain:
                    # 记录相似度矩阵
                    start_idx = 0
                    if len(valid_prototypes) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_prototypes)] = similarities[:len(valid_prototypes)]
                        start_idx += len(valid_prototypes)
                    if use_wanderers and len(valid_wanderers) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_wanderers)] = similarities[len(valid_prototypes):]
                
                # 多策略融合相似度

                if len(similarities) > 0:
                    # 平均相似度（标量）
                    avg_sim = similarities.mean()
                    
                    # 最大相似度（最近原型，修正维度）
                    max_sim, max_idx = similarities.max(dim=1)
                    max_sim = max_sim.squeeze()  # 转为标量
                    
                    # 中心相似度（转为标量）
                    center_sim = -torch.cdist(feat, class_centers[class_idx].unsqueeze(0)).squeeze()
                    
                    # 加权融合（确保所有变量为标量）
                    weight_avg = 0.4
                    weight_max = 0.4
                    weight_center = 0.2
                    final_sim = weight_avg * avg_sim + weight_max * max_sim + weight_center * center_sim
                    
                    # 赋值给 logits（维度匹配：标量 → 标量）
                    logits[batch_idx, class_idx] = final_sim
                    logits[batch_idx, class_idx] = final_sim
                    
                    if explain:
                        # 确定最近原型的类型和ID
                        if max_idx < len(valid_prototypes):
                            # 最近原型是常规原型
                            proto_idx = torch.where(proto_mask)[0][max_idx]
                            if len(self.prototype_ids[class_idx]) > proto_idx and self.prototype_ids[class_idx, proto_idx] != -1:
                                nearest_prototype_ids[batch_idx, class_idx] = self.prototype_ids[class_idx, proto_idx]
                                nearest_prototype_types[batch_idx, class_idx] = "prototype"
                        else:
                            # 最近原型是游走原型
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
        比对特征与原型库，支持使用游走原型并提供解释性输出
        :param features: 输入特征
        :param use_wanderers: 是否使用游走原型
        :param explain: 是否返回解释信息
        :return: 分类logits或解释字典
        """
        if self.prototype_library is None:
            raise ValueError("原型库未初始化")
        
        device = features.device if isinstance(features, torch.Tensor) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.prototype_library = self.prototype_library.to(device)
        self.wanderer_library = self.wanderer_library.to(device)
        
        # 处理输入特征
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
        
        # 预计算类别中心
        class_centers = self.prototype_library.mean(dim=1)  # 仅使用常规原型计算中心
        
        for batch_idx in range(batch_size):
            feat = features[batch_idx].unsqueeze(0)  # [1, feature_dim]
            
            for class_idx in range(self.num_classes):
                # 合并常规原型和游走原型
                prototypes = self.prototype_library[class_idx]
                proto_mask = ~torch.all(prototypes == 0, dim=1)  # 过滤空原型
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
                
                # 计算距离矩阵 [1, num_prototypes]
                m = 2
                distances = torch.cdist(feat, all_prototypes).squeeze(0)
                similarities = 1 / (1 + distances.pow(m))   # [num_protos]  

                if explain:
                    # 记录相似度矩阵
                    start_idx = 0
                    if len(valid_prototypes) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_prototypes)] = similarities[:len(valid_prototypes)]
                        start_idx += len(valid_prototypes)
                    if use_wanderers and len(valid_wanderers) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_wanderers)] = similarities[len(valid_prototypes):]
                
                # 多策略融合相似度
                if len(similarities) > 0:
                    # 平均相似度
                    avg_sim = similarities.mean()
                    # 最大相似度（最近原型）
                    max_sim, max_idx = similarities.max(dim=0)
                    # 中心相似度
                    #center_sim = -torch.cdist(feat, class_centers[class_idx].unsqueeze(0)).squeeze(0)
                    d_ctr = torch.cdist(feat, class_centers[class_idx].unsqueeze(0)).squeeze(0)
                    center_sim = 1 / (1 + d_ctr.pow(m))
                    
                    # 加权融合
                    weight_avg = 0.4
                    weight_max = 0.4
                    weight_center = 0.2
                    final_sim = weight_avg * avg_sim + weight_max * max_sim + weight_center * center_sim
                    
                    logits[batch_idx, class_idx] = final_sim
                    
                    if explain:
                        # 确定最近原型的类型和ID
                        if max_idx < len(valid_prototypes):
                            # 最近原型是常规原型
                            proto_idx = torch.where(proto_mask)[0][max_idx]
                            if len(self.prototype_ids[class_idx]) > proto_idx and self.prototype_ids[class_idx, proto_idx] != -1:
                                nearest_prototype_ids[batch_idx, class_idx] = self.prototype_ids[class_idx, proto_idx]
                                nearest_prototype_types[batch_idx, class_idx] = "prototype"
                        else:
                            # 最近原型是游走原型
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
        比对特征与原型库，支持使用游走原型并提供解释性输出
        :param features: 输入特征
        :param use_wanderers: 是否使用游走原型
        :param explain: 是否返回解释信息
        :return: 分类logits或解释字典
        """
        if self.ema_prototypes is None:
            raise ValueError("原型库未初始化")
        
        device = features.device if isinstance(features, torch.Tensor) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.ema_prototypes = self.ema_prototypes.to(device)
        self.ema_wanderer = self.ema_wanderer.to(device)
        self.prototype_library = self.prototype_library.to(device)
        self.wanderer_library = self.wanderer_library.to(device)
        
        # 处理输入特征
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
        
        # 预计算类别中心
        class_centers = self.ema_prototypes.mean(dim=1)  # 仅使用常规原型计算中心
        
        for batch_idx in range(batch_size):
            feat = features[batch_idx].unsqueeze(0)  # [1, feature_dim]
            
            for class_idx in range(self.num_classes):
                # 合并常规原型和游走原型
                prototypes = self.ema_prototypes[class_idx]
                proto_mask = ~torch.all(prototypes == 0, dim=1)  # 过滤空原型
                valid_prototypes = prototypes[proto_mask]
                
                wanderers = self.ema_wanderer[class_idx]
                wanderer_mask = ~torch.all(wanderers == 0, dim=1)
                valid_wanderers = wanderers[wanderer_mask]
                
                if use_wanderers:
                    all_prototypes = torch.cat([valid_prototypes, valid_wanderers], dim=0)
                else:
                    all_prototypes = valid_prototypes
                
                if all_prototypes.numel() == 0:
                    continue
                
                # 计算距离矩阵 [1, num_prototypes]
                distances = torch.cdist(feat, all_prototypes)
                similarities = -distances.squeeze(0)  # 距离转相似度
                
                if explain:
                    # 记录相似度矩阵
                    start_idx = 0
                    if len(valid_prototypes) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_prototypes)] = similarities[:len(valid_prototypes)]
                        start_idx += len(valid_prototypes)
                    if use_wanderers and len(valid_wanderers) > 0:
                        similarity_matrix[batch_idx, class_idx, start_idx:start_idx+len(valid_wanderers)] = similarities[len(valid_prototypes):]
                
                # 多策略融合相似度
                if len(similarities) > 0:
                    # 平均相似度
                    avg_sim = similarities.mean()
                    # 最大相似度（最近原型）
                    max_sim, max_idx = similarities.max(dim=0)
                    # 中心相似度
                    center_sim = -torch.cdist(feat, class_centers[class_idx].unsqueeze(0)).squeeze(0)
                    
                    # 加权融合
                    weight_avg = 0.4
                    weight_max = 0.4
                    weight_center = 0.2
                    final_sim = weight_avg * avg_sim + weight_max * max_sim + weight_center * center_sim
                    
                    logits[batch_idx, class_idx] = final_sim
                    
                    if explain:
                        # 确定最近原型的类型和ID
                        if max_idx < len(valid_prototypes):
                            # 最近原型是常规原型
                            proto_idx = torch.where(proto_mask)[0][max_idx]
                            if len(self.prototype_ids[class_idx]) > proto_idx and self.prototype_ids[class_idx, proto_idx] != -1:
                                nearest_prototype_ids[batch_idx, class_idx] = self.prototype_ids[class_idx, proto_idx]
                                nearest_prototype_types[batch_idx, class_idx] = "prototype"
                        else:
                            # 最近原型是游走原型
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

    def update1(self, new_features, new_labels, new_paths, threshold=0.7, strategy='replace'):
        """
        更新原型库，包括常规原型和游走原型
        :param new_features: 新特征 [M, D]
        :param new_labels: 新标签 [M]
        :param new_paths: 新路径 [M]
        :param threshold: 更新阈值
        :param strategy: 更新策略 ('replace' 或 'add')
        """
        if self.prototype_library is None:
            raise ValueError("请先调用create()初始化原型库")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        new_features = new_features.float().to(device)
        new_labels  = new_labels.long().to(device)
        
        for class_idx in range(self.num_classes):
            class_mask = (new_labels == class_idx)
            class_new_features = new_features[class_mask]
            #class_new_paths = [new_paths[i] for i in np.where(class_mask.cpu())[0]]
            class_new_paths = [new_paths[i] for i in torch.nonzero(class_mask, as_tuple=True)[0]]
            N_new = len(class_new_features)
            new_proto = class_new_features.mean(dim=0)  #ema某类别的所有新特征的​​均值向量
            
            if N_new == 0:
                continue  # 无新特征，跳过
            
            class_prototypes = self.prototype_library[class_idx]
            class_wanderers = self.wanderer_library[class_idx]
            class_center = class_prototypes.mean(dim=0, keepdim=True)

            for feat, path in zip(class_new_features, class_new_paths):
                feat = feat.unsqueeze(0)
                
                # 计算与常规原型的距离
                proto_distances = torch.norm(class_prototypes - feat, dim=1)
                min_proto_dist, min_proto_idx = torch.min(proto_distances, dim=0)
                
                # 计算与游走原型的距离
                wanderer_distances = torch.norm(class_wanderers - feat, dim=1)
                min_wanderer_dist, min_wanderer_idx = torch.min(wanderer_distances, dim=0)
                
                # 计算与类别中心的距离
                center_distance = torch.norm(feat - class_center, dim=1).item()
                
                # 决定更新常规原型还是游走原型
                if min_proto_dist > threshold and center_distance < self.wander_margin:
                    # 更新常规原型（距离中心较近但超过阈值）
                    """                   
                    if strategy == 'replace':
                        # 替换距离最远的常规原型
                        farthest_idx = torch.argmax(proto_distances).item()
                        old_id = self.prototype_ids[class_idx][farthest_idx]
                        self.prototype_library[class_idx][farthest_idx] = feat
                        self.feature_path_map[old_id] = [path]
                        self.path_to_features[path].append(old_id)
                    """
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
                        # 添加新常规原型
                        prototype_id = self.current_id
                        self.id_to_type[prototype_id] = "prototype"
                        self.prototype_library[class_idx] = torch.cat([class_prototypes, feat], dim=0)
                        self.prototype_ids[class_idx][len(class_prototypes)-1] = prototype_id
                        self.current_id += 1
                        self.feature_path_map[prototype_id] = [path]
                        self.path_to_features[path].append(prototype_id)
                
                elif min_wanderer_dist > threshold and center_distance >= self.wander_margin:
                    # 更新游走原型（距离中心适中但超过阈值）
                    """
                    if strategy == 'replace':
                        # 替换距离最远的游走原型
                        farthest_idx = torch.argmax(wanderer_distances).item()
                        old_id = self.wanderer_ids[class_idx][farthest_idx]
                        self.wanderer_library[class_idx][farthest_idx] = feat
                        self.feature_path_map[old_id] = [path]
                        self.path_to_features[path].append(old_id)
                    """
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
                        # 添加新游走原型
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

        
        print(f"更新后总原型数: {self.current_id}, "
              f"常规原型数: {self.prototype_library.shape[0] * self.prototypes_per_class}, "
              f"游走原型数: {self.wanderer_library.shape[0] * self.num_wanderers_per_class}")

    def update(self, new_features, new_labels, new_paths,
                threshold=0.7, strategy='replace'):
        """
        仅改动遍历顺序：对每个类的“常规原型/游走原型”循环，
        再去找离它最近的新样本，判断是否需要替换/新增。
        其余逻辑与 update 完全一致。
        """
        if self.prototype_library is None:
            raise ValueError("请先调用 create() 初始化原型库")

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        new_features = new_features.float().to(device)
        new_labels  = new_labels.long().to(device)

        for class_idx in range(self.num_classes):
            mask = new_labels == class_idx
            class_new_feats = new_features[mask]
            #class_new_paths = [new_paths[i] for i in np.where(mask.cpu())[0]]
            class_new_paths = [new_paths[i] for i in torch.nonzero(mask, as_tuple=True)[0]]
            class_new_center = class_new_feats.mean(dim=0, keepdim=True)
            new_proto = class_new_feats.mean(dim=0)  #某类别的所有新特征的​​均值向量
            
            N_new = len(class_new_feats)
            if N_new == 0:
                continue

            #常规原型
            protos = self.ema_prototypes[class_idx].to(device)
            for proto_idx, proto in enumerate(protos):
                proto = proto.unsqueeze(0)               # [1, D]
                dists = torch.norm(class_new_feats - proto, dim=1)   # 与所有新样本的距离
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

            #游走原型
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
        """获取原型的详细信息，包括是否为游走原型"""
        if prototype_id not in self.id_to_type:
            raise ValueError(f"原型 ID={prototype_id} 不存在")
        
        proto_type = self.id_to_type[prototype_id]
        
        if proto_type == "prototype":
            # 查找常规原型
            for class_idx in range(self.num_classes):
                for proto_idx in range(self.prototypes_per_class):
                    if self.prototype_ids[class_idx, proto_idx] == prototype_id:
                        return {
                            "id": prototype_id,
                            "type": "常规原型",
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
            # 查找游走原型
            for class_idx in range(self.num_classes):
                for w_idx in range(self.num_wanderers_per_class):
                    if self.wanderer_ids[class_idx, w_idx] == prototype_id:
                        return {
                            "id": prototype_id,
                            "type": "游走原型",
                            "class": class_idx,
                            "index": w_idx,
                            "feature": self.wanderer_library[class_idx, w_idx].tolist(),
                            "paths": self.feature_path_map.get(prototype_id, []),
                            "distance_to_center": torch.norm(
                                self.wanderer_library[class_idx, w_idx] - 
                                self.prototype_library[class_idx].mean(dim=0)
                            ).item()
                        }
        
        return None  # 未找到

    def visualize(self):
        """可视化原型分布，区分常规原型和游走原型"""
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
        
        # 确保原型库已初始化
        if self.prototype_library is None:
            raise ValueError("原型库未初始化")
        
        # 合并所有原型进行降维
        all_prototypes = torch.cat([
            self.prototype_library.view(-1, self.feature_dim),
            self.wanderer_library.view(-1, self.feature_dim)
        ], dim=0).cpu().numpy()
        
        # 使用t-SNE进行降维
        tsne = TSNE(n_components=2, random_state=42)
        prototypes_2d = tsne.fit_transform(all_prototypes)
        
        # 分离常规原型和游走原型的降维结果
        proto_count = self.num_classes * self.prototypes_per_class
        proto_2d = prototypes_2d[:proto_count]
        wanderer_2d = prototypes_2d[proto_count:]
        
        # 创建可视化
        plt.figure(figsize=(12, 10))
        
        # 绘制常规原型
        for class_idx in range(self.num_classes):
            start = class_idx * self.prototypes_per_class
            end = start + self.prototypes_per_class
            points = proto_2d[start:end]
            plt.scatter(points[:, 0], points[:, 1], 
                        label=f'Class {class_idx} (normal)', 
                        alpha=0.7, marker='o')
            
            # 标记常规原型ID
            for i in range(len(points)):
                prototype_id = self.prototype_ids[class_idx, i]
                if prototype_id != -1:
                    plt.annotate(str(prototype_id), 
                                (points[i, 0], points[i, 1]), 
                                fontsize=9, color='black')
        
        # 绘制游走原型
        for class_idx in range(self.num_classes):
            start = class_idx * self.num_wanderers_per_class
            end = start + self.num_wanderers_per_class
            points = wanderer_2d[start:end]
            plt.scatter(points[:, 0], points[:, 1], 
                        label=f'Class {class_idx} (wander)', 
                        alpha=0.7, marker='x')
            
            # 标记游走原型ID
            for i in range(len(points)):
                wanderer_id = self.wanderer_ids[class_idx, i]
                if wanderer_id != -1:
                    plt.annotate(str(wanderer_id), 
                                (points[i, 0], points[i, 1]), 
                                fontsize=9, color='red')
        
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
        print(f"原型库已保存至 {path}")

    @classmethod
    def load(cls, path):
        """加载原型库及映射关系"""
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
        print(f"成功加载原型库，包含 {instance.current_id} 个原型 "
              f"({instance.num_classes} 类，每类 {instance.prototypes_per_class} 常规原型 + {instance.num_wanderers_per_class} 游走原型)")
        return instance

# 示例用法
if __name__ == "__main__":
    # 模拟数据：100个样本，特征维度256，4个类别，每个样本对应一个路径
    np.random.seed(42)
    num_samples = 100
    feature_dim = 256
    n_classes = 4
    prototypes_per_class = 5
    wanderers_per_class = 2

    # 生成特征和标签
    features = torch.randn(num_samples, feature_dim)
    labels = torch.randint(0, n_classes, (num_samples,))
    paths = [f"slide_{i}.png" for i in range(num_samples)]

    # 创建原型库
    library = FeaturePrototypeLibrary(
        num_classes=n_classes, 
        prototypes_per_class=prototypes_per_class,
        num_wanderers_per_class=wanderers_per_class,
        wander_margin=0.3
    )
    library.create(features, labels, paths)

    # 新增10个新特征及路径
    new_features = torch.randn(10, feature_dim)
    new_labels = torch.randint(0, n_classes, (10,))
    new_paths = [f"new_slide_{i}.png" for i in range(10)]

    # 更新原型库
    library.update(new_features, new_labels, new_paths, threshold=0.8, strategy='replace')

    # 查询原型信息
    prototype_id = 5
    info = library.get_prototype_info(prototype_id)
    if info:
        print(f"原型 {prototype_id} 信息:")
        print(f"  类型: {info['type']}")
        print(f"  类别: {info['class']}")
        print(f"  距离中心: {info['distance_to_center']:.4f}")
        print(f"  关联路径: {info['paths']}")
    else:
        print(f"未找到原型 {prototype_id}")

    # 可视化原型分布
    plt = library.visualize()
    plt.show()

    # 保存原型库
    library.save("prototype_library.pth")

    # 加载原型库
    loaded_library = FeaturePrototypeLibrary.load("prototype_library.pth")


    if __name__ == "__main__":
        # 模拟数据：100个样本，特征维度256，4个类别，每个样本对应一个路径
        np.random.seed(42)
        num_samples = 100
        feature_dim = 256
        n_classes = 4
        prototypes_per_class = 25

        # 生成特征和路径
        features = torch.randn(num_samples, feature_dim)
        paths = [f"slide_{i}.png" for i in range(num_samples)]

        # 创建原型库
        library = FeaturePrototypeLibrary(num_classes=n_classes, prototypes_per_class=prototypes_per_class)
        library.load
        # library.create(features, paths)

        # # 新增10个新特征及路径
        # new_features = torch.randn(10, feature_dim)
        # new_paths = [f"new_slide_{i}.png" for i in range(10)]

        # # 以"添加"策略更新（阈值0.8）
        # library.update(new_features, new_paths, threshold=0.8, strategy='replace')


        # # 查询原型ID=5的信息
        # prototype_id = 5
        # info = library.get_prototype_info(prototype_id)
        # print(f"原型 {prototype_id} 所属类别: {info['class']}")
        # print(f"关联路径: {info['paths']}")

        plt = library.visualize()
        plt.show()

        # 保存原型库
        library.save("prototype_library.pth")

        # 加载原型库
        loaded_library = FeaturePrototypeLibrary.load("prototype_library.pth")