import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F

class PrototypeContrastiveLoss(nn.Module):
    
    def __init__(self, temperature=0.1, margin=0.5, use_wanderers=True, 
                 prototype_weight=0.7, wanderer_weight=0.3):
        """
        init
        :param temperature: temperature controls the smoothness of the distribution
        :param margin: margin of positive and negative samples
        :param use_wanderers: whether to use wanderers
        :param prototype_weight: typical prototype weight
        :param wanderer_weight: wanderer weight
        """
        super(PrototypeContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.margin = margin
        self.use_wanderers = use_wanderers
        self.prototype_weight = prototype_weight
        self.wanderer_weight = wanderer_weight
        
    def forward(self, features, labels, prototype_library, prototype_ids, 
                wanderer_library=None, wanderer_ids=None):
        """
        calculate prototype contrastive loss
        :param features: input feature [batch_size, feature_dim]
        :param labels: labels [batch_size]
        :param prototype_library: typical prototype library [num_classes, prototypes_per_class, feature_dim]
        :param prototype_ids: ID of typical prototype [num_classes, prototypes_per_class]
        :param wanderer_library: wander prototype library [num_classes, wanderers_per_class, feature_dim]
        :param wanderer_ids: wander prototypeID [num_classes, wanderers_per_class]
        :return: loss
        """
        batch_size, feature_dim = features.shape
        num_classes = prototype_library.shape[0]
        device = features.device
        
        # init
        loss = torch.tensor(0.0, device=device)
        
        for i in range(batch_size):
            feat = features[i].unsqueeze(0)  # [1, feature_dim]
            label = labels[i].item()
            
            # collect positive prototypes
            positive_prototypes = []
            # add typical prototypes
            class_prototypes = prototype_library[label]
            valid_mask = ~torch.all(class_prototypes == 0, dim=1)
            valid_prototypes = class_prototypes[valid_mask]
            positive_prototypes.append(valid_prototypes)
            
            # add wanderer prototypes
            if self.use_wanderers and wanderer_library is not None:
                class_wanderers = wanderer_library[label]
                valid_w_mask = ~torch.all(class_wanderers == 0, dim=1)
                valid_wanderers = class_wanderers[valid_w_mask]
                positive_prototypes.append(valid_wanderers)
            
            # concat all positive prototypes
            if positive_prototypes:
                positive_prototypes = torch.cat(positive_prototypes, dim=0)
            else:
                continue  
            
            # collect negative prototypes
            negative_prototypes = []
            for c in range(num_classes):
                if c == label:
                    continue
                
                # add negative prototypes
                neg_prototypes = prototype_library[c]
                neg_valid_mask = ~torch.all(neg_prototypes == 0, dim=1)
                neg_valid_prototypes = neg_prototypes[neg_valid_mask]
                negative_prototypes.append(neg_valid_prototypes)
                
                # add positive prototypes
                if self.use_wanderers and wanderer_library is not None:
                    neg_wanderers = wanderer_library[c]
                    neg_w_valid_mask = ~torch.all(neg_wanderers == 0, dim=1)
                    neg_valid_wanderers = neg_wanderers[neg_w_valid_mask]
                    negative_prototypes.append(neg_valid_wanderers)
            
            # concat negative prototypes
            if negative_prototypes:
                negative_prototypes = torch.cat(negative_prototypes, dim=0)
            else:
                continue  
            
            # calculate similarities mix
            pos_similarities = F.cosine_similarity(feat, positive_prototypes) / self.temperature
            neg_similarities = F.cosine_similarity(feat, negative_prototypes) / self.temperature
            
            # calculate contrastive loss
            # loss of positive pairs: try to make the feature similar to the positive prototype
            pos_loss = -torch.logsumexp(pos_similarities, dim=0)
            
            # loss of negative pairs: try to make the feature dissimilar to the negative prototype
            neg_loss = torch.logsumexp(neg_similarities, dim=0)
            
            # combine loss
            instance_loss = torch.clamp(pos_loss + neg_loss + self.margin, min=0.0)
            loss += instance_loss
        
        # average loss
        return loss / batch_size if batch_size > 0 else loss

class PrototypeCenterLoss(nn.Module):
    
    def __init__(self, lambda_center=0.01, use_wanderers=True, 
                 prototype_weight=0.7, wanderer_weight=0.3):
        """
        init
        :param lambda_center: weight of center loss
        :param use_wanderers: whether to use wanderers
        :param prototype_weight: typical prototype weight
        :param wanderer_weight: wanderer weight
        """
        super(PrototypeCenterLoss, self).__init__()
        self.lambda_center = lambda_center
        self.use_wanderers = use_wanderers
        self.prototype_weight = prototype_weight
        self.wanderer_weight = wanderer_weight
        
    def forward(self, features, labels, prototype_library, wanderer_library=None):
        """
        calculate loss
        :param features: input feature [batch_size, feature_dim]
        :param labels: labels [batch_size]
        :param prototype_library: typical prototype library[num_classes, prototypes_per_class, feature_dim]
        :param wanderer_library: wander library[num_classes, wanderers_per_class, feature_dim]
        :return: loss
        """
        batch_size = features.shape[0]
        num_classes = prototype_library.shape[0]
        device = features.device
        loss = torch.tensor(0.0, device=device)
        
        for i in range(batch_size):
            feat = features[i]  # [feature_dim]
            label = labels[i].item()
            
            # calculate class center
            class_prototypes = prototype_library[label]
            valid_mask = ~torch.all(class_prototypes == 0, dim=1)
            valid_prototypes = class_prototypes[valid_mask]
            
            if self.use_wanderers and wanderer_library is not None:
                class_wanderers = wanderer_library[label]
                valid_w_mask = ~torch.all(class_wanderers == 0, dim=1)
                valid_wanderers = class_wanderers[valid_w_mask]
                
                if len(valid_prototypes) > 0 and len(valid_wanderers) > 0:
                    # combine typical and wanderer with weights
                    prototype_center = valid_prototypes.mean(dim=0)
                    wanderer_center = valid_wanderers.mean(dim=0)
                    center = (self.prototype_weight * prototype_center + 
                             self.wanderer_weight * wanderer_center)
                elif len(valid_prototypes) > 0:
                    center = valid_prototypes.mean(dim=0)
                elif len(valid_wanderers) > 0:
                    center = valid_wanderers.mean(dim=0)
                else:
                    continue
            else:
                if len(valid_prototypes) > 0:
                    center = valid_prototypes.mean(dim=0)
                else:
                    continue
            
            # calculate distance to center
            distance = torch.norm(feat - center)
            loss += distance ** 2
        
        return self.lambda_center * loss / batch_size if batch_size > 0 else loss

class CombinedPrototypeLoss(nn.Module):
    """组合原型损失：对比损失 + 中心损失"""
    
    def __init__(self, temperature=0.1, margin=0.5, lambda_center=0.01, 
                 use_wanderers=True, prototype_weight=0.7, wanderer_weight=0.3):
        """
        初始化组合损失
        :param temperature: temperature of the contrastive loss
        :param margin: margin of the contrastive loss
        :param lambda_center: weight of the center loss
        :param use_wanderers: whether to use wanderers
        :param prototype_weight: whether to use prototype
        :param wanderer_weight: weight of the wanderer
        """
        super(CombinedPrototypeLoss, self).__init__()
        self.contrastive_loss = PrototypeContrastiveLoss(
            temperature=temperature, 
            margin=margin,
            use_wanderers=use_wanderers,
            prototype_weight=prototype_weight,
            wanderer_weight=wanderer_weight
        )
        self.center_loss = PrototypeCenterLoss(
            lambda_center=lambda_center,
            use_wanderers=use_wanderers,
            prototype_weight=prototype_weight,
            wanderer_weight=wanderer_weight
        )
        
    def forward(self, features, labels, prototype_library, prototype_ids, 
                wanderer_library=None, wanderer_ids=None):
        """
        计算组合损失
        :param features: input features [batch_size, feature_dim]
        :param labels: labels [batch_size]
        :param prototype_library: typical prototype library[num_classes, prototypes_per_class, feature_dim]
        :param prototype_ids: ID of typical prototype [num_classes, prototypes_per_class]
        :param wanderer_library: wander prototype library [num_classes, wanderers_per_class, feature_dim]
        :param wanderer_ids: ID of wander prototype [num_classes, wanderers_per_class]
        :return: combined loss
        """
        contrastive_loss = self.contrastive_loss(
            features, labels, prototype_library, prototype_ids, 
            wanderer_library, wanderer_ids
        )
        center_loss = self.center_loss(
            features, labels, prototype_library, wanderer_library
        )
        
        return contrastive_loss + center_loss

def define_loss(args):
    if args.loss == "ce_surv":
        loss = CrossEntropySurvLoss(alpha=0.0)
    elif args.loss == "nll_surv":
        loss = NLLSurvLoss(alpha=0.0)
    elif args.loss == "cox_surv":
        loss = CoxSurvLoss()
    elif args.loss == "nll_surv_kl":
        print('########### ', "nll_surv_kl")
        loss = [NLLSurvLoss(alpha=0.0), KLLoss()]
    elif args.loss == "nll_surv_mse":
        print('########### ', "nll_surv_mse")
        loss = [NLLSurvLoss(alpha=0.0), nn.MSELoss()]
    elif args.loss == "nll_surv_l1":
        print('########### ', "nll_surv_l1")
        loss = [NLLSurvLoss(alpha=0.0), nn.L1Loss()]
    elif args.loss == "nll_surv_cos":
        print('########### ', "nll_surv_cos")
        loss = [NLLSurvLoss(alpha=0.0), CosineLoss()]
    elif args.loss == "nll_surv_ol":
        print('########### ', "nll_surv_ol")
        loss = [NLLSurvLoss(alpha=0.0), OrthogonalLoss(gamma=0.5)]
    elif args.loss == "nll_surv_l1_fp":
        print('########### ', "nll_surv_l1_fp")
        fp_Combine = CombinedPrototypeLoss(
            temperature=0.1,
            margin=0.5,
            lambda_center=0.01,
            use_wanderers=True,
            prototype_weight=0.7,
            wanderer_weight=0.3
        )
        loss = [NLLSurvLoss(alpha=0.0), nn.L1Loss(),fp_Combine]

    else:
        raise NotImplementedError
    return loss


def nll_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1)  # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float()  # censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1)  # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    S_padded = torch.cat([torch.ones_like(c), S], 1)  # S(-1) = 0, all patients are alive from (-inf, 0) by definition
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    # h[y] = h(1)
    # S[1] = S(1)
    uncensored_loss = -(1 - c) * (
        torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps))
    )
    censored_loss = -c * torch.log(torch.gather(S_padded, 1, Y + 1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1 - alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss


def ce_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1)  # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float()  # censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1)  # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    # h[y] = h(1)
    # S[1] = S(1)
    S_padded = torch.cat([torch.ones_like(c), S], 1)
    reg = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y) + eps) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    ce_l = -c * torch.log(torch.gather(S, 1, Y).clamp(min=eps)) - (1 - c) * torch.log(1 - torch.gather(S, 1, Y).clamp(min=eps))
    loss = (1 - alpha) * ce_l + alpha * reg
    loss = loss.mean()
    return loss


class CrossEntropySurvLoss(object):
    def __init__(self, alpha=0.15):
        self.alpha = alpha

    def __call__(self, hazards, S, Y, c, alpha=None):
        if alpha is None:
            return ce_loss(hazards, S, Y, c, alpha=self.alpha)
        else:
            return ce_loss(hazards, S, Y, c, alpha=alpha)


# loss_fn(hazards=hazards, S=S, Y=Y_hat, c=c, alpha=0)
class NLLSurvLoss(object):
    def __init__(self, alpha=0.15):
        self.alpha = alpha

    def __call__(self, hazards, S, Y, c, alpha=None):
        if alpha is None:
            return nll_loss(hazards, S, Y, c, alpha=self.alpha)
        else:
            return nll_loss(hazards, S, Y, c, alpha=alpha)

    # h_padded = torch.cat([torch.zeros_like(c), hazards], 1)
    # reg = - (1 - c) * (torch.log(torch.gather(hazards, 1, Y)) + torch.gather(torch.cumsum(torch.log(1-h_padded), dim=1), 1, Y))


class CoxSurvLoss(object):
    def __call__(hazards, S, c, **kwargs):
        # This calculation credit to Travers Ching https://github.com/traversc/cox-nnet
        # Cox-nnet: An artificial neural network method for prognosis prediction of high-throughput omics data
        current_batch_len = len(S)
        R_mat = np.zeros([current_batch_len, current_batch_len], dtype=int)
        for i in range(current_batch_len):
            for j in range(current_batch_len):
                R_mat[i, j] = S[j] >= S[i]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        R_mat = torch.FloatTensor(R_mat).to(device)
        theta = hazards.reshape(-1)
        exp_theta = torch.exp(theta)
        loss_cox = -torch.mean((theta - torch.log(torch.sum(exp_theta * R_mat, dim=1))) * (1 - c))
        return loss_cox


class KLLoss(object):
    def __call__(self, y, y_hat):
        return F.kl_div(y_hat.softmax(dim=-1).log(), y.softmax(dim=-1), reduction="sum")


class CosineLoss(object):
    def __call__(self, y, y_hat):
        return 1 - F.cosine_similarity(y, y_hat, dim=1)


class OrthogonalLoss(nn.Module):
    def __init__(self, gamma=0.5):
        super(OrthogonalLoss, self).__init__()
        self.gamma = gamma

    def forward(self, P, P_hat, G, G_hat):
        pos_pairs = (1 - torch.abs(F.cosine_similarity(P.detach(), P_hat, dim=1))) + (
            1 - torch.abs(F.cosine_similarity(G.detach(), G_hat, dim=1))
        )
        neg_pairs = (
            torch.abs(F.cosine_similarity(P, G, dim=1))
            + torch.abs(F.cosine_similarity(P.detach(), G_hat, dim=1))
            + torch.abs(F.cosine_similarity(G.detach(), P_hat, dim=1))
        )

        loss = pos_pairs + self.gamma * neg_pairs
        return loss
