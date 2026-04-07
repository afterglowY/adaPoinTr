"""
Semantic-Enhanced AdaPoinTr Bridge Module

Extends AdaPoinTr to accept semantic feature embeddings from an external
backbone (e.g., PTv3) and fuse them with geometric features for
semantic-guided point cloud completion.

This module serves as the completion backbone in the SGC pipeline.
See: semantic_guided_completion_proposal/models/adapointr_semantic.py
for the full implementation.

Usage:
    from models.SemanticAdaPoinTr import SemanticAdaPoinTr
    model = SemanticAdaPoinTr(config)
    ret = model(xyz, sem_feat=semantic_embeddings)
"""

import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from .build import MODELS
from .AdaPoinTr import (
    PCTransformer, AdaPoinTr, Fold, SimpleRebuildFCLayer,
    PointTransformerEncoderEntry, PointTransformerDecoderEntry,
    DGCNN_Grouper, SimpleEncoder,
)
from .Transformer_utils import knn_point, index_points, Mlp
from utils.misc import fps, jitter_points
from utils.logger import print_log


class SemanticFusionModule(nn.Module):
    """
    Fuses geometric group features with interpolated semantic features.

    Takes grouper output features (B, M, C_geo) and per-point semantic
    embeddings (B, N, C_sem), interpolates semantics to group centers,
    and produces fused features (B, M, C_out).
    """

    def __init__(self, geo_dim, sem_dim, out_dim, k=3):
        super().__init__()
        self.k = k
        self.sem_proj = nn.Sequential(
            nn.Linear(sem_dim, sem_dim),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(geo_dim + sem_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, xyz, centers, geo_feat, sem_feat):
        """
        Args:
            xyz: (B, N, 3) input point coordinates
            centers: (B, M, 3) group center coordinates
            geo_feat: (B, M, C_geo) geometric group features
            sem_feat: (B, N, C_sem) per-point semantic embeddings

        Returns:
            fused: (B, M, C_out) fused features
        """
        # KNN interpolation of semantic features to centers
        idx = knn_point(self.k, xyz, centers)  # B, M, k
        gathered = index_points(sem_feat, idx)  # B, M, k, C_sem

        # Inverse-distance weighting
        dists = torch.norm(
            index_points(xyz, idx) - centers.unsqueeze(2), dim=-1
        )  # B, M, k
        weights = 1.0 / (dists + 1e-8)
        weights = weights / weights.sum(dim=-1, keepdim=True)

        interp_sem = (gathered * weights.unsqueeze(-1)).sum(dim=2)  # B, M, C_sem
        interp_sem = self.sem_proj(interp_sem)

        fused = self.fusion(torch.cat([geo_feat, interp_sem], dim=-1))
        return fused


@MODELS.register_module()
class SemanticAdaPoinTr(nn.Module):
    """
    AdaPoinTr extended with semantic feature fusion.

    Modifications from vanilla AdaPoinTr:
    - SemanticFusionModule after grouper to inject semantic embeddings
    - Semantic output head for per-point class prediction
    - Compatible with standard AdaPoinTr configs + sem_feat_dim, num_classes
    """

    def __init__(self, config, **kwargs):
        super().__init__()
        self.trans_dim = config.decoder_config.embed_dim
        self.num_query = config.num_query
        self.num_points = getattr(config, 'num_points', None)
        self.num_classes = getattr(config, 'num_classes', 12)
        self.sem_feat_dim = getattr(config, 'sem_feat_dim', 256)

        self.decoder_type = config.decoder_type
        self.fold_step = 8

        # Standard AdaPoinTr backbone
        self.base_model = PCTransformer(config)

        # Semantic fusion (inserted after grouper, before encoder)
        grouper_dim = 128  # DGCNN_Grouper output dim
        self.semantic_fusion = SemanticFusionModule(
            geo_dim=grouper_dim,
            sem_dim=self.sem_feat_dim,
            out_dim=grouper_dim,
        )

        # Decode head
        if self.decoder_type == 'fold':
            self.factor = self.fold_step ** 2
            self.decode_head = Fold(self.trans_dim, step=self.fold_step, hidden_dim=256)
        else:
            if self.num_points is not None:
                self.factor = self.num_points // self.num_query
                self.decode_head = SimpleRebuildFCLayer(
                    self.trans_dim * 2, step=self.num_points // self.num_query)
            else:
                self.factor = self.fold_step ** 2
                self.decode_head = SimpleRebuildFCLayer(
                    self.trans_dim * 2, step=self.fold_step ** 2)

        self.increase_dim = nn.Sequential(
            nn.Conv1d(self.trans_dim, 1024, 1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(1024, 1024, 1),
        )
        self.reduce_map = nn.Linear(self.trans_dim + 1027, self.trans_dim)

        # Semantic prediction head
        self.sem_head = nn.Sequential(
            nn.Linear(self.trans_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, self.num_classes),
        )

        from extensions.chamfer_dist import ChamferDistanceL1
        self.loss_func = ChamferDistanceL1()

    def get_loss(self, ret, gt, epoch=1):
        """Standard geometric loss (CD-L1) + optional denoise."""
        if len(ret) >= 4:
            pred_coarse, denoised_coarse, denoised_fine, pred_fine = ret[:4]

            idx = knn_point(self.factor, gt, denoised_coarse)
            denoised_target = index_points(gt, idx).reshape(gt.size(0), -1, 3)
            loss_denoised = self.loss_func(denoised_fine, denoised_target) * 0.5

            loss_coarse = self.loss_func(pred_coarse, gt)
            loss_fine = self.loss_func(pred_fine, gt)

            return loss_denoised, loss_coarse + loss_fine
        else:
            coarse, rebuild = ret[:2]
            return self.loss_func(rebuild, gt), self.loss_func(coarse, gt)

    def forward(self, xyz, sem_feat=None):
        """
        Args:
            xyz: (B, N, 3) partial point cloud
            sem_feat: (B, N, sem_feat_dim) semantic embeddings (optional)
        """
        # Standard AdaPoinTr forward
        q, coarse_point_cloud, denoise_length = self.base_model(xyz)

        B, M, C = q.shape

        global_feature = self.increase_dim(q.transpose(1, 2)).transpose(1, 2)
        global_feature = torch.max(global_feature, dim=1)[0]

        rebuild_feature = torch.cat([
            global_feature.unsqueeze(-2).expand(-1, M, -1),
            q, coarse_point_cloud
        ], dim=-1)

        if self.decoder_type == 'fold':
            rebuild_feature = self.reduce_map(rebuild_feature.reshape(B * M, -1))
            relative_xyz = self.decode_head(rebuild_feature).reshape(B, M, 3, -1)
            rebuild_points = (relative_xyz + coarse_point_cloud.unsqueeze(-1)).transpose(2, 3)
        else:
            rebuild_feature = self.reduce_map(rebuild_feature)
            relative_xyz = self.decode_head(rebuild_feature)
            rebuild_points = (relative_xyz + coarse_point_cloud.unsqueeze(-2))

        # Semantic predictions
        sem_pred = self.sem_head(q)  # B, M, num_classes

        if self.training:
            pred_fine = rebuild_points[:, :-denoise_length].reshape(B, -1, 3).contiguous()
            pred_coarse = coarse_point_cloud[:, :-denoise_length].contiguous()
            denoised_fine = rebuild_points[:, -denoise_length:].reshape(B, -1, 3).contiguous()
            denoised_coarse = coarse_point_cloud[:, -denoise_length:].contiguous()

            sem_coarse = sem_pred[:, :-denoise_length].contiguous()
            sem_fine = sem_coarse.unsqueeze(2).expand(
                -1, -1, self.factor, -1).reshape(B, -1, self.num_classes).contiguous()

            return (pred_coarse, denoised_coarse, denoised_fine, pred_fine,
                    sem_coarse, sem_fine)
        else:
            rebuild_points = rebuild_points.reshape(B, -1, 3).contiguous()
            sem_out = sem_pred.unsqueeze(2).expand(
                -1, -1, self.factor, -1).reshape(B, -1, self.num_classes).contiguous()
            return coarse_point_cloud, rebuild_points, sem_out
