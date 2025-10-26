from functools import cached_property

import einops
import torch
from attrs import define

from nnsight import LanguageModel
from pydantic import BaseModel
from saeco.components.features.features_param import get_featuresparams
from saeco.misc.nnsite import getsite, setsite
from saeco.trainer.trainable import Trainable
from tqdm import tqdm


class ReplacementModelConfig(BaseModel):
    llm_name: str
    attn_format: str
    mlp_format: str
    embedding_site: str
    ln_formats: list[str] | str

    n_layers: int
    d_data: int
    d_dict: int


@define
class ReplacementModel:
    llm: LanguageModel
    clt: Trainable

    cfg: ReplacementModelConfig

    @cached_property
    def attn_sites(self) -> list[str]:
        return [self.cfg.attn_format.format(layer) for layer in range(self.cfg.n_layers)]

    @cached_property
    def mlp_sites(self) -> list[str]:
        return [self.cfg.mlp_format.format(layer) for layer in range(self.cfg.n_layers)]

    @cached_property
    def ln_sites(self) -> list[str]:
        if isinstance(self.cfg.ln_formats, str):
            self.cfg.ln_formats = [self.cfg.ln_formats]

        return sum(
            [
                [ln_format.format(layer) for layer in range(self.cfg.n_layers)]
                for ln_format in self.cfg.ln_formats
            ],
            [],
        )

    def get_encoder_dirs(self, active_feats: torch.sparse.Tensor) -> torch.Tensor:
        encs = [fp for fp in get_featuresparams(self.clt) if fp.type == "enc"]
        encs.sort(key=lambda x: int(x.param_id))

        weights = torch.stack([enc.param.data for enc in encs], dim=0)

        encoder_dirs = weights[active_feats[0], active_feats[2]]
        return encoder_dirs

    def get_decoder_dirs(self, active_feats: torch.Tensor) -> torch.Tensor:
        decs = [fp for fp in get_featuresparams(self.clt) if fp.type == "dec"]
        decs.sort(key=lambda x: int(x.param_id))
        weights = [dec.param.data for dec in decs]

        dirs = []
        for i in tqdm(range(active_feats.shape[1]), desc="Collecting decoder dirs"):
            layer_idx = active_feats[0, i]
            feat_idx = active_feats[2, i]

            dirs_for_this_feat = torch.zeros(self.cfg.n_layers - layer_idx, self.cfg.d_data)
            for decoder_layer in range(layer_idx, self.cfg.n_layers):

                # Position in the concatenated features for this decoder
                pos_in_concat = layer_idx * self.cfg.d_dict + feat_idx
                dirs_for_this_feat[decoder_layer - layer_idx] = weights[decoder_layer][
                    pos_in_concat, :
                ]

            dirs.append(dirs_for_this_feat.cuda())

        return dirs
