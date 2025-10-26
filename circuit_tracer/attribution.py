import einops
import torch

from nnsight import LanguageModel
from saeco.architectures.matryoshka_clt import MatryoshkaCLT

from saeco.components.sae_cache import SAECache
from saeco.misc.nnsite import getsite, setsite
from tqdm import tqdm

from circuit_tracer.graph import Graph

from circuit_tracer.replacement_model import ReplacementModel, ReplacementModelConfig


def compute_important_logits(
    logits: torch.Tensor, max_n_logits: int, desired_logit_prob: float
) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    top_p, top_idx = torch.topk(probs, max_n_logits)

    cutoff = int(torch.searchsorted(torch.cumsum(top_p, 0), desired_logit_prob))
    top_p, top_idx = top_p[:cutoff], top_idx[:cutoff]

    return top_idx, top_p


def setup_attribution(
    model: ReplacementModel, prompt: torch.tensor
) -> tuple[torch.Tensor, torch.sparse.Tensor, torch.Tensor, torch.Tensor]:
    mlp_inputs = []
    mlp_outputs = []

    with model.llm.trace(prompt):
        embed = getsite(model.llm, model.cfg.embedding_site).output.save()

        for site in model.mlp_sites:
            mlp_inputs.append(getsite(model.llm, site).input.save())

            mlp_outputs.append(getsite(model.llm, site).output.save())

        logits = model.llm.output.logits.save()

    embed = embed[0]  # Remove batch dimension
    logits = logits[0, -1, :]

    mlp_inputs = torch.cat(mlp_inputs, dim=-1)[0].cuda()  # Remove batch dimension

    cache = SAECache()
    cache.acts = ...
    recons = model.clt(mlp_inputs, cache=cache)[-1]  # Select last matryoshka output
    recons = torch.stack(torch.chunk(recons, model.cfg.n_layers, dim=-1))

    # act layers are catted along feature dimension
    acts = (
        einops.rearrange(
            cache.acts,
            "n_toks (n_layers d_dict) -> n_layers n_toks d_dict",
            n_layers=model.cfg.n_layers,
        )[
            :, :, :100
        ]  # TODO REMOVE THIS
        .to_sparse()
        .coalesce()
    )

    mlp_outputs = torch.stack(mlp_outputs).squeeze().cuda()

    error_vecs = mlp_outputs - recons

    return (embed, acts, error_vecs, logits)


def attribute(
    model: ReplacementModel,
    prompt: str,
    max_n_logits: int,
    desired_logit_prob: int,
    batch_size: int,
    max_feature_nodes: int,
) -> Graph:
    prompt_tokens = model.llm.tokenizer(prompt, return_tensors="pt").input_ids[
        0
    ]  # Remove batch dim

    n_toks = prompt_tokens.size(0)

    embed, acts, error_vecs, logits = setup_attribution(model=model, prompt=prompt_tokens)

    print("SHAPE", acts.shape)

    logit_idx, logit_probs = compute_important_logits(
        logits=logits, max_n_logits=max_n_logits, desired_logit_prob=desired_logit_prob
    )
    n_logits = len(logit_idx)

    active_feats = acts.indices()
    activation_levels = acts.values()
    #    n_active_feats = acts.nnz

    # enc_dirs is a tensor of shape [n_active_feats, d_data]
    enc_dirs = model.get_encoder_dirs(active_feats)

    # dec_dirs is a list of n_active_feats tensors of shape [n_layers - layer, d_data]
    # where layer for index i is active_feats[i, 0]
    dec_dirs = model.get_decoder_dirs(active_feats)
    n_active_feats = active_feats.shape[1]

    # attrib_matrix[t, s] represents the attribution of source feature s to target feature t
    n_total_attribs = n_active_feats + model.cfg.n_layers * n_toks + n_logits + n_toks
    attrib_matrix = torch.zeros(n_total_attribs, n_total_attribs)
    print(attrib_matrix.shape)

    progress_bar = tqdm(range(n_active_feats), desc="Attributing feature")
    for i in progress_bar:
        progress_bar.set_description(
            f"Attributing feature {i} -> ({active_feats[0, i]}, {active_feats[1, i]}, {active_feats[2, i]})"
        )
        attrib = attribute_feat(
            model=model,
            prompt=prompt_tokens,
            n_active_feats=n_active_feats,
            active_feats=active_feats,
            activation_levels=activation_levels,
            embed=embed,
            error_vecs=error_vecs,
            t_idx=i,
            enc_dirs=enc_dirs,
            dec_dirs=dec_dirs,
            n_logits=n_logits,
        )
        attrib_matrix[i] = attrib

    print("Logit rows sum:", attrib_matrix[-n_logits:].sum())
    print("Logit cols sum:", attrib_matrix[:, -n_logits:].sum())
    print(
        "Any non-zero logit entries:",
        (attrib_matrix[-n_logits:] != 0).any() or (attrib_matrix[:, -n_logits:] != 0).any(),
    )

    # exit()
    graph = Graph(
        input_string=prompt,
        input_tokens=prompt_tokens,
        active_features=active_feats.T.detach(),
        adjacency_matrix=attrib_matrix.detach(),
        cfg=model.cfg,
        logit_tokens=logit_idx.detach(),
        logit_probabilities=logit_probs.detach(),
        # selected_features=einops.rearrange(active_feats, "dims feats -> feats dims"),
        selected_features=torch.arange(
            n_active_feats, device=active_feats.device
        ),  # Just use all the features
        activation_values=activation_levels.detach(),
    )

    graph.to("cpu")

    return graph


def attribute_feat(
    model: ReplacementModel,
    prompt,
    n_active_feats: int,
    active_feats: torch.Tensor,
    activation_levels: torch.Tensor,
    embed: torch.Tensor,
    error_vecs: torch.Tensor,
    t_idx: int,
    enc_dirs: torch.Tensor,
    dec_dirs: torch.Tensor,
    n_logits: int,
):
    n_toks = prompt.size(0)

    t_layer = active_feats[0, t_idx]
    t_token = active_feats[1, t_idx]
    t_feature = active_feats[2, t_idx]

    inject_dir = torch.zeros(1, n_toks, model.cfg.d_data).cuda()
    inject_dir[0, t_token, :] = enc_dirs[t_idx]

    resid_grads = []
    with model.llm.trace(prompt):
        # TODO: Implement linearizing the model backwards pass of the model
        # (probably will pair with Glen on this)

        # for site in self.attn_sites:
        #     output = getsite(self.model, site).output.save()
        #     output.grad[..., :-768] = 0

        # for site in self.mlp_sites:
        #     output = getsite(self.model, site).output.save()
        #     output.grad = torch.zeros_like(output.grad)

        # for site in self.ln_sites:
        #     output = getsite(self.model, site).output.save()
        #     output.grad = torch.zeros_like(output.grad)

        # Save the residual stream Jacobians
        for site in model.mlp_sites[:t_layer]:
            output = getsite(model.llm, site).output.save()
            resid_grads.append(output.grad.save())

        embed_output = getsite(model.llm, model.cfg.embedding_site).output.save()
        embed_grad = embed_output.grad.save()

        # Backwards with respect to our target encoder direction.
        t_layer_resid = getsite(model.llm, model.mlp_sites[t_layer])
        t_layer_resid.input.backward(gradient=inject_dir)

    if t_layer > 0:
        jacob = torch.stack(resid_grads, dim=0)[:, 0]  # Remove prompt batch dimension

    feat_attribs = torch.zeros(n_active_feats).cuda()

    embed_jacob = embed_grad[0]  # Remove prompt batch dimension

    # Attribute source features
    # TODO: There is a batched way to do this, but i need to batch per source layer,
    # because the number of decoder features varies by layer.
    # In the current representation of decoder dirs this is not-obvious
    for s_idx in range(n_active_feats):
        s_layer = active_feats[0, s_idx]
        s_token = active_feats[1, s_idx]

        if s_layer >= t_layer:
            continue

        decs = dec_dirs[s_idx][: t_layer - s_layer]
        jacob_slice = jacob[s_layer:, s_token]

        sum_of_dec_dots = torch.einsum("ld,ld->", decs, jacob_slice)

        feat_attribs[s_idx] = activation_levels[s_idx] * sum_of_dec_dots

    # Attribute embeddings
    embed_attrib = torch.einsum("td,td->t", embed, embed_jacob)

    # Attribute error nodes
    if t_layer > 0:
        error_vecs_slice = error_vecs[:t_layer]
        partial_error_attrib = torch.einsum("ltd,ltd->lt", error_vecs_slice, jacob)
        partial_error_attrib = einops.rearrange(
            partial_error_attrib, "layers tokens -> (layers tokens)"
        )

        error_attrib = torch.zeros(model.cfg.n_layers * n_toks).cuda()
        error_attrib[: len(partial_error_attrib)] = partial_error_attrib
    else:
        error_attrib = torch.zeros(model.cfg.n_layers * n_toks).cuda()

    # Logits cannot affect feature activations
    logit_attribs = torch.zeros(n_logits).cuda()

    return torch.cat([feat_attribs, error_attrib, embed_attrib, logit_attribs])


if __name__ == "__main__":
    llm = LanguageModel("openai-community/gpt2", device_map="auto")

    arch = MatryoshkaCLT.load("../matryoshka_clt_test_model.pt", load_weights=True)
    arch.setup()

    clt = arch.trainable

    cfg = ReplacementModelConfig(
        "transformer.h.{0}.attn.c_attn",
        "transformer.h.{0}.mlp",
        "transformer.wte",
        ["transformer.h.{0}.ln_1", "transformer.h.{0}.ln_2"],
        12,
        768,
        768 * 8,
    )

    replacement_model = ReplacementModel(
        llm,
        clt,
        cfg,
    )

    print(replacement_model.attn_sites)
    print(replacement_model.mlp_sites)
    print(replacement_model.ln_sites)
    # print(replacement_model.get_encoder_dirs(None))

    replacement_model.attribute_prompt("The Eiffel Tower is in the city of ")

    enc_dir = torch.randn(768)
