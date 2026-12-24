import torch

def bert_embeddings(token_ids: torch.Tensor, segment_ids: torch.Tensor,
                    token_embeddings: torch.Tensor, position_embeddings: torch.Tensor,
                    segment_embeddings: torch.Tensor) -> torch.Tensor:
    """
    Returns the BERT input embeddings with shape (B, S, H) and the dtype of token_embeddings.
    """
    seq_len = token_ids.shape[1]
    tok_emb = token_embeddings[token_ids]
    pos_emb = position_embeddings[:seq_len]
    seg_emb = segment_embeddings[segment_ids]
    return (tok_emb+pos_emb+seg_emb).to(token_embeddings.dtype)
    pass
