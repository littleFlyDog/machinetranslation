import torch


def create_padding_mask(valid_lens, max_len):
    positions = torch.arange(max_len, device=valid_lens.device).unsqueeze(0)
    return positions >= valid_lens.unsqueeze(1)


def create_causal_mask(seq_len, device):
    return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)


def prepare_decoder_masks(dec_tokens, pad_token):
    causal_mask = create_causal_mask(dec_tokens.size(1), dec_tokens.device)
    padding_mask = dec_tokens.eq(pad_token)
    # padding_mask = dec_tokens==pad_token
    return causal_mask, padding_mask


