import torch
from mask import *
import math
import collections

def truncate_pad_1(tokens, num_steps, padding_token):
    tokens = tokens[:num_steps]
    if len(tokens) < num_steps:
        tokens = tokens + [padding_token] * (num_steps - len(tokens))
    return tokens

def postprocess_translation(dec_tokens, tgt_vocab):
    indices = dec_tokens.squeeze(0).tolist()
    filtered = []
    for idx in indices[1:]:
        if idx == tgt_vocab['<eos>']:
            break
        if idx == tgt_vocab['<pad>']:
            continue
        filtered.append(idx)
    words = tgt_vocab.to_tokens(filtered)
    return " ".join(words)

def predict_seq2seq(src_sentence, model, src_vocab, tgt_vocab, num_steps, device):
    """对单个源句子进行翻译。"""
    model.eval()
    with torch.no_grad():
        src_indices = src_vocab[src_sentence.lower().split()] + [src_vocab['<eos>']]
        enc_valid_len = torch.tensor([min(len(src_indices), num_steps)], device=device)
        enc_indices = truncate_pad_1(src_indices, num_steps, src_vocab['<pad>'])
        enc_X = torch.tensor(enc_indices, dtype=torch.long, device=device).unsqueeze(0)
        src_padding_mask = create_padding_mask(enc_valid_len, enc_X.size(1))
        memory = model.encode(enc_X, src_padding_mask)
        dec_X = torch.tensor([[tgt_vocab['<bos>']]], dtype=torch.long, device=device)
        for _ in range(num_steps):
            tgt_mask, tgt_key_padding_mask = prepare_decoder_masks(dec_X, tgt_vocab['<pad>'])
            decoder_output = model.decode(
            tgt=dec_X, 
            memory=memory, 
            tgt_mask=tgt_mask, # 对应 tgt_mask
            tgt_key_padding_mask=tgt_key_padding_mask, # 对应 tgt_key_padding_mask
            memory_key_padding_mask=src_padding_mask # 对应 memory_key_padding_mask
        )
            logits = model.generator(decoder_output)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            dec_X = torch.cat([dec_X, next_token], dim=1)
            if next_token.item() == tgt_vocab['<eos>']:
                break
        return postprocess_translation(dec_X, tgt_vocab)
