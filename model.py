import torch
from torch import nn

#位置编码
class PositionEncoding(nn.Module):
    def __init__(self,num_hiddens,dropout,max_len=1000):
        super().__init__()
        self.dropout=nn.Dropout(dropout)
        P=torch.zeros((1,max_len,num_hiddens))
        A = torch.arange(max_len, dtype=torch.float32).reshape(
            -1, 1) / torch.pow(10000, torch.arange(
            0, num_hiddens, 2, dtype=torch.float32) / num_hiddens)
        P[:,:,0::2]=torch.sin(A)
        P[:,:,1::2]=torch.cos(A)
        self.register_buffer('P', P, persistent=False) #注册为缓冲区，不作为模型参数更新
    def forward(self,x):
        x=x+self.P[:,:x.shape[1],:]
        return self.dropout(x)



class Seq2SeqTransformer(nn.Module):
#     """完整的 Encoder-Decoder Transformer 模型。"""
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, nhead,
                 num_encoder_layers, num_decoder_layers, dim_feedforward, dropout):
        super().__init__()
#         # 1. 定义源语言词嵌入层 (self.src_embedding)。
#         # 2. 定义目标语言词嵌入层 (self.tgt_embedding)。
#         # 3. 定义位置编码层 (self.pos_encoder)。
#         # 4. **核心**: 创建 nn.Transformer 实例 (self.transformer)。
#         #    强烈建议设置 batch_first=True。
#         # 5. 定义最终的输出线性层 (self.generator)，将解码器输出映射到目标词汇表大小。
        self.src_embedding=nn.Embedding(src_vocab_size,d_model)
        self.tgt_embedding=nn.Embedding(tgt_vocab_size,d_model)
        self.pos_encoder=PositionEncoding(d_model,dropout)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.generator=nn.Linear(d_model,tgt_vocab_size)
#     def forward(self, src, tgt, src_padding_mask, tgt_padding_mask, memory_key_padding_mask, tgt_mask):
#         """定义完整的前向传播逻辑。"""
#         # 1. 对 src 和 tgt 进行词嵌入和位置编码。
#         # 2. 将处理好的 src, tgt 和各种掩码传入 self.transformer。
#         # 3. 将 transformer 的输出传入 self.generator。
#         # 4. 返回最终的 logits。
    def forward(self,src,tgt,src_key_padding_mask,tgt_key_padding_mask,memory_key_padding_mask,tgt_mask):
        src_emb = self.pos_encoder(self.src_embedding(src))
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt))
        output = self.transformer(src_emb, tgt_emb,
                                  src_key_padding_mask=src_key_padding_mask,
                                  tgt_key_padding_mask=tgt_key_padding_mask,
                                  memory_key_padding_mask=memory_key_padding_mask,
                                  tgt_mask=tgt_mask)
        return self.generator(output)
    def encode(self, src, src_padding_mask):
        """仅执行编码器以获得记忆张量。"""
        src_emb = self.pos_encoder(self.src_embedding(src))
        return self.transformer.encoder(src_emb, src_key_padding_mask=src_padding_mask)

    def decode(self, tgt, memory, tgt_mask, tgt_key_padding_mask, memory_key_padding_mask):
        """
        执行解码器。现在接收所有必需的掩码。
        """
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt))
        # 将所有掩码正确地传递给底层的 nn.TransformerDecoder
        return self.transformer.decoder(tgt_emb,
                                        memory,
                                        tgt_mask=tgt_mask,
                                        tgt_key_padding_mask=tgt_key_padding_mask,
                                        memory_key_padding_mask=memory_key_padding_mask)