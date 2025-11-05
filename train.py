import torchvision
from mask import *
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from predict import predict_seq2seq
import math
import collections



def train_seq2seq(model, data_iter, valid_iter,num_epochs, src_vocab,tgt_vocab, device, optimizer, loss,scheduler,num_steps):
    """训练序列到序列模型（改进版）"""
    best_bleu = 0.0
    writer=SummaryWriter("logs")
    # 1. 定义权重初始化函数
    def init_weights(m):
        # 检查模块 m 是否是一个 nn.Module 的实例
        if not isinstance(m, nn.Module):
            return

        # 对线性层进行 Xavier Uniform 初始化
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            # 如果有偏置项，则初始化为零
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        
        # （可选，但常见）对嵌入层进行 Normal 初始化
        # PyTorch 的 nn.Transformer 默认对 Embedding 使用 N(0,1)
        # 论文中提到会在 embedding 后乘以 sqrt(d_model)，这通常在 forward 中完成
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02) # std=0.02 是 BERT 等模型中常见的设置
            # 或者使用 PyTorch 的默认值
            # nn.init.normal_(m.weight) 
            if m.padding_idx is not None:
                # 将 padding token 的嵌入向量初始化为全零
                with torch.no_grad():
                    m.weight[m.padding_idx].fill_(0)
        
        # （可选，但常见）对 LayerNorm 层进行特定初始化
        # LayerNorm 的权重(gamma)初始化为1，偏置(beta)初始化为0
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0)

    # 2. 应用正确的初始化函数
    model.apply(init_weights)
    
    #生成掩码 src_padding_mask,tgt_padding_mask,memory_key_padding_mask,tgt_mask
    for epoch in range(num_epochs):
        model.train()
        # 4. 将 epoch 进度打印移到外层循环
        print(f"Epoch {epoch + 1}/{num_epochs} training...")
        total_loss = 0
        total_tokens = 0
        
        for batch in data_iter:
            optimizer.zero_grad()
            
            X, X_valid_len, Y, Y_valid_len = [x.to(device) for x in batch]
            #计算源句子的填充掩码
            bos = torch.tensor([tgt_vocab['<bos>']] * Y.shape[0],
                          device=device).reshape(-1, 1)
            dec_input = torch.cat([bos, Y[:, :-1]], 1)
            src_key_padding_mask = create_padding_mask(X_valid_len, X.size(1))
            tgt_mask, tgt_key_padding_mask = prepare_decoder_masks(dec_input, tgt_vocab['<pad>'])
# src,tgt,src_key_padding_mask,tgt_key_padding_mask,memory_key_padding_mask,tgt_mask
            Y_hat = model(
                src=X, 
                tgt=dec_input, 
                src_key_padding_mask=src_key_padding_mask, 
                tgt_key_padding_mask=tgt_key_padding_mask, 
                memory_key_padding_mask=src_key_padding_mask, 
                tgt_mask=tgt_mask
            ) 
            
            # 假设 model 返回 (Y_hat, state)
            # Y_hat shape: (batch_size, num_steps, vocab_size)
            # 5. 【关键修改】调整 Y_hat 的形状以匹配损失函数
            # Y_hat shape: (batch_size, num_steps, vocab_size)
            # Y shape: (batch_size, num_steps)
            Y_hat_permuted = Y_hat.permute(0, 2, 1)
            # Y_hat_permuted shape: (batch_size, vocab_size, num_steps)
            
            l = loss(Y_hat_permuted, Y)
            # l shape: (batch_size, num_steps)
            
            # 6. 【关键修改】计算正确的平均损失并进行反向传播
            # l.sum() 会得到这个批次的总损失 (padding位置的损失已经是0)
            # Y_valid_len.sum() 是这个批次中有效 token 的总数
            # 这计算的是每个有效 token 的平均损失，是更标准的做法
            mean_loss = l.sum() / Y_valid_len.sum()
            mean_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            
            # 7. 累积损失和 token 数量，用于 epoch 级别的统计
            with torch.no_grad():
                total_loss += l.sum()
                total_tokens += Y_valid_len.sum()
            scheduler.step()
        avg_epoch_loss = total_loss / total_tokens
        bleu_score = evaluate_bleu(valid_iter, model, src_vocab, tgt_vocab, num_steps, device)
    
        # 只在 BLEU 分数更高时，才覆盖保存最佳模型
        if bleu_score > best_bleu:
            best_bleu = bleu_score
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"  -> New best model saved with BLEU: {best_bleu*100:.2f}%")
        print(f"Epoch {epoch + 1} finished, Loss per token: {avg_epoch_loss:.4f}")
        print(f"Epoch {epoch + 1} finished, BLEU score: {bleu_score:.4f}")
        # 8. (可选) 使用更准确的 epoch 平均损失记录到 TensorBoard
        if (epoch + 1) % 10 == 0:
            writer.add_scalar("loss_per_token", avg_epoch_loss, epoch + 1)
            writer.add_scalar("bleu_score", bleu_score, epoch + 1)
    writer.close()

def evaluate_bleu(valid_iter, model, src_vocab, tgt_vocab, num_steps, device):   
    """在验证集上评估模型并计算平均BLEU分数"""
    
    # 1. 将模型设置为评估模式
    model.eval()
    
    total_bleu_score = 0.0
    num_sentences = 0
    
    # 2. 禁用梯度计算，以加速并节省内存
    with torch.no_grad():
        # 3. 遍历验证数据迭代器
        for src_sentence_tokens, tgt_sentence_tokens in valid_iter:
            # data_iter 返回的是 token 列表，我们需要将它们变回字符串
            src_sentence = " ".join(src_sentence_tokens)
            tgt_sentence = " ".join(tgt_sentence_tokens)
            translation= predict_seq2seq(
                    src_sentence=src_sentence,
                    model=model,
                    src_vocab=src_vocab,
                    tgt_vocab=tgt_vocab,
                    num_steps=num_steps,
                    device=device
                )


                
            # 5. 计算 BLEU 分数并累加
            total_bleu_score += bleu(translation, tgt_sentence, k=2)
            num_sentences += 1


    # 6. 返回平均 BLEU 分数
    average_bleu = total_bleu_score / num_sentences if num_sentences > 0 else 0.0
    
    
    return average_bleu

def bleu(pred_seq, label_seq, k):  
    """计算BLEU"""
    pred_tokens, label_tokens = pred_seq.split(' '), label_seq.split(' ')
    len_pred, len_label = len(pred_tokens), len(label_tokens)
    if len_pred <=1:
        return 0.0
    score = math.exp(min(0, 1 - len_label / len_pred))
    for n in range(1, k + 1):
        num_matches, label_subs = 0, collections.defaultdict(int)
        for i in range(len_label - n + 1):
            label_subs[' '.join(label_tokens[i: i + n])] += 1
        for i in range(len_pred - n + 1):
            if label_subs[' '.join(pred_tokens[i: i + n])] > 0:
                num_matches += 1
                label_subs[' '.join(pred_tokens[i: i + n])] -= 1
        score *= math.pow(num_matches / (len_pred - n + 1), math.pow(0.5, n))
    return score