#在这里进行主程序的运行
from model import *
from train import *
from predict import *
from data_processing import *
import torch
import torch.nn as nn

#transfomer超参数设置    
d_model,nhead=256,4
num_decoder_layers,num_encoder_layers=3,3
dim_feedforward=2048
dropout=0.2
device=torch.device('cuda' if torch.cuda.is_available() else'cpu')

#训练数据迭代器、src词典、tgt词典加载
batch_size,num_steps=32,20
data_iter, src_vocab, tgt_vocab, valid_iter = load_data_nmt(batch_size, num_steps, total_examples=10000, num_validation=1000)

#transformer模型创建
mymodel=Seq2SeqTransformer(
    src_vocab_size=len(src_vocab), 
    tgt_vocab_size=len(tgt_vocab), 
    d_model=d_model, 
    nhead=nhead,
    num_encoder_layers=num_encoder_layers,
    num_decoder_layers=num_decoder_layers,
    dim_feedforward=dim_feedforward,
    dropout=dropout 
)

#---------------------训练模型---------------------
#损失函数和优化器设置
mymodel.to(device)
lr,num_epochs=1,400
optimizer = torch.optim.Adam(mymodel.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
warmup_steps = 3000
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lambda step: (d_model ** -0.5) * min((step + 1) ** -0.5, (step + 1) * warmup_steps ** -1.5)
)

loss = nn.CrossEntropyLoss(ignore_index=tgt_vocab['<pad>'], reduction='none')
loss.to(device)

#训练函数加载
train_seq2seq(mymodel, data_iter, valid_iter,num_epochs, src_vocab,tgt_vocab, device, optimizer, loss,scheduler,num_steps)

#保存模型
torch.save(mymodel.state_dict(), 'transformer_seq2seq.pth')


#---------------------结果预测---------------------
#加载模型
mymodel.load_state_dict(torch.load('best_model.pth'))
mymodel.to(device)



#进行翻译预测 
engs = ['go .', "i lost .", 'hello !', 'he\'s calm .', 'i\'m home .','thanks .','i\'m fat .','hug me .','i love you .']
fras = ['va !', 'j\'ai perdu .', 'salut !','il est calme .', 'je suis chez moi .','merci !','je suis gras .','serre-moi dans tes bras !','je t\'aime .']
header = f"{'英语':<15}{'翻译出法语':<50}{'正确答案':<25}{'正确率得分':>8}"
print(header)
print('-' * len(header))
for eng, fra in zip(engs, fras):
    translation= predict_seq2seq(eng, mymodel, src_vocab, tgt_vocab, num_steps, device)
    print(f"{eng:<15}{translation:<50}{fra:<25}{bleu(translation, fra, k=2)*100:>8.2f}%")


