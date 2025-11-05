import collections
import torch
import random
def read_data_nmt():
    """载入“英语－法语”数据集"""
    with open('data.txt',encoding='utf-8') as f:
        return f.read()


def preprocess_nmt(text):
    """预处理“英语－法语”数据集"""
    def no_space(char, prev_char):
        return char in set(',.!?') and prev_char != ' '

    # 使用空格替换不间断空格
    # 使用小写字母替换大写字母
    text = text.replace('\u202f', ' ').replace('\xa0', ' ').lower()
    # 在单词和标点符号之间插入空格
    out = [' ' + char if i > 0 and no_space(char, text[i - 1]) else char
           for i, char in enumerate(text)]
    return ''.join(out)

def tokenize_nmt(text, num_examples=None):
    """词元化“英语－法语”数据数据集"""
    source, target = [], []
    for i, line in enumerate(text.split('\n')):#将每句分开，.split返回的是
        if num_examples and i > num_examples:
            break
        parts = line.split('\t')#将英语法语分开
        if len(parts) == 2:
            source.append(parts[0].split(' '))
            target.append(parts[1].split(' '))
    return source, target

class Vocab:
    def __init__(self,tokens=None,min_freq=1,reserved_tokens=['<pad>','<bos>','<eos>']):
        if tokens is None:
            tokens=[]
        if reserved_tokens is None:
            reserved_tokens=[]
        #按频率统计词元
        counter=count_corpus(tokens)
        self._token_freqs=sorted(counter.items(),key=lambda x:x[1],reverse=True)#返回一个列表，列表中的每个元素是一个元组，元组的第一个元素是词元，第二个元素是词元的频率，按频率从高到低排序
        #未知词元的索引为0
        self.idx_to_token=['<unk>']+reserved_tokens#'<unk>'表示未知词元，位置为0
        self.token_to_idx={token:idx for idx,token in enumerate(self.idx_to_token)}#字典
        for token,freq in self._token_freqs:
            if freq<min_freq:
                    break#按照降序排列，以后所有直接跳过
            if token not in self.token_to_idx:
                    self.idx_to_token.append(token)
                    self.token_to_idx[token]=len(self.idx_to_token)-1
    def __len__(self):
            return len(self.idx_to_token)
    def  __getitem__(self,tokens):
        if not isinstance(tokens,(list,tuple)):
                return self.token_to_idx.get(tokens,0)
        return [self.__getitem__(token) for token in tokens]
    def to_tokens(self,indices):
        if not isinstance(indices,(list,tuple)):
                return self.idx_to_token[indices]
        return [self.idx_to_token[index] for index in indices]
    def token_freqs(self):
        return self._token_freqs

def count_corpus(tokens):
    #将词元列表展平为一个列表
    if len(tokens)==0 or isinstance(tokens[0],list):#为什么？a:因为tokens可能是一个二维列表（每一行的词元列表），需要展平为一维列表以便统计词频。len(tokens)==0用于处理空列表的情况，isinstance(tokens[0],list)用于检查第一个元素是否是列表，以确定是否需要展平。
        tokens=[token for line in tokens for token in line]#二维列表展平为一维列表
    return collections.Counter(tokens)#返回一个特殊的字典，键是词元，值是词元出现的频率


def truncate_pad(line, num_steps, padding_token):
    """截断或填充文本序列"""
    if len(line) > num_steps:
        return line[:num_steps]  # 截断
    return line + [padding_token] * (num_steps - len(line))  # 填充


def build_array_nmt(lines, vocab, num_steps):
    """将机器翻译的文本序列转换成小批量"""
    lines = [vocab[l] for l in lines]
    lines = [l + [vocab['<eos>']] for l in lines]
    array = torch.tensor([truncate_pad(
        l, num_steps, vocab['<pad>']) for l in lines])
    valid_len = (array != vocab['<pad>']).type(torch.int32).sum(1)
    return array, valid_len

def load_array(data_arrays, batch_size, is_train=True):
    """Construct a PyTorch data iterator.

    Defined in :numref:`sec_utils`"""
    dataset = torch.utils.data.TensorDataset(*data_arrays)
    return torch.utils.data.DataLoader(dataset, batch_size, shuffle=is_train)

def load_data_nmt(batch_size, num_steps, total_examples=11000, num_validation=1000):
    """返回翻译数据集的迭代器和词表"""
    text = preprocess_nmt(read_data_nmt())
    source, target = tokenize_nmt(text, total_examples)#这里source的数据结构是一个二维列表，外层列表的每个元素是一句英文的词元列表，
    data_pairs = list(zip(source, target))
    
    # 2. 对这个配对列表进行原地随机打乱
    random.seed(42) # 设置随机种子以保证每次运行的划分结果都一样，便于复现
    random.shuffle(data_pairs)
    
    # 3. 从打乱后的列表中解包，得到新的 source 和 target 列表
    source, target = zip(*data_pairs)
    source, target = list(source), list(target) # 将它们从元组转换回列表

    # --- 后续的划分和处理逻辑保持不变 ---
    # 现在 source 和 target 内部的句子已经是随机顺序的了
    
    train_source = source[:-num_validation]
    train_target = target[:-num_validation]
    valid_source = source[-num_validation:]
    valid_target = target[-num_validation:]
    
    # 基于【训练集】构建词汇表 (这部分不变)
    src_vocab = Vocab(train_source, min_freq=1,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
    tgt_vocab = Vocab(train_target, min_freq=1,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
                          
    # 创建训练迭代器 (这部分不变)
    src_array, src_valid_len = build_array_nmt(train_source, src_vocab, num_steps)
    tgt_array, tgt_valid_len = build_array_nmt(train_target, tgt_vocab, num_steps)
    train_data_arrays = (src_array, src_valid_len, tgt_array, tgt_valid_len)
    train_iter = load_array(train_data_arrays, batch_size, is_train=True)
    
    # 创建验证迭代器 (这部分不变)
    valid_iter = list(zip(valid_source, valid_target))#这里返回的是一个列表，每个元素是一个元组，元组的第一个元素是源句子，第二个元素是目标句子，元组里的句子是字符串形式的，没有经过数值化处理

    return train_iter, src_vocab, tgt_vocab, valid_iter
#返回的是一个迭代器，以及词表