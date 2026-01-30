import torch
from torch.utils.data import Dataset, DataLoader

import token123 # tokenizer.py에서 정의한 tokenizer 사용

class MyDataset(Dataset):
    def __init__(self, txt, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # token_ids = tokenizer.encode("<|endoftext|>" + txt, allowed_special={"<|endoftext|>"})
        token_ids = token123.tokenizer.encode(txt)

        print("# of tokens in txt:", len(token_ids))

        #그니까 이게 머냐면 input chunk 는 abc 고 target chunk 는 bcd
        #and input chunk is 234 and target chunk is 345
        #input chunk is what model sees and 
        #target chunk is what model should prdict. so we train model
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

# with open("cleaned_한글문서.txt", 'r', encoding='utf-8-sig') as file: # 선택: -sig를 붙여서 BOM 제거
with open("cleaned_02 Harry Potter and the Chamber of Secrets.txt", 'r', encoding='utf-8-sig') as file: # 선택: -sig를 붙여서 BOM 제거
    txt = file.read()



txt = txt[:5000]  # 데이터 크기 제한 (선택 사항)


dataset = MyDataset(txt, max_length = 32, stride = 4)





train_loader = DataLoader(dataset, batch_size=128, shuffle=True, drop_last=True)

# 주의: 여기서는 코드를 단순화하기 위해 test, valid는 생략하고 train_loader만 만들었습니다.
#      관련된 ML 이론이 궁금하신 분들은 train vs test vs validation 등으로 검색해보세요.