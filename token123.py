import tiktoken # pip install tiktoken

tokenizer = tiktoken.get_encoding("gpt2")



if __name__ == "__main__":

    text = "hello my name is myeongjin haha."

    tokens = tokenizer.encode(text)

    print("글자수:", len(text), "토큰수", len(tokens))
    print(tokens)
    print(tokenizer.decode(tokens))
    for t in tokens:
        print(f"{t}\t -> {tokenizer.decode([t])}")