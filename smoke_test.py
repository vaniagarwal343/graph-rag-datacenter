from llama_cpp import Llama

llm = Llama(
    model_path="./models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    n_gpu_layers=-1, 
    n_ctx=2048,     
    verbose=True,      
)

out = llm("Say hi in one word.", max_tokens=16)
print(out["choices"][0]["text"])