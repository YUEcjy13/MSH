import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
base=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',torch_dtype=torch.bfloat16,local_files_only=True)
m=PeftModel.from_pretrained(base,f'{MSH}/project/msh/runs/b2/warmstart_adapter_3seed',local_files_only=True)
m=m.merge_and_unload(); out=f'{MSH}/model/Qwen3-4B-theta0-merged'; m.save_pretrained(out)
AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',local_files_only=True).save_pretrained(out)
print('saved',out)
