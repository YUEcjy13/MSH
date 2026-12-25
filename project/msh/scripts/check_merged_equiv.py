import torch, json
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
MSH='/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH'
tok=AutoTokenizer.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',local_files_only=True)
ids=tok('def login(email, password):\n    return apis.simple.login(email=email, password=password)\n'*20,return_tensors='pt').input_ids.cuda()
a=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-Instruct-2507',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
a=PeftModel.from_pretrained(a,f'{MSH}/project/msh/runs/b2/warmstart_adapter_3seed',is_trainable=False,local_files_only=True).merge_and_unload(); a.eval()
with torch.no_grad(): la=a(input_ids=ids,logits_to_keep=64).logits.float()
del a; torch.cuda.empty_cache()
b=AutoModelForCausalLM.from_pretrained(f'{MSH}/model/Qwen3-4B-theta0-merged',torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True); b.eval()
with torch.no_grad(): lb=b(input_ids=ids,logits_to_keep=64).logits.float()
d=(la-lb).abs()
print(json.dumps({'max_abs':float(d.max()),'mean_abs':float(d.mean()),'same_argmax':float((la.argmax(-1)==lb.argmax(-1)).float().mean())}))
