from huggingface_hub import hf_hub_download
 
 # Correctly set repo_id and repo_type
repo_id = "pyronear/pyro-sdis"
filename = "data.yaml"
 
 # Download data.yaml to the current directory
yaml_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir="../../data/pyro-sdis")
print(f"data.yaml downloaded to: {yaml_path}")
