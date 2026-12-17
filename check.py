import torch
# FOR CONVENIENCE 

# TO CHECK WHETHER PYTORCH IS UTILISING YOUR GPU OR NOT
print("CUDA available:", torch.cuda.is_available())
print("Device name:", torch.cuda.get_device_name(0))
