import main
import torch
import gc

while True:
    main.main()
    gc.collect()  # Python-Garbage-Collector manuell triggern
    torch.cuda.empty_cache()
