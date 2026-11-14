import torch.multiprocessing as mp
import time

def worker(shared):
    time.sleep(1)
    shared.value = 3.14
    print('worker set', shared.value)

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    v = mp.Value('d', 0.0)
    p = mp.Process(target=worker, args=(v,))
    p.start()
    p.join(timeout=5)
    print('main got', v.value)
