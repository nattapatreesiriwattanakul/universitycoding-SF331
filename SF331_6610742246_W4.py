#6610742246 ณัฐพัชร์ รีศิริวัฒนกุล
# WEEK 4

import os, cv2, time
import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np

def read_image(image_path):
    image = cv2.imread(image_path)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

def shiftbits_int(img, shift):
    if shift == 0:
        return img
    return np.roll(img, shift, axis=1)

# worker
def worker(wid, template_size, start_index, shm_in_name, shm_out_name, in_shape, out_shape, event_in, event_out, init_path):
    # attach shm
    shm_in = shared_memory.SharedMemory(name=shm_in_name)
    shm_out = shared_memory.SharedMemory(name=shm_out_name)
    arr_in = np.ndarray(in_shape, dtype=np.uint8, buffer=shm_in.buf)
    arr_out = np.ndarray(out_shape, dtype=np.float32, buffer=shm_out.buf)

    bitcount_lookup = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
    packed_template2 = np.ndarray(shape=(template_size, 6400,), dtype=np.uint8)
    total_template = 0

    # load templates
    for f in range(start_index, 60):
        for i in range(30):
            template = read_image(os.path.join(init_path, 'data',
                    f'CASIA-IrisV2/device2/00{str(f).zfill(2)}_template/00{str(f).zfill(2)}_0{str(i).zfill(2)}.bmp'))[:, :, 0]
            packed_template2[total_template, :] = np.packbits(template.flatten())
            total_template += 1
            if total_template == template_size:
                break
        if total_template == template_size:
            break

    print(f"[Worker {wid}] load {total_template} templates..")

    while True:
        event_in.wait()
        event_in.clear()

        template = arr_in.copy()
        ts = time.time_ns()
        hd_all = []
        for k in range(template_size):
            hd = []
            for i in range(template.shape[0]):  
                packed_template = template[i,:]
                C = np.bitwise_xor(packed_template, packed_template2[k,:])
                HD = np.sum(bitcount_lookup[C]) / 51200.0
                hd.append(HD)
            hd_all.append(hd)
        te = (time.time_ns() - ts) / 1_000_000
        print(f"[Worker {wid}] Execution time {te:.2f} ms")

        arr_out[:] = np.asarray(hd_all, dtype=np.float32).flatten()[:arr_out.size]
        event_out.set()

# server
def start_server():
    num_workers = 2
    init_path = '/home/surasak'

    in_shape = (17, 6400)
    out_shape = (100, 20)  # ตoutput

    shm_in = shared_memory.SharedMemory(create=True, size=np.zeros(in_shape, dtype=np.uint8).nbytes)
    shm_out = shared_memory.SharedMemory(create=True, size=np.zeros(out_shape, dtype=np.float32).nbytes)
    arr_in = np.ndarray(in_shape, dtype=np.uint8, buffer=shm_in.buf)
    arr_out = np.ndarray(out_shape, dtype=np.float32, buffer=shm_out.buf)

    event_in = mp.Event()
    event_out = mp.Event()

    for i in range(num_workers):
        mp.Process(target=worker,
                   args=(i, int(1200/num_workers), i*int(60/num_workers),
                         shm_in.name, shm_out.name, in_shape, out_shape,
                         event_in, event_out, init_path),
                   daemon=True).start()

    #client
    print("[Server] Writing input to shm...")
    arr_in[:] = np.random.randint(0, 255, in_shape, dtype=np.uint8)
    event_in.set()

    event_out.wait()
    result = arr_out.copy()
    print("[Server] Got result:", result.shape)

    shm_in.close(); shm_in.unlink()
    shm_out.close(); shm_out.unlink()

if __name__ == "__main__":
    start_server()