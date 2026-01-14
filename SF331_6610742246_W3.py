# 6610742246 ณัฐพัชร์ รีศิริวัฒนกุล

import numpy as np
import os
import cv2
from multiprocessing.connection import Client

def read_image(image_path):
    """Read an image from the specified path and return the grayscale channel."""
    image = cv2.imread(image_path)
    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return gray_image

def shiftbits_int(template, shift):
    """Shift bits of the template left or right, padding with zeros."""
    if shift == 0:
        return template
    elif shift > 0:
        return np.pad(template[:, :-shift], ((0,0), (shift,0)), mode='constant', constant_values=0)
    else:
        shift = abs(shift)
        return np.pad(template[:, shift:], ((0,0), (0,shift)), mode='constant', constant_values=0)

def send_task(input_template , address=('localhost', 6000), authkey=b'sabig'):
    conn = Client(address, authkey=authkey)
    #print("[Client] Sending array...")
    conn.send(input_template)
    result = conn.recv()
    conn.close()

    return result

if __name__ == "__main__":
    init_path = '/home/surasak'  # ปรับ path นี้ให้ตรงกับเครื่องคุณหากจำเป็น
    packed_shifted_template1 = []

    # เตรียม templates ทั้งหมด (60 identities * 20 images each)
    for f2 in range(60):
        for i2 in range(20):
            template_path = os.path.join(
                init_path, 'data',
                f'CASIA-IrisV2/device2/00{str(f2).zfill(2)}_template',
                f'00{str(f2).zfill(2)}_0{str(i2).zfill(2)}.bmp'
            )

            template = read_image(template_path)[:, :, 0]  # Extract grayscale
            packed_shifted_template = []

            # สร้าง 17 versions จากการ shift -8 ถึง 8
            for shift in range(-8, 9):
                shifted_template = shiftbits_int(template, shift)
                packed = np.packbits(shifted_template.flatten())
                packed_shifted_template.append(packed)

            packed_shifted_template1.append(packed_shifted_template)

    # แปลงเป็น NumPy array: [จำนวนเทมเพลต, 17, 6400]
    packed_shifted_template1 = np.asarray(packed_shifted_template1)

    # ตัวอย่างการส่ง template ใด template หนึ่งไปยัง Server
    # ตัวอย่างนี้ส่ง template ที่ index k (เช่น k=0)
    k = 0
    template1 = packed_shifted_template1[k,:,:]

    # ส่ง template ไปยัง server และรับผลลัพธ์
    result = send_task(template1)

    # แสดงผลลัพธ์บางส่วน
    print(f"Received result from server (length={len(result)}):")
    for idx, hd_array in result:
        print(f"Worker {idx} output shape: {hd_array.shape}")
