# 6610742246 ณัฐพัชร์ รีศิริวัฒนกุล
import time
import numpy as np
def fast_xor_sum(A, B):
   start = time.perf_counter()  # เริ่มจับเวลา
   # XOR matrix แล้วบวกAll element
   result = np.sum(A ^ B)
   end = time.perf_counter()  # จบจับเวลา
   elapsed_time = (end - start) * 1e6  # แปลงเป็น microseconds
   return result, elapsed_time
# ตัวอย่าง input ของ 3x3
A = np.array([[1,0,1],
             [0,1,0],
             [1,1,0]], dtype=np.uint8)
B = np.array([[0,0,1],
             [0,1,0],
             [1,0,0]], dtype=np.uint8)
# run
value, used_time = fast_xor_sum(A, B)
print("Sum after XOR =", value)
print(f"Time used = {used_time:.2f} microsecond")

#คำอธิบาย : สร้างฟังก์ชันและยกตัวอย่าง 3x3 มาทั้ง AและB โดยเป้าหมายเพื่อหาค่าsum และเวลาที่ทำในแต่ละครั้ง ใช้หน่วยMicroSecond 