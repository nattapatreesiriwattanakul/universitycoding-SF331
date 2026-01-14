# 6610742246 ณัฐพัชร์ รีศิริวัฒนกุล
import numpy as np
import time
N = 10000   # จำนวนกระสุน
T = 1000    # จำนวนรอบอัพเดท

# AoS: Array of Structures
class Bullet:
   def __init__(self, x, y, z, vx, vy, vz):
       self.x = x
       self.y = y
       self.z = z
       self.vx = vx
       self.vy = vy
       self.vz = vz

bullets_aos = [Bullet(*np.random.rand(6)) for _ in range(N)]
start = time.time()
for _ in range(T):
   for b in bullets_aos:
       b.x += b.vx
       b.y += b.vy
       b.z += b.vz
end = time.time()
print(f"AoS time: {end - start:.5f} seconds")


# SoA: Structure of Arrays

x = np.random.rand(N)
y = np.random.rand(N)
z = np.random.rand(N)
vx = np.random.rand(N)
vy = np.random.rand(N)
vz = np.random.rand(N)
start = time.time()
for _ in range(T):
   x += vx
   y += vy
   z += vz
end = time.time()
print(f"SoA time: {end - start:.5f} seconds")