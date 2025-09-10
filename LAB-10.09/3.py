import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

frequency = 35
Fs = 200
duration = 1
samples = int(Fs * duration)

delta_T = 1 / Fs
t = np.arange(0, duration, delta_T)
sin_signal = 5 * np.sin(2 * np.pi * frequency * t)

fft_result = np.abs(np.fft.rfft(sin_signal)) / (samples / 2)
frequencies = np.fft.rfftfreq(samples, delta_T)

fig1, ax1 = plt.subplots(2, 1)
ax1[0].plot(t, sin_signal)
ax1[0].set_title("Синусоида во времени")
ax1[0].set_xlabel("Время (с)")
ax1[0].set_ylabel("Амплитуда")
ax1[0].grid(True)

ax1[1].plot(frequencies, fft_result)
ax1[1].set_title("Спектр синусоиды")
ax1[1].set_xlabel("Частота (Гц)")
ax1[1].set_ylabel("Амплитуда")
ax1[1].grid(True)

fig1.suptitle("Генерация синусоидального сигнала")

df_time = pd.DataFrame({"t": t, "sin_signal": sin_signal})
df_freq = pd.DataFrame({"frequencies": frequencies, "fft_result": fft_result})
df_1 = pd.concat([df_time, df_freq], axis=1)
df_1.to_csv("sin.csv")

df_2 = pd.read_csv("sin.csv", index_col=0)

fig2, ax2 = plt.subplots(2, 1)
ax2[0].plot(df_2["t"], df_2["sin_signal"])
ax2[0].set_title("Синусоида из CSV")
ax2[0].set_xlabel("Время (с)")
ax2[0].set_ylabel("Амплитуда")
ax2[0].grid(True)

ax2[1].plot(df_2["frequencies"], df_2["fft_result"])
ax2[1].set_title("Спектр из CSV")
ax2[1].set_xlabel("Частота (Гц)")
ax2[1].set_ylabel("Амплитуда")
ax2[1].grid(True)

fig2.suptitle("Графики по данным из CSV")

plt.show()
