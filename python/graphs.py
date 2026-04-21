import matplotlib.pyplot as plt
import numpy as np

def plot_speedup(serial_times, parallel_times, threads):
    speedup = [s / p for s, p in zip(serial_times, parallel_times)]

    plt.figure()
    plt.plot(threads, speedup, marker='o')
    plt.title("OpenMP Speedup vs Threads")
    plt.xlabel("Threads")
    plt.ylabel("Speedup")
    plt.grid(True)
    plt.show()


def plot_execution_time(threads, parallel_times):
    plt.figure()
    plt.plot(threads, parallel_times, marker='o')
    plt.title("Execution Time vs Threads")
    plt.xlabel("Threads")
    plt.ylabel("Time (s)")
    plt.grid(True)
    plt.show()


def plot_docs_scaling(docs_sizes, times):
    plt.figure()
    plt.plot(docs_sizes, times, marker='o')
    plt.title("Scaling: Dataset Size vs Time")
    plt.xlabel("Number of Documents")
    plt.ylabel("Time (s)")
    plt.grid(True)
    plt.show()