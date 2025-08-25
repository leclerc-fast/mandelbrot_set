import numpy as np
import multiprocessing as mp
import matplotlib.pyplot as plt


def mandelbrot(c, max_iter):
    z = 0
    for i in range(max_iter):
        z = z * z + c
        if abs(z) > 2:
            return i
    return max_iter


def compute_row(y, width, height, x_min, x_max, y_min, y_max, max_iter):
    row = []
    for x in range(width):
        real = x_min + (x / width) * (x_max - x_min)
        imag = y_min + (y / height) * (y_max - y_min)
        row.append(mandelbrot(complex(real, imag), max_iter))
    return row


def generate_mandelbrot(width, height, x_min, x_max, y_min, y_max, max_iter):
    pool = mp.Pool(mp.cpu_count())
    results = pool.starmap(
        compute_row,
        [(y, width, height, x_min, x_max, y_min, y_max, max_iter) for y in range(height)]
    )
    pool.close()
    pool.join()
    return np.array(results)


if __name__ == "__main__":
    width, height = 1000, 1000
    x_min, x_max = -2.0, 1.0
    y_min, y_max = -1.5, 1.5
    max_iter = 1000

    mandelbrot_set = generate_mandelbrot(width, height, x_min, x_max, y_min, y_max, max_iter)
    print("Mandelbrot set calculated!")
    plt.imshow(mandelbrot_set, cmap="inferno", extent=[-2.0, 1.0, -1.5, 1.5])
    plt.colorbar()
    plt.title("Mandelbrot Set")
    plt.show()