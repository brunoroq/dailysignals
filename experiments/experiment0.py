import numpy as np


def n_vector(n_samples):
    return np.arange(n_samples)


def t_vector(n_samples, fs):
    n = n_vector(n_samples)
    return n / fs


def cosine(amplitude, frequency, fs, n_samples, phase=0.0):
    t = t_vector(n_samples, fs)
    return amplitude * np.cos(2 * np.pi * frequency * t + phase)


def sine(amplitude, frequency, fs, n_samples, phase=0.0):
    t = t_vector(n_samples, fs)
    return amplitude * np.sin(2 * np.pi * frequency * t + phase)


def cmplx_exp(amplitude, w0, n_samples):
    n = np.arange(n_samples)
    return amplitude * np.exp(1j * w0 * n)


def unit_step(n0, n_samples):
    n = np.arange(n_samples)
    return (n >= n0).astype(float)
