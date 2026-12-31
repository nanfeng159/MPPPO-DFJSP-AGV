import numpy as np

def generate_colored_noise(N, beta):
    # Step 2-3: Calculate frequencies and initialize components
    L = N // 2
    freqs = np.arange(1, L + 1) / N  # frequencies from 1/N to L/N

    # Step 4-5: Calculate scales based on beta
    s = freqs ** (-beta / 2)
    if L % 2 == 0:
        s_L = s[-1]  # if L is even, sL is sL-1
    else:
        s_L = s[-1] / 2  # if L is odd, apply sqrt(2) scaling

    # Step 6-7: Generate frequency spectrum and standard deviation
    w = np.append(s, s_L) if L % 2 == 0 else np.append(s[:-1], s_L)
    # sigma = np.sqrt(2 / N * np.sum(w ** 2))
    sigma = 2 / N * np.sqrt(np.sum(w ** 2))

    # Step 8-9: Generate real and imaginary parts from Gaussian distribution
    alpha = np.random.normal(0, w)
    beta = np.random.normal(0, w)

    # Step 10-13: Special handling for 0 frequency and Nyquist frequency if N is even
    alpha_0 = np.random.normal(0, s[0] * np.sqrt(2))
    beta_0 = 0
    alpha_L = np.random.normal(0, s_L * np.sqrt(2)) if L % 2 != 0 else np.random.normal(0, s_L)
    beta_L = 0 if L % 2 != 0 else 1

    # Step 14: Combine real and imaginary parts to form complex spectrum
    gamma = np.zeros(N, dtype=complex)
    gamma[1:L] = alpha[1:L] + 1j * beta[1:L]
    gamma[L] = alpha_L + 1j * beta_L
    gamma[0] = alpha_0 + 1j * beta_0

    # Step 15: Apply inverse Fourier transform and normalize
    noise = np.fft.ifft(gamma).real
    noise = noise / sigma

    return noise

# # Example usage
# N = 10  # Length of the noise sequence
# beta = 0.5  # Parameter for colored noise (e.g., 1 for pink noise)
# noise = generate_colored_noise(N, beta)
#
# # Plot the generated noise (optional)
# import matplotlib.pyplot as plt
# plt.plot(noise)
# plt.title(f"Generated Colored Noise with beta={beta}")
# plt.xlabel("Sample")
# plt.ylabel("Amplitude")
# plt.show()
