import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# simulation Parameters 
x_min, x_max = -10, 10
nx = 1000
dx = (x_max - x_min) / nx
x = np.linspace(x_min, x_max, nx)


dt = 0.01
n_steps = 500

# gaussian wavepacket parameters
x0 = -5.0        # initial position
k0 = 5.0         # initial momentum (wave number)
sigma = 0.5      # width

# potential barrier parameters
V0 = 10.0
barrier_x = 0.0
barrier_width = 1.0

# build Potential 
V = np.zeros(nx)
V[(x > barrier_x - barrier_width/2) & (x < barrier_x + barrier_width/2)] = V0

# initial wavefunction
psi = np.exp(-(x - x0)**2 / (2*sigma**2)) * np.exp(1j * k0 * x)
psi = psi / np.sqrt(np.sum(np.abs(psi)**2))

# kinetic operator in momentum space
k = np.fft.fftfreq(nx, d=dx) * 2*np.pi
T = np.exp(-1j * (k**2 / 2) * dt)  # free evolution operator

# precompute potential evolution
V_step = np.exp(-1j * V * dt / 2)

# animation setup 
fig, ax = plt.subplots()
ax.set_xlim(x_min, x_max)
ax.set_ylim(0, 1.2*np.max(np.abs(psi)**2))
line, = ax.plot([], [], lw=2)
barrier_plot = ax.fill_between(x, 0, V/V0*np.max(np.abs(psi)**2), color='red', alpha=0.3)


def init():
    line.set_data([], [])
    return line,

def update(frame):
    global psi
    # split-step Fourier method
    psi = V_step * psi
    psi_k = np.fft.fft(psi)
    psi_k = T * psi_k
    psi = np.fft.ifft(psi_k)
    psi = V_step * psi

    line.set_data(x, np.abs(psi)**2)
    return line,

ani = animation.FuncAnimation(fig, update, frames=n_steps, init_func=init,
                              interval=30, blit=True)

plt.show()
