# WPJ-Cosmic Discovery and their techniques
# Graviational Waves in Microhertz region capture methods simulation
# Author : Douglas Zhi Hao, Tan
# Last modified : 08.01.2026

import pandas as pd
import rebound 
import reboundx 
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import G,pi
from scipy.signal import get_window
from numpy.fft import fft, ifft

SEC_PER_YEAR = 365.25 * 24.0 * 3600.0  
AU_TO_M = 1.495978707e11        # years
YR_TO_S = 365.25 * 24 * 3600    # seconds

# read the file with diameters
df = pd.read_csv("asteroid_list.csv")  # 20 asteroids
df = df.sample(20, random_state=54)

GM_sun = 1.32712440018e11  # km^3 / s^2
Msun = 1.98847e30

def GM_to_msun(GM):
    return GM / GM_sun

sim = rebound.Simulation()

sim.units = ('AU', 'yr', 'Msun')

sim.integrator = "ias15" # higher precision
#sim.dt = 0.005
rebx = reboundx.Extras(sim)

sim.add("Sun")
sim.add("Jupiter")

asteroid_mass = []
for index, row in df.iterrows():
    diameter = row["diameter"]
    a = row["a"]    # semi-major axis
    e = row["e"]    # eccentricity
    inc = row["i"]  # inclination
    Omega = row["om"] # longitude of ascending node
    omega = row["w"]    # arguement of perihelion 
    M = row["ma"]    # mean anomaly

    # mass from diameter and density
    density = 3.0e3 # kg/cm³
    r = (diameter * 1000/2.0)
    v = (4.0/3.0) * pi * (r**3)
    m = density * v
    m = m/Msun

    M = np.deg2rad(M)

    asteroid_mass.append(m) # save mass of asteroid into list

    sim.add(
        m=0, # disable inter-asteroid forces
        a=a,
        e=e,
        M=M,    # this is angle of initial simulation
    )

n_asteroids = len(df)

# Include test point mass
# Place them in the kirkwood gap 3:1 - TRUE ANOMALY in play
sim.add(a=2.5, f=(5 * np.pi)/6, m=0.0, hash="p1")
sim.add(a=2.5, f=(3 * np.pi)/6, m=0.0, hash="p2")

p1 = sim.particles["p1"] 
p2 = sim.particles["p2"]

sim.move_to_com()

print("Added objects:")
print(df[["full_name", "diameter"]])

# Calculate tidal acceleration of each point mass with each asteroid
def get_deltaT(sim, probe):
    #n_asteroids = len(df.index) 

    # individual components for force
    ax, ay, az = 0.0, 0.0, 0.0

    start_idx = 2 # Skip Sun and Jupiter
    end_idx = 2 + n_asteroids

    # take asteroids from
    asteroids = sim.particles[start_idx : end_idx]

    for i, asteroid in enumerate(asteroids):
        # 3 displacement vector components (between each asteroids to the specific point mass)
        dx = asteroid.x - probe.x
        dy = asteroid.y - probe.y
        dz = asteroid.z - probe.z

        # pythagoeran theorem : square of the straight line distance
        r2 = dx*dx + dy*dy + dz*dz
        
        # Avoid sqrt if r2 is tiny , possible collision
        if r2 < 1e-6: continue 
        
        # actual magnitude
        r = np.sqrt(r2)
        
        # Formula : delta_tidal_accel = (G*M*L) / (r^3) 
        factor = sim.G * asteroid_mass[i] / (r*r*r)
        
        ax += factor * dx
        ay += factor * dy
        az += factor * dz
        
    return np.array([ax, ay, az])


times = np.linspace(0, 10, 500000) # 100 years , 500k samples
tidal_values = []   
separation_points = []

# this should be a measurement of tidal acceleration t every single asteroid in the belt
for t in times :
    sim.integrate(t)
    acc1 = get_deltaT(sim, p1)
    acc2 = get_deltaT(sim, p2)

    diff_vec = acc1 - acc2

    tidal_mag = np.linalg.norm(diff_vec) # Length of vector
    tidal_values.append(tidal_mag)
    
    # displacement between the points
    dx = p1.x - p2.x
    dy = p1.y - p2.y
    dz = p1.z - p2.z
    
    dist = np.sqrt(dx*dx + dy*dy + dz*dz)
    separation_points.append(dist)

plt.figure(figsize=(10, 6))
plt.plot(times, tidal_values, color='purple')
plt.title("Tidal Acceleration Difference due only to Asteroid Belt")
plt.xlabel("Time (years)")
plt.ylabel("Differential Acceleration (AU / yr^2)")
plt.grid(True, alpha=0.3)

fig = rebound.OrbitPlot(sim, orbit_style="trail", unitlabel ='[AU]')

plt.figure(figsize=(10, 6))
plt.plot(times, separation_points, color='green')
plt.title("Separation Distance Between Probes")
plt.xlabel("Time (years)")
plt.ylabel("Distance (AU)")
plt.grid(True, alpha=0.3)

# FFT w/o window
#Tidal_F = fft(tidal_values)
#f_sam = 500000
##N = len(Tidal_F)
#n = np.arange(N)
#T = N/f_sam #sampling period
#freq = n/T

#plt.figure(figsize=(10, 6))

#plt.semilogx(freq, np.abs(Tidal_F))
#plt.xlabel('Freq (Hz)')
#plt.ylabel('FFT Absolute Amplitude ')
#plt.xlim(1e-9,1e-5)
#plt.ylim(1e-20,1e-10)

#remove offset, done before ASD
tidal_ac = np.array(tidal_values) - np.mean(tidal_values) 

def get_ASD(window_func,times,tidal_ac):
    window = get_window(window_func, len(tidal_ac))
    tidal_windowed = tidal_ac * window

    #fft with windowed
    fft_vals = np.fft.rfft(tidal_windowed)
    freqs = np.fft.rfftfreq(len(tidal_windowed), d=(times[1]-times[0])*SEC_PER_YEAR) # dt -> s

    # power spectrum density
    Fs = 1.0 / ((times[1]-times[0])*SEC_PER_YEAR) # Sampling rate in Hz
    #N = len(tidal_windowed)
    S_xx = (2.0 * np.abs(fft_vals)**2) / (Fs * np.sum(window**2)) # energy/ (bandwidth * windowloss)

    #amplituzde soectrum density
    return freqs, np.sqrt(S_xx) * (AU_TO_M/YR_TO_S**2) # conversion back SI


#get window
#window = get_window('blackmanharris', len(tidal_ac))
#window = get_window('tukey', len(tidal_ac)) # using tukey window, but should instead be using formula given by professor

#tidal_windowed = tidal_ac * window

#fft with windowed
#fft_vals = np.fft.rfft(tidal_windowed)
#freqs = np.fft.rfftfreq(len(tidal_windowed), d=(times[1]-times[0])*SEC_PER_YEAR) # dt -> s

# power spectrum density
#Fs = 1.0 / ((times[1]-times[0])*SEC_PER_YEAR) # Sampling rate in Hz
#N = len(tidal_windowed)
#S_xx = (2.0 * np.abs(fft_vals)**2) / (Fs * np.sum(window**2)) # energy/ (bandwidth * windowloss)

#amplituzde soectrum density
#ASD = np.sqrt(S_xx)

#get ASD from window 
freqs_tukey, ASD_tukey = get_ASD('tukey', times, tidal_ac)
freqs_blackman, ASD_blackman = get_ASD('blackmanharris', times, tidal_ac)

# Plot standard windowed functions of ASD in SI
plt.figure(figsize=(10, 6))
plt.loglog(freqs_tukey, ASD_tukey, label='Tidal Acceleration Noise (Tukey window)', color='navy')
plt.loglog(freqs_blackman, ASD_blackman, label='Tidal Acceleration Noise (Blackman-Harris window)', color='brown')
plt.title("Amplitude Spectral Density (Strain)")
plt.xlabel("Frequency (Hz)")
plt.ylabel(r"Acceleration Noise [$\text{m}/\text{s}^2 / \sqrt{\text{Hz}}$]")    #conversion to si units
plt.xlim(1e-8, 1e-4)    # Zoom in at around microhertz
plt.grid(True, which="both", alpha=0.4)
plt.legend()


plt.figure(figsize=(10, 6))
plt.loglog(freqs_blackman, ASD_blackman, label='Tidal Acceleration Noise (ASD)', color='navy')
plt.title("Amplitude Spectral Density (Strain) with Blackman-Harris Window")
plt.xlabel("Frequency (Hz)")
plt.ylabel(r"Acceleration Noise [$\text{m}/\text{s}^2 / \sqrt{\text{Hz}}$]")    #conversion to si units
plt.xlim(1e-8, 1e-4)    # Zoom in at around microhertz
plt.grid(True, which="both", alpha=0.4)
plt.legend()



plt.show()
