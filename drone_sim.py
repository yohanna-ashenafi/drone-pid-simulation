import numpy as np
import matplotlib.pyplot as plt

# --- 1. PHYSICAL CONSTANTS ---
MASS = 1.0       # Drone mass in kg
GRAVITY = 9.81   # Acceleration due to gravity (m/s^2)
HOVER_THRUST = MASS * GRAVITY # Force needed to hover (9.81 N)

# --- 2. PID CONTROLLER CLASS ---
class PIDController:
    def __init__(self, Kp, Ki, Kd):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, setpoint, current_value, dt):
        error = setpoint - current_value
        
        # Proportional term
        P = self.Kp * error
        
        # Integral term
        self.integral += error * dt
        I = self.Ki * self.integral
        
        # Derivative term
        derivative = (error - self.prev_error) / dt
        D = self.Kd * derivative
        
        self.prev_error = error
        return P + I + D

# --- 3. SIMULATION PARAMETERS ---
dt = 0.01          # Time step (100 Hz simulation)
time_end = 10.0    # Simulate for 10 seconds
time_steps = np.arange(0, time_end, dt)

# Target altitude: 10 meters
target_altitude = 10.0

# Initial drone state
altitude = 0.0
velocity = 0.0

# --- TUNED PID PARAMETERS ---
# Kp: Proportional gain (Responsiveness)
# Ki: Integral gain (Eliminates steady error)
# Kd: Derivative gain (Damps overshooting & oscillations)
pid = PIDController(Kp=20.0, Ki=3.5, Kd=12.0)

# Data arrays for plotting
alt_history = []
thrust_history = []
disturbance_history = []

# --- 4. MAIN SIMULATION LOOP WITH DISTURBANCE ---
for t in time_steps:
    # Introduce a downward wind gust (-15 N) between t = 5.0s and t = 5.5s
    if 5.0 <= t <= 5.5:
        wind_force = -15.0  # Downward force
    else:
        wind_force = 0.0

    # PID Controller calculates thrust response
    pid_output = pid.compute(target_altitude, altitude, dt)
    thrust = HOVER_THRUST + pid_output
    
    # Motor physical thrust limits (0 to 30 Newtons)
    thrust = np.clip(thrust, 0.0, 30.0)
    
    # Net force & acceleration: F_net = Thrust - Gravity + Wind
    accel = (thrust - MASS * GRAVITY + wind_force) / MASS
    
    # Numerical Integration (Euler's Method)
    velocity += accel * dt
    altitude += velocity * dt
    
    # Store history for plots
    alt_history.append(altitude)
    thrust_history.append(thrust)
    disturbance_history.append(wind_force)

# --- 5. PLOT RESULTS ---
plt.figure(figsize=(10, 8))

# Altitude plot
plt.subplot(3, 1, 1)
plt.plot(time_steps, alt_history, label='Actual Altitude', color='b', linewidth=2)
plt.axhline(y=target_altitude, color='r', linestyle='--', label='Target (10m)')
plt.ylabel('Altitude (m)')
plt.title('Optimized PID Autopilot - Flight & Wind Gust Response')
plt.grid(True)
plt.legend()

# Thrust plot
plt.subplot(3, 1, 2)
plt.plot(time_steps, thrust_history, label='Motor Thrust', color='g')
plt.axhline(y=HOVER_THRUST, color='k', linestyle=':', label='Hover Thrust (9.81N)')
plt.ylabel('Thrust (N)')
plt.grid(True)
plt.legend()

# Wind Gust plot
plt.subplot(3, 1, 3)
plt.plot(time_steps, disturbance_history, label='Wind Gust Force', color='m')
plt.xlabel('Time (s)')
plt.ylabel('Force (N)')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()