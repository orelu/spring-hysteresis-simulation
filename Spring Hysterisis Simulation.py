import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, Circle

class VerticalSpringMassSystem:
    def __init__(self, m=0.03, k=6, c=0.1, F_amp=1.0, l=0.55, x=0.5, 
                 iny=0.2, inyv=0):
        # System parameters
        self.m = m
        self.k = k
        self.c = c
        self.F_amp = F_amp
        self.l = l
        self.x = x

        # Simulation parameters
        self.t_span = 25.0
        self.n_points = 500
        self.t = np.linspace(0, self.t_span, self.n_points)
        self.dt = self.t[1] - self.t[0]

        # Initial conditions
        self.y = iny
        self.v = inyv
        self.y_history = []
        self.f_history = []

        # Create main figure with subplots
        self.fig = plt.figure(figsize=(14, 8))
        gs = self.fig.add_gridspec(3, 3)
        
        # Animation subplot
        self.ax = self.fig.add_subplot(gs[:, 0], aspect='equal')
        self._setup_animation_axes()
        
        # Table subplot
        self.table_ax = self.fig.add_subplot(gs[0, 1:])
        self._setup_table()
        
        # Time series plots
        self.ts_ax1 = self.fig.add_subplot(gs[1, 1:])
        self.ts_ax2 = self.fig.add_subplot(gs[2, 1:])
        self._setup_time_series()

        # Initialize visualization elements
        self.spring_left, self.spring_right = self._create_springs()
        self.mass = self._create_mass()
        self.ts_line1, self.ts_line2 = self._create_time_series_lines()

    def _setup_animation_axes(self):
        #Configure animation subplot limits and labels
        self.ax.set_xlim(-self.x-0.1, self.x+0.1)
        self.ax.set_ylim(-1, 1)
        self.ax.set_title("Spring-Mass System")
        self.ax.grid(True)

    def _setup_table(self):
        #Initialize parameter table
        self.table_ax.axis('off')
        self.table = self.table_ax.table(
            cellText=[
                ["Mass", f"{self.m} kg"],
                ["Spring Constant", f"{self.k} N/m"],
                ["Damping", f"{self.c} Ns/m"],
                ["Applied Force", "0.00 N"]
            ],
            loc='center',
            cellLoc='left',
            colWidths=[0.4, 0.6]
        )
        self.force_cell = self.table.get_celld()[(3, 1)]

    def _setup_time_series(self):
        #Configure time series plot axes
        # Vertical displacement plot
        self.ts_ax1.set_title("Vertical Displacement")
        self.ts_ax1.set_xlim(0, self.t_span)
        self.ts_ax1.set_ylim(-0.5, 0.5)
        
        # Applied force plot
        self.ts_ax2.set_title("Applied Force")
        self.ts_ax2.set_xlim(0, self.t_span)
        self.ts_ax2.set_ylim(-self.F_amp*1.2, self.F_amp*1.2)

    def _create_springs(self):
        #Create spring lines and walls
        self.ax.add_patch(Rectangle((-self.x-0.1, -0.05), 0.1, 0.1, color='gray'))
        self.ax.add_patch(Rectangle((self.x, -0.05), 0.1, 0.1, color='gray'))
        spring_left, = self.ax.plot([], [], 'b-', lw=2)
        spring_right, = self.ax.plot([], [], 'b-', lw=2)
        return spring_left, spring_right

    def _create_mass(self):
        #Create mass object
        mass = Circle((0, 0), 0.05, color='red')
        self.ax.add_patch(mass)
        return mass

    def _create_time_series_lines(self):
        #Initialize time series plot lines
        line1, = self.ts_ax1.plot([], [], 'b-')
        line2, = self.ts_ax2.plot([], [], 'r-')
        return line1, line2

    def compute_acceleration(self, F_applied):
        #Calculate vertical acceleration
        current_length = np.sqrt(self.x**2 + self.y**2)
        F_spring = -2 * self.k * self.y * (1 - self.l/current_length)
        F_damping = -self.c * self.v
        return (F_applied + F_spring + F_damping) / self.m

    def simulate(self):
        #Run simulation using Euler's method
        for t in self.t:
            self.y_history.append(self.y)
            F_applied = -self.F_amp * (t/self.t_span)
            if F_applied < -0.25:
                F_applied = -0.25 + (-0.25-F_applied)
            self.f_history.append(F_applied)
            
            a = self.compute_acceleration(F_applied)
            self.v += a * self.dt
            self.y += self.v * self.dt

    def update(self, frame):
        #Update animation frame
        y = self.y_history[frame]
        f = self.f_history[frame]
        
        # Update springs and mass
        self.spring_left.set_data([-self.x, 0], [0, y])
        self.spring_right.set_data([self.x, 0], [0, y])
        self.mass.center = (0, y)
        
        # Update time series plots
        self.ts_line1.set_data(self.t[:frame+1], self.y_history[:frame+1])
        self.ts_line2.set_data(self.t[:frame+1], self.f_history[:frame+1])
        
        # Update force value in table
        self.force_cell.get_text().set_text(f"{f:.2f} N")
        
        return (self.spring_left, self.spring_right, self.mass,
                self.ts_line1, self.ts_line2, self.table)

    def run_animation(self):
        #Run complete simulation and animation
        self.simulate()
        ani = FuncAnimation(self.fig, self.update, frames=len(self.t),
                            interval=20, blit=False, repeat=True)
        plt.show()

# User input handling with defaults
try:
    m = float(input("Mass (kg) [0.03]: ") or 0.03)
    k = float(input("Spring Constant (N/m) [6]: ") or 6)
    c = float(input("Damping (Ns/m) [0.1]: ") or 0.1)
    l = float(input("Natural Length (m) [0.55]: ") or 0.55)
    x = float(input("Spring Distance (m) [0.5]: ") or 0.5)
    F_amp = float(input("Force Amplitude (N) [1.0]: ") or 1.0)
    iny = float(input("Initial Position (m) [0.2]: ") or 0.2)
except ValueError:
    print("Invalid input, using defaults")
    m, k, c = 0.03, 6, 0.1
    l, x, F_amp, iny = 0.55, 0.5, 1.0, 0.2

system = VerticalSpringMassSystem(m=m, k=k, c=c, F_amp=F_amp, 
                                 l=l, x=x, iny=iny)
system.run_animation()