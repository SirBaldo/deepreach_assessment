import math
import torch
from dynamics.dynamics import Dynamics

class PlanarRobot(Dynamics):
    def __init__(self, goalR: float, set_mode: str):
        """
        goalR: raggio disco (0.5 per obstacle/avoid, 0.25 per goal/reach)
        set_mode: "avoid" oppure "reach"
        """
        self.goalR = goalR
        super().__init__(
            loss_type='brt_hjivi',      # BRT con HJI-VI
            set_mode=set_mode,          # "avoid" o "reach"
            state_dim=3,                # (px, py, z_dummy)
            input_dim=4,                # (t, px, py, z_dummy)
            control_dim=1,              # u = theta
            disturbance_dim=0,
            state_mean=[0.0, 0.0, 0.0],
            state_var=[1.0, 1.0, 1.0],
            value_mean=0.25,
            value_var=0.5,
            value_normto=0.02,
            deepreach_model="exact",
        )

    def state_test_range(self):
        return [
            [-2.0, 2.0],   # px
            [-2.0, 2.0],   # py
            [0.0, 0.0],    # z_dummy fissato a 0 (una sola slice)
        ]

    def equivalent_wrapped_state(self, state):
        return torch.clone(state)

    # \dot px = cos(theta), \dot py = sin(theta), \dot z_dummy = 0
    def dsdt(self, state, control, disturbance):
        theta = control[..., 0]
        ds = torch.zeros_like(state)
        ds[..., 0] = torch.cos(theta)
        ds[..., 1] = torch.sin(theta)
        ds[..., 2] = 0.0
        return ds

    # signed distance dal disco al centro
    def boundary_fn(self, state):
        px, py = state[..., 0], state[..., 1]
        return torch.sqrt(px**2 + py**2) - self.goalR

    # H(x, ∇V) = max_theta ∇V·f = ||∇V_xy||
    def hamiltonian(self, state, dvds):
        return torch.sqrt(dvds[..., 0]**2 + dvds[..., 1]**2)

    # opzionale: controllo ottimo (utile per debug)
    def optimal_control(self, state, dvds):
        theta_star = torch.atan2(dvds[..., 1], dvds[..., 0])
        theta_star = (theta_star + math.pi) % (2*math.pi) - math.pi
        return theta_star[..., None]

    def optimal_disturbance(self, state, dvds):
        return 0

    # (usato in alcune pipeline opzionali)
    def sample_target_state(self, num_samples):
        r = self.goalR * torch.sqrt(torch.rand(num_samples, device=self.state_mean.device))
        ang = 2*math.pi * torch.rand(num_samples, device=self.state_mean.device)
        px = r * torch.cos(ang); py = r * torch.sin(ang); z = torch.zeros_like(px)
        return torch.stack([px, py, z], dim=-1)

    def cost_fn(self, state_traj):
        return torch.min(self.boundary_fn(state_traj), dim=-1).values

    def plot_config(self):
        return {
            'state_slices': [0.0, 0.0, 0.0],
            'state_labels': ['px', 'py', 'z'],
            'x_axis_idx': 0,
            'y_axis_idx': 1,
            'z_axis_idx': 2,
        }