from scipy.stats import Uniform, gaussian_kde, wasserstein_distance
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import gymnasium as gym
from include.misc import simulate_tracks, eval_sim, draw_detector, calculate_angles_theta
from gymnasium import spaces
import numpy as np
from permetrics.regression import RegressionMetric
from include.reward import reward_calculator as RC



class banditOptimizer():
    '''
    Bandit optimizer is a simple Continuous multi armed bandit sub-environment designed to dynamically optimize
    the resolution parameters of the detector.
    
    It employs a "sliding window" approach by keeping only the WINDOW_SIZE last reward and parameters to have a distribution
    of resolution and rewards, as the iterative costructive process of the RL agent improves so do the rewards shifting the distribution
    to the optimal one
    '''
    
    def __init__(self, window_size, eps=0.1, quantile = 80, eps_annealing=1e-2, bandwidth = None):
        self.window_size = window_size
        self.eps = eps                                   
        self.eps_annealing = eps_annealing
        self.lo = np.array([0.001, 0.001, 0.001, 2])       
        self.hi = np.array([1.0, 1.0, 100.0, 10])
        self.quantile = quantile
        self.bandwidth = bandwidth
        self.kde = None

        self.samplers = {'time_sampler': Uniform(a=self.lo[0], b=self.hi[0]), 'spatial_sampler': Uniform(a=self.lo[1], b=self.hi[1]),
                         'margin_sampler': Uniform(a=self.lo[2], b=self.hi[2]), 'N_sampler': Uniform(a=self.lo[3], b=self.hi[3])}
        self.parameters = {'time_params': np.array([]), 'spatial_params': np.array([]),
                           'tof_margin_params': np.array([]), 'N_params': np.array([])}
        self.losses = {'performance': np.array([]), 'costs': np.array([]), 'rewards': np.array([])}
        self.running_counter = 0

    def propose(self):
        if self.kde is not None and np.random.rand() > self.eps:
            for _ in range(5):
                cand = self.kde.resample(256).T              # batch economico dalla KDE
                cand[:, 3] = np.round(cand[:, 3])
                ok = np.all((cand >= self.lo) & (cand <= self.hi), axis=1)
                if ok.any():
                    return cand[ok][0]                       # primo campione valido: KDE troncata ai limiti
        s = {k: v.sample() for k, v in self.samplers.items()}
        return np.array([s['time_sampler'], s['spatial_sampler'],
                         s['margin_sampler'], round(s['N_sampler'])], dtype=float)

    def update(self, params, reward, cost=np.nan, performance=np.nan):
        time_resolution, spatial_resolution, tof_margin, n_planes = params

        if(len(self.parameters['time_params']) >= self.window_size):
            self.parameters = {k: np.delete(v, 0) for k, v in self.parameters.items()}
            self.losses = {k: np.delete(v, 0) for k, v in self.losses.items()}

        self.parameters['time_params'] = np.append(self.parameters['time_params'], time_resolution)
        self.parameters['spatial_params'] = np.append(self.parameters['spatial_params'], spatial_resolution)
        self.parameters['tof_margin_params'] = np.append(self.parameters['tof_margin_params'], tof_margin)
        self.parameters['N_params'] = np.append(self.parameters['N_params'].astype(np.int32), round(n_planes))
        self.losses['performance'] = np.append(self.losses['performance'], performance)
        self.losses['costs'] = np.append(self.losses['costs'], cost)
        self.losses['rewards'] = np.append(self.losses['rewards'], reward)
        self.running_counter += 1
        self.eps -= self.eps_annealing

        if self.running_counter >= self.window_size:
            kde_data = np.vstack([self.parameters['time_params'], self.parameters['spatial_params'],
                                  self.parameters['tof_margin_params'], self.parameters['N_params']])
            T = self.losses['rewards'][self.losses['rewards'] >= np.percentile(self.losses['rewards'], self.quantile)].std()
            w = np.exp((self.losses['rewards'] - self.losses['rewards'].max()) / T)
            try:
                self.kde = gaussian_kde(kde_data, bw_method=self.bandwidth, weights=w)
            except np.linalg.LinAlgError:                    # NUOVO: covarianza singolare (es. N tutto uguale)
                pass
            self.running_counter = 0

    def plotter(self, budget):
        thr = np.percentile(self.losses['rewards'], self.quantile)
        top = np.asarray(self.losses['rewards']) >= thr
        top10 = np.argsort(self.losses['rewards'])[-10:]

        
        fig1, axs = plt.subplots(2, 2, figsize=(12, 8))
        p = np.asarray(self.parameters['time_params'])
        axs[0, 0].hist([p[~top], p[top]], bins=np.histogram_bin_edges(p, bins=100), stacked=True, alpha=0.7, color=['blue', 'red'], label=['altri', 'top 20%'])
        axs[0, 0].set_title('Time Resolution Distribution')
        p = np.asarray(self.parameters['spatial_params'])
        axs[0, 1].hist([p[~top], p[top]], bins=np.histogram_bin_edges(p, bins=100), stacked=True, alpha=0.7, color=['green', 'blue'], label=['altri', 'top 20%'])
        axs[0, 1].set_title('Spatial Resolution Distribution')
        p = np.asarray(self.parameters['tof_margin_params'])
        axs[1, 0].hist([p[~top], p[top]], bins=np.histogram_bin_edges(p, bins=100), stacked=True, alpha=0.7, color=['orange', 'green'], label=['altri', 'top 20%'])
        axs[1, 0].set_title('TOF Margin Distribution')
        p = np.asarray(self.parameters['N_params'])
        axs[1, 1].hist([p[~top], p[top]], bins=np.histogram_bin_edges(p, bins=100), stacked=True, alpha=0.7, color=['red', 'blue'], label = ['altri', 'top 20%'])
        axs[1, 1].set_title('Number of Planes Distribution')
        axs[0, 0].legend()
        axs[0, 1].legend()
        axs[1, 0].legend()
        axs[1, 1].legend()

        order = np.argsort(self.losses['rewards'])[::-1][:10]   # order[0] = il migliore

        for ax, key in zip(axs.ravel(), ['time_params', 'spatial_params', 'tof_margin_params', 'N_params']):
            vals = np.asarray(self.parameters[key])[order]
            ax.plot(vals, np.full(len(vals), -0.02), '|', color='black', markersize=12,
                    markeredgewidth=1.5, alpha=0.6,
                    transform=ax.get_xaxis_transform(), clip_on=False)
            for rank, (v, idx) in enumerate(zip(vals, order), start=1):
                ax.annotate(f'{rank}', xy=(v, -0.02), xycoords=ax.get_xaxis_transform(),
                            xytext=(0, -9 - 8 * (rank % 2)), textcoords='offset points',
                            ha='center', va='top', fontsize=7, annotation_clip=False)
            ax.tick_params(axis='x', pad=22)   # sposta i tick label più in basso
                    
               #Plot the current distribution of the rewards with respect to the parameters
        fig2, axs = plt.subplots(2, 2, figsize=(12, 8))
        min_cost = self.losses['costs'].min() 
      
        margin=10
        normalized_cost = (self.losses['costs'] - min_cost) / (budget - min_cost)
        s1 = axs[0, 0].scatter(self.parameters['time_params'], self.losses['performance'], alpha=0.7, c=normalized_cost, linewidth=1, cmap='plasma')
        axs[0, 0].set_title('Time Resolution vs Reward')
        axs[0, 0].grid(True)
        axs[0, 1].scatter(self.parameters['spatial_params'], self.losses['performance'], alpha=0.7, c=normalized_cost, linewidth=1, cmap='plasma')
        axs[0, 1].set_title('Spatial Resolution vs Reward')
        axs[0, 1].grid(True)
        axs[1, 0].scatter(self.parameters['tof_margin_params'], self.losses['performance'], alpha=0.7, c=normalized_cost, linewidth=1, cmap='plasma')
        axs[1, 0].set_title('TOF Margin vs Reward')
        axs[1, 0].grid(True)
        axs[1, 1].scatter(self.parameters['N_params'], self.losses['performance'], alpha=0.7, c=normalized_cost, linewidth=1, cmap='plasma')
        axs[1, 1].set_title('Number of Planes vs Reward')
        axs[1, 1].grid(True)
        lo = np.percentile(self.losses['performance'], 1)
        for ax in axs.flat:
            ax.set_ylim(bottom=lo-margin)
        fig2.colorbar(s1, ax=axs, orientation='vertical', fraction=.05)

        rewards = np.asarray(self.losses['rewards'])
        order = np.argsort(rewards)[::-1][:10]   # order[0] = il migliore
        nc = np.asarray(normalized_cost)
        percentile = np.percentile(self.losses['rewards'], self.quantile)

        for ax in axs.ravel():
            ax.axhline(percentile, color='black', linestyle='--', linewidth=1, alpha=0.7)

        axs[0, 0].text(0.01, percentile, f'80° percentile = {percentile:.3g}', transform=axs[0, 0].get_yaxis_transform(), ha='left', va='bottom', fontsize=8)
        axs[0, 1].text(0.01, percentile, f'80° percentile = {percentile:.3g}', transform=axs[0, 0].get_yaxis_transform(), ha='left', va='bottom', fontsize=8)
        axs[1, 0].text(0.01, percentile, f'80° percentile = {percentile:.3g}', transform=axs[0, 0].get_yaxis_transform(), ha='left', va='bottom', fontsize=8)
        axs[1, 1].text(0.01, percentile, f'80° percentile = {percentile:.3g}', transform=axs[0, 0].get_yaxis_transform(), ha='left', va='bottom', fontsize=8)

        for ax, key in zip(axs.ravel(), ['time_params', 'spatial_params', 'tof_margin_params', 'N_params']):
            x = np.asarray(self.parameters[key])
            for rank, idx in enumerate(order, start=1):
                ax.annotate(str(rank), xy=(x[idx], rewards[idx]), ha='center', va='center',
                            fontsize=11, fontweight='bold', path_effects=[pe.withStroke(linewidth=2, foreground='black')],
                            color=s1.cmap(s1.norm(nc[idx])))
        
        return fig1, fig2

    def res_plot(self):
        X = self.parameters['time_params']
        Y = self.parameters['spatial_params']
        Z = self.losses['performance']

        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')

        surf = ax.plot_trisurf(X, Y, Z, cmap='viridis', alpha = 0.7)

        ax.set_xlabel('time resolution')
        ax.set_ylabel('spatial resolution')
        ax.set_zlabel('reward')
        fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label="Valore simulazione")

        ax.view_init(elev=25, azim=-60)   # angolo di vista
        plt.tight_layout()
        plt.show()
        return fig


MAX_PLANES = 10
class JointDetectorOptimizer(gym.Env):
    def __init__(self, n_tracks, reward_on_termination, min_separation, squash, budget, gamma,
                 score_function, metric_source, combine, scale_theta, scale_beta, weight_theta, weight_beta, upper_val, cost_as_optimizer,
                 combine_geom, scale_geom_theta, scale_geom_beta, weight_geom_theta, weight_geom_beta, detector_combine,
                 return_positive_cost, particle_loss_penalty,
                 bandit_eps, bandit_window_size, bandit_quantile, bandit_annealing, bandit_bandwidth, debug=False):

        self.bandit = banditOptimizer(bandit_window_size, bandit_eps, bandit_quantile, bandit_annealing, bandwidth=bandit_bandwidth)
        initial = self.bandit.propose()
        self.reward_calculator = RC(initial[0], initial[1], initial[2], initial[3], n_tracks, np.array([], dtype=np.float32), budget=budget, gamma=gamma)

        self.debug = debug 
        self.n_tracks = n_tracks
        self.spatial_res = initial[0]
        self.time_res = initial[1]
        self.tof_margin = initial[2]
        self.n_planes = int(initial[3])
        self.max_planes = MAX_PLANES
        self.reward_on_termination = reward_on_termination
        self.min_sep = min_separation
        self.squash = squash
        self.metric_source = metric_source
        self.score_function = score_function
        self.combine, self.combine_geom, self.detector_combine = combine, combine_geom, detector_combine
        self.scale_theta, self.scale_beta, self.scale_geom_theta, self.scale_geom_beta= scale_theta, scale_beta, scale_geom_theta, scale_geom_beta
        self.weight_theta, self.weight_beta, self.weight_geom_theta, self.weight_geom_beta = weight_theta, weight_beta, weight_geom_theta, weight_geom_beta
        self.return_positive_cost = return_positive_cost
        self.upper_val = upper_val
        self.cost_as_optimizer = cost_as_optimizer
        self.particle_loss_penalty = particle_loss_penalty
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        obs_dim = self.max_planes + 7
        self.observation_space = spaces.Box(low=-1e6, high=1e6, shape=(obs_dim,), dtype=np.float32)

        self.detector_state = np.array([], dtype=np.float32)
        self.global_seed = 42
        self.placement_range = (50.0, 1000.0)

    def _obs_and_metrics(self):
        n_placed = len(self.detector_state)

        detector_trimmed = self.detector_state[:self.max_planes]
        padded = np.pad(detector_trimmed, (0, self.max_planes - len(detector_trimmed)), constant_values=0)
        config = np.array([self.time_res, self.spatial_res, self.tof_margin, self.n_planes], dtype=np.float32)
        stats = np.zeros(3, dtype=np.float32)

        if n_placed < 2:
            obs = np.concatenate([padded, stats, config]).astype(np.float32)
            return obs, None, None, None, None, None, None, None, None

        x, y, z, theta, theta_deg, beta, delta_t_meas, delta_t_true, hit_valid = simulate_tracks(
            n_planes=n_placed, spatial_resolution=self.spatial_res,
            time_resolution=self.time_res, z_max = self.detector_state[-1], tof_margin=self.tof_margin,
            z_planes=self.detector_state.copy(), n_tracks=self.n_tracks,
            seed=self.global_seed,
        )
        ev = eval_sim(x, y, z, delta_t_meas, hit_valid, n_placed, self.tof_margin)

        stats[0] = np.array(abs(ev['theta_measured'] - theta)).mean()
        stats[1] = np.array(abs(ev['beta_measured'] - beta)).mean()
        stats[2] = np.array(abs(delta_t_meas - delta_t_true)).mean()

        obs = np.concatenate([padded, stats, config]).astype(np.float32)
        return obs, theta, theta_deg, beta, delta_t_meas, delta_t_true, x, y, hit_valid

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.detector_state = np.array([], dtype=np.float32)
        obs, _, _, _, _, _, _, _, _= self._obs_and_metrics()
        return obs, {}


    def _free_position(self, pos):
        lo, hi = self.placement_range
        for direction in (1.0, -1.0):
            p = float(pos)
            while np.any(np.abs(self.detector_state - p) < self.min_sep):
                p += direction * self.min_sep
            if lo <= p <= hi:
                return p
        return float(pos)

    def _random_position(self, pos):
        lo, hi = self.placement_range
        for direction in (1.0, -1.0):
            p = float(pos)
            if np.any(np.abs(self.detector_state - p) < self.min_sep):
                p = np.random.randint(self.tof_margin, 1000)
            if lo <= p <= hi:
                return p
        return float(pos)

    def squash_detector(self):
        return self.detector_state - self.detector_state[0] + self.tof_margin

    def step(self, action):
        a = float(np.asarray(action).reshape(-1)[0])
        lo, hi = self.placement_range
        plane_position = np.clip(lo + (a + 1.0) / 2.0 * (hi - lo), lo, hi)
        self.reward = 0.0
        self.cost = 0.0
        self.performance = 0.0
        self.distances_theta = np.array([]) #In realtà in alcuni casi questi sono errori e non distanze
        self.distances_beta = np.array([])
        self.theta_meas = np.array([])
        self.beta_meas = np.array([])
        self.metrics = None
        self.last_eval = None

        plane_position = self._random_position(plane_position)
        self.detector_state = np.sort(np.append(self.detector_state, plane_position)).astype(np.float32)

        terminated = len(self.detector_state) >= self.n_planes
        truncated = False
        if self.squash and terminated:
            self.detector_state = self.squash_detector()

        obs, theta, theta_deg, beta, delta_t_meas, delta_t_true, x_hits, y_hits, hit_valid = self._obs_and_metrics()

        if not self.reward_on_termination or terminated: 
            self.reward_calculator._set_detector_state_resolution(
                self.n_planes, self.spatial_res, self.time_res, self.tof_margin, self.detector_state)
            ev = eval_sim(x_hits, y_hits, self.detector_state, delta_t_meas, hit_valid, len(self.detector_state), self.tof_margin)
            self.reward, self.cost, self.performance, self.theta_meas, self.beta_meas, self.theta_true_dist, self.beta_true_dist, self.metrics = self.reward_calculator.theta_beta_reward(
                self.score_function, self.metric_source, ev['theta_measured'], ev['beta_measured'], theta_deg, beta, hit_valid, self.spatial_res, self.time_res, self.combine,
                self.scale_theta, self.scale_beta, self.weight_theta, self.weight_beta, self.upper_val, self.cost_as_optimizer, 
                self.combine_geom, self.scale_geom_theta, self.scale_geom_beta, self.weight_geom_theta, self.weight_geom_beta,
                self.detector_combine, self.return_positive_cost, self.particle_loss_penalty)

            self.distances_theta = np.linalg.norm(self.theta_meas - self.theta_true_dist)
            self.distances_beta = np.linalg.norm(self.beta_meas - self.beta_true_dist)

        if terminated or not self.reward_on_termination:
            self.last_eval = dict(
                z_planes=self.detector_state.copy(),
                x_hits=x_hits, y_hits=y_hits,
                spatial_res=self.spatial_res, time_res=self.time_res,
                tof_margin=self.tof_margin, n_planes=self.n_planes,
                obs = obs,
            )

        if self.debug:
            print(f"Terminated: {terminated}, Detector state: {self.detector_state}, reward: {self.reward}, "
                f"cost: {self.cost}, spatial_res: {self.spatial_res}, time_res: {self.time_res}, "
                f"tof_margin: {self.tof_margin}, n_planes: {self.n_planes}")

        if len(self.detector_state) >= 2 and (terminated or not self.reward_on_termination):

            self.bandit.update(
                (self.time_res, self.spatial_res, self.tof_margin, len(self.detector_state)),
                reward=float(self.reward), cost=float(self.cost),
                performance=self.performance
            )

        if terminated:
            self.global_seed += 1
            self.end_of_episode()

        return obs, float(self.reward), terminated, truncated, {}

    def end_of_episode(self):
        new_config = self.bandit.propose()
        self.time_res, self.spatial_res, self.tof_margin, self.n_planes = new_config[0], new_config[1], new_config[2], int(new_config[3])
            
    def render(self):
        obs, theta, theta_deg, beta, delta_t_meas, delta_t_true, x_hits, y_hits, hit_valid = self._obs_and_metrics()
        reward, cost = self.reward_calculator.calculate_reward_theta_beta(
                x_hits, y_hits, delta_t_meas, hit_valid, theta_deg, beta, mode=self.reward_mode, upper_val=self.reward_upper_val, function = self.reward_function, cost_as_optimizer=self.cost_as_optimizer)
        if len(self.detector_state) < 2:
            return
        draw_detector(n_planes=len(self.detector_state), z_planes=self.detector_state, plane_size=100.0, tof_margin=self.tof_margin, x_hits=x_hits, y_hits=y_hits, n_tracks_show=self.n_tracks, 
                      label=f"Detector 3D - Reward: {reward:.2f}, Planes: {self.n_planes}\ncost: {cost:.2f}, \nSpatial_res {self.spatial_res:.2f}, \nTof_margin {self.tof_margin:.2f}, \nTime_res {self.time_res:.2f}")