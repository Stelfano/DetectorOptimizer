import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import logging
import os


def simulate_tracks(
    n_planes, spatial_resolution, n_tracks=1000, plane_size=100.0,
    start_area_fraction=0.10, z_min=0.0, z_max=1000.0, z_planes=None,
    theta_max_deg=10.0, beta_min=0.5, beta_max=0.75, time_resolution=2.0,
    tof_margin=50.0, default_value=-999999.0, seed=42,
):
    """Simula tracce Monte Carlo attraverso i piani del detector (invariata rispetto all'originale)."""
    rng = np.random.default_rng(seed)
    c_mm_ns = 299.792458

    if z_planes is None or len(z_planes) == 0:
        z_planes = np.linspace(z_min, z_max, n_planes)
    z_planes = np.asarray(z_planes, dtype=np.float64)

    z_time_1 = z_min - tof_margin
    z_time_2 = z_max + tof_margin
    delta_z_tof = z_time_2 - z_time_1

    start_size = plane_size * np.sqrt(start_area_fraction)
    start_half_size = start_size / 2

    x0 = rng.uniform(-start_half_size, start_half_size, n_tracks)
    y0 = rng.uniform(-start_half_size, start_half_size, n_tracks)

    theta_max = np.deg2rad(theta_max_deg)
    phi = rng.uniform(0, 2 * np.pi, n_tracks)
    cos_theta = rng.uniform(np.cos(theta_max), 1, n_tracks)
    theta = np.arccos(cos_theta)
    theta_deg = np.rad2deg(theta)
    tan_theta = np.tan(theta)

    tx = tan_theta * np.cos(phi)
    ty = tan_theta * np.sin(phi)
    beta = rng.uniform(beta_min, beta_max, n_tracks)

    x_true = x0[:, None] + tx[:, None] * z_planes[None, :]
    y_true = y0[:, None] + ty[:, None] * z_planes[None, :]

    half_plane_size = plane_size / 2
    hit_valid = (np.abs(x_true) <= half_plane_size) & (np.abs(y_true) <= half_plane_size)

    #Questa dovrebbe essere piu una quantizzazione credo però per ora la uso cosi 
    x_meas = x_true + rng.normal(0, spatial_resolution, size=x_true.shape)
    y_meas = y_true + rng.normal(0, spatial_resolution, size=y_true.shape)
    x_meas[~hit_valid] = default_value
    y_meas[~hit_valid] = default_value

    path_length = delta_z_tof / np.cos(theta)
    delta_t_true = path_length / (beta * c_mm_ns)

    t1_meas = rng.normal(0, time_resolution, n_tracks)
    t2_meas = delta_t_true + rng.normal(0, time_resolution, n_tracks)
    delta_t_meas = t2_meas - t1_meas

    return x_meas, y_meas, z_planes, theta, theta_deg, beta, delta_t_meas, delta_t_true, hit_valid


def calculate_angles_theta(x_meas, z_planes):
    x_meas = x_meas.reshape((-1, len(z_planes)))
    x_inst = np.vstack([z_planes, np.ones(len(z_planes))]).T
    angle = np.array([])
    for i in range(x_meas.shape[0]):
        line = np.linalg.lstsq(x_inst, x_meas[i])
        angle = np.append(angle, np.arctan(line[0][0]) * 180 / np.pi)
    return angle

def calculate_angles_both(x_meas, y_meas, z_planes):
    angles = np.array([])
    for i in range(x_meas.shape[0]):
        data_points = np.column_stack((x_meas[i], y_meas[i], z_planes))   # (N, 3): x, y, z
        
        mean = data_points.mean(axis=0)
        _, S, Vt = np.linalg.svd(data_points - mean, full_matrices=False)
        d = Vt[0]                    # vettore direzione (x, y, z)
        if d[2] < 0:                 # fissa il verso: traccia che avanza in z
            d = -d

        phi_deg = np.degrees(np.arctan2(d[1], d[0])) % 360    # azimut: arctan2(d_y, d_x)
        theta_deg = np.degrees(np.arccos(d[2]))               # polare rispetto a z
        angles = np.append(angles, [theta_deg, phi_deg])
        angles = angles.reshape((-1, 2))  # Reshape to (N, 2) for theta and phi

    return angles

#Rimuovere questo step e fare in modo che la rete sia in grado di fare la stima di beta e theta direttamente dai dati misurati
def eval_sim(x_meas, y_meas, z_planes, delta_t_meas, hit_valid, n_planes, tof_margin):
    i_start = 0
    i_end = n_planes - 1
    angles = calculate_angles_both(x_meas, y_meas, z_planes)[:, 0]
    dz = (z_planes[-1] + tof_margin) - (z_planes[0] - tof_margin)
    dr = dz / np.cos(np.radians(angles))

    c = 299.792458
    with np.errstate(divide="ignore", invalid="ignore"):
        beta_measured = dr / (c * delta_t_meas)

    mask = hit_valid[:,i_start] & hit_valid[:,i_end]
    beta_measured = np.where(mask, beta_measured, -5.0)
    theta_deg_est = np.where(mask, angles, -5.0)

    return {"beta_measured": beta_measured, "theta_measured": theta_deg_est}

    
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def draw_detector(
    n_planes,
    z_planes,
    plane_size=100.0,
    tof_margin=50.0,
    x_hits=None,
    y_hits=None,
    n_tracks_show=20,
    label = "Detector 3D",
    theta_dist = None,
    beta_dist = None,
    theta_true_dist = None,
    beta_true_dist = None,
    spatial_res = None,
    time_res = None
):
    """
    Disegna il detector in 3D usando la coordinata fisica z
    come asse orizzontale del grafico.

    Mapping del plot:
        asse X grafico = z fisico
        asse Y grafico = x fisico
        asse Z grafico = y fisico
    """
    z_planes = z_planes[:n_planes]
    x_hits = x_hits[:, :n_planes]
    y_hits = y_hits[:, :n_planes]
    fig = plt.figure(figsize=(10, 15))
    gridSpec = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1])
    ax = fig.add_subplot(gridSpec[0, :], projection="3d")
    ax_dx = fig.add_subplot(gridSpec[1, 0])
    ax_dy = fig.add_subplot(gridSpec[1, 1])
    err_dx = fig.add_subplot(gridSpec[2, 0])
    err_dy = fig.add_subplot(gridSpec[2, 1])

    half_size = plane_size / 2

    z_tracker_min = z_planes[0]
    z_tracker_max = z_planes[-1]

    z_time_1 = z_tracker_min - tof_margin
    z_time_2 = z_tracker_max + tof_margin

    def add_plane(z_phys, label, facecolor, alpha=0.25):
        """
        Piano fisico perpendicolare a z.
        Nel plot viene disegnato a X = z_phys,
        esteso lungo Y = x e Z = y.
        """

        vertices = [
            [
                (z_phys, -half_size, -half_size),
                (z_phys,  half_size, -half_size),
                (z_phys,  half_size,  half_size),
                (z_phys, -half_size,  half_size),
            ]
        ]

        plane = Poly3DCollection(
            vertices,
            facecolors=facecolor,
            edgecolors="black",
            linewidths=1.0,
            alpha=alpha
        )

        ax.add_collection3d(plane)

        ax.text(
            z_phys,
            half_size * 1.08,
            half_size * 1.08,
            label,
            fontsize=9
        )

    # Primo piano temporale
    add_plane(
        z_time_1,
        "T1",
        facecolor="tab:orange",
        alpha=0.25
    )

    # Piani di tracciamento
    for i, z in enumerate(z_planes):
        add_plane(
            z,
            f"Tracker {i}",
            facecolor="tab:blue",
            alpha=0.18
        )

    # Secondo piano temporale
    add_plane(
        z_time_2,
        "T2",
        facecolor="tab:orange",
        alpha=0.25
    )

    # Disegna alcune tracce
    if x_hits is not None and y_hits is not None:
        n_tracks = x_hits.shape[0]
        n_show = min(n_tracks_show, n_tracks)

        for i in range(n_show):
            ax.plot(
                z_planes,      # asse X grafico = z fisico
                x_hits[i],     # asse Y grafico = x fisico
                y_hits[i],     # asse Z grafico = y fisico
                marker="o",
                markersize=3,
                linewidth=1,
                alpha=0.8
            )

    # Limiti degli assi
    z_min_plot = z_time_1 - 0.1 * abs(z_time_2 - z_time_1)
    z_max_plot = z_time_2 + 0.1 * abs(z_time_2 - z_time_1)

    ax.set_xlim(z_min_plot, z_max_plot)
    ax.set_ylim(-half_size, half_size)
    ax.set_zlim(-half_size, half_size)

    ax.set_xlabel("z fisico [mm]")
    ax.set_ylabel("x fisico [mm]")
    ax.set_zlabel("y fisico [mm]")

    # Vista scelta per mostrare z orizzontale
    ax.view_init(elev=21, azim=-70)
    ax.text2D(0.02, 0.95, label, transform=ax.transAxes, fontsize=10)

    bins = 50
    ax_dx.hist(theta_true_dist, bins=bins, color='tab:red', alpha = 0.8, label = 'True distribution')
    ax_dx.hist(theta_dist, bins=bins, color="tab:green", alpha = 0.8, histtype='barstacked', label='Measured distribution')
    ax_dx.set_xlabel("Theta value")
    ax_dx.set_ylabel("conteggi")
    ax_dx.set_title("Distribuzione Theta misurato vs reale")
    ax_dx.legend()

    beta_dist = [x for x in beta_dist if x < 1 and x > 0]
    ax_dy.hist(beta_true_dist, bins=bins, color='tab:red', alpha = 0.8, label='True distrubution')
    ax_dy.hist(beta_dist, bins=bins, color="tab:green", alpha = 0.8, histtype='barstacked', label='Measured distribution')
    ax_dy.set_xlabel("Beta value")
    ax_dy.set_ylabel("conteggi")
    ax_dy.set_title("Distribuzione Beta misurato vs reale")
    ax_dy.legend()

    err_dx.errorbar(np.arange(0, len(theta_true_dist)), theta_true_dist, spatial_res, alpha=0.3, color='red', marker='o', linestyle='', label='True value +- error')
    err_dx.plot(theta_dist, 'x', color='green', label='Measured value')
    err_dx.set_xlabel("Particle number")
    err_dx.set_ylabel("Theta value")
    err_dx.set_title("Valore di theta element-wise")
    err_dx.legend()

    err_dy.errorbar(np.arange(0, len(beta_true_dist)), beta_true_dist, time_res, alpha=0.3, color='red', marker='o', linestyle='', label='True value +- error')
    err_dy.plot(beta_dist, 'x', color='green', label='Measured value')
    err_dy.set_xlabel("Particle number")
    err_dy.set_ylabel("Beta value")
    err_dy.set_title("Valore di Beta element-wise")
    err_dy.legend()

    plt.tight_layout()
    plt.show()

    return fig


from torch.utils.tensorboard import SummaryWriter
from skrl.trainers.torch import StepTrainer
import numpy as np

#Write description on tensorboard data, Qvalue, timesteps and so on, comment and explanations
#Write different versions of the whole system, such as Reward on Termination, and potential reward shaping, and so on
class customTrainer(StepTrainer):
    def __init__(self, env, agent, cfg, hparams, logdir='runs', health_logs=False, health_dir='health-logs/', health_filename='unnamed-logs', log_interval=10, print_good_detectors=False):
        super().__init__(env=env, agents=agent, cfg=cfg)
        self.writer = SummaryWriter(log_dir=logdir)
        self.env = env
        self.logger = None
        self.agent = agent
        self.cfg = cfg
        self.hparams = hparams
        self.log_interval = log_interval
        self.logdir = logdir
        self.print_good_detectors = print_good_detectors

        logging.basicConfig(
            filename=health_dir+cfg.experiment.experiment_name,
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            filemode="w"
        )
        if health_logs:
            self.logger = logging.getLogger("NetworkHealth")
            self.health_logs = health_logs
        else:
            self._real_log_health = lambda *args, **kwargs : None

        if not os.path.exists(logdir+'/'+cfg.experiment.experiment_name+"-images/"):
                    os.makedirs(logdir+'/'+cfg.experiment.experiment_name+"-images/")

    def train(self):
        self.best_reward = -np.inf
        self.last_eval = None

        for timestep in range(self.cfg.timesteps):
            super().train()
            cost = 0

            if self.env.last_eval is not None:
                self.last_eval = self.env.last_eval
            else:
                self.last_eval = dict({'z_planes': []})

            if self.env.metrics is not None:
                self.writer.add_hparams(self.hparams, self.env.metrics, run_name=self.cfg.experiment.experiment_name, global_step=timestep)

            #print best detector state and reward if reward is better than previous best
            if self.env.reward >= self.best_reward and len(self.last_eval['z_planes']) >=2 and self.env.reward != 0:
                log_msg = (
                        f"[BEST REWARD] Timestep: {timestep} | "
                        f"Best Reward: {self.best_reward:.4f} | "
                        f"Detector State: {self.last_eval['z_planes']}"
                    )
                self.logger.info(log_msg)
                self.best_reward = self.env.reward
                image = draw_detector(n_planes=len(self.last_eval['z_planes']), z_planes=self.last_eval['z_planes'], plane_size=100.0, tof_margin=self.last_eval['tof_margin'], x_hits=self.last_eval['x_hits'], y_hits=self.last_eval['y_hits'], n_tracks_show=self.env.n_tracks, 
                                        label=f"Detector 3D - Reward: {self.env.reward:.2f}, Planes: {len(self.last_eval['z_planes'])}\nPerfomance(mean): {self.env.performance:.2f}\nDistance theta(mean): {self.env.distances_theta.mean():.2f}\nDistance beta(mean): {self.env.distances_beta.mean():.2f}  \ncost: {self.env.cost:.2f},\nSpatial_res {self.last_eval['spatial_res']:.2f}, \nTof_margin {self.last_eval['tof_margin']:.2f}, \nTime_res {self.last_eval['time_res']:.2f}\nGeom_efficiency_theta(mean): {self.env.metrics['theta_geom_efficiency']:.2f}\nGeom_efficiency_beta(mean): {self.env.metrics['beta_geom_efficiency']:.2f}",
                                        theta_dist=self.env.theta_meas, beta_dist=self.env.beta_meas, theta_true_dist=self.env.theta_true_dist, beta_true_dist=self.env.beta_true_dist, spatial_res=self.env.spatial_res, time_res=self.env.time_res) 
                self.writer.add_figure("Best Detector State", image, global_step=timestep)
                image.savefig(self.logdir+'/'+self.cfg.experiment.experiment_name + "-images/"+str(timestep)+'-best.png', format='png')


            if len(self.env.bandit.losses['rewards']) != 0 and self.env.reward >= np.percentile(self.env.bandit.losses['rewards'], self.env.bandit.quantile) and len(self.last_eval['z_planes']) >=2 and self.env.reward != 0 and self.env.reward < self.best_reward:
                log_msg = (
                        f"[GOOD REWARD] Timestep: {timestep} | "
                        f"Reward value: {self.env.reward:.4f} | "
                        f"Detector State: {self.last_eval['z_planes']}"
                    )
                self.logger.info(log_msg)
                image = draw_detector(n_planes=len(self.last_eval['z_planes']), z_planes=self.last_eval['z_planes'], plane_size=100.0, tof_margin=self.last_eval['tof_margin'], x_hits=self.last_eval['x_hits'], y_hits=self.last_eval['y_hits'], n_tracks_show=self.env.n_tracks, 
                                        label=f"Detector 3D - Reward: {self.env.reward:.2f}, Planes: {len(self.last_eval['z_planes'])}\nPerfomance(mean): {self.env.performance:.2f}\nDistance theta(mean): {self.env.distances_theta.mean():.2f}\nDistance beta(mean): {self.env.distances_beta.mean():.2f}  \ncost: {self.env.cost:.2f},\nSpatial_res {self.last_eval['spatial_res']:.2f}, \nTof_margin {self.last_eval['tof_margin']:.2f}, \nTime_res {self.last_eval['time_res']:.2f}\nGeom_efficiency_theta(mean): {self.env.metrics['theta_geom_efficiency']:.2f}\nGeom_efficiency_beta(mean): {self.env.metrics['beta_geom_efficiency']:.2f}",
                                        theta_dist=self.env.theta_meas, beta_dist=self.env.beta_meas, theta_true_dist=self.env.theta_true_dist, beta_true_dist=self.env.beta_true_dist, spatial_res=self.last_eval['spatial_res'], time_res=self.last_eval['time_res'])
                image.savefig(self.logdir+'/'+self.cfg.experiment.experiment_name + "-images/"+str(timestep)+'.png', format='png')
                if not self.print_good_detectors:
                    plt.close()

            if (timestep+1) % self.log_interval == 0:
                self._real_log_health(timestep=timestep, reward=self.env.reward, cost=cost)
                self.writer.add_histogram("Time_res_dist", self.env.bandit.parameters['time_params'], global_step=timestep)
                self.writer.add_histogram("Spatial_res_dist", self.env.bandit.parameters['spatial_params'], global_step=timestep)
                self.writer.add_histogram("Tof_margin_dist", self.env.bandit.parameters['tof_margin_params'], global_step=timestep)
                self.writer.add_histogram("N_planes_dist", self.env.bandit.parameters['N_params'], global_step=timestep)
                self.writer.add_figure("Bandit Distributions", self.env.bandit.plotter(100)[0], global_step=timestep)
                self.writer.add_figure("Bandit Scatterplot", self.env.bandit.plotter(100)[1], global_step=timestep)
                self.writer.add_figure("Bandit Resolutions", self.env.bandit.res_plot(), global_step=timestep)
                
    def _real_log_health(self, timestep, reward, cost):
        health_data = self._get_network_health()
        
        health_log = (
            f"Timestep: {timestep} | "
            f"Reward: {reward:.4f} | "
            f"Cost: {cost:.4f} | "
            f"Actor Grad Norm: {health_data['actor_grad_norm']:.4f} | "
            f"Critic Grad Norm: {health_data['critic_grad_norm']:.4f} | "
            f"Actor Loss: {health_data['actor_loss']} | "
            f"Critic Loss: {health_data['critic_loss']}"
        )

        self.logger.info(health_log)
        
        #self.writer.add_scalar("Performance/Reward", reward, timestep)
        #self.writer.add_scalar("Performance/Cost", cost, timestep)
        #self.writer.add_scalar("Health/ActorGradNorm", health_data['actor_grad_norm'], timestep)
        #self.writer.add_scalar("Health/CriticGradNorm", health_data['critic_grad_norm'], timestep)

    def _get_network_health(self):
        actor_grad_norm = 0.0
        critic_grad_norm = 0.0
        
        try:
            if hasattr(self.agent, "policy") and self.agent.policy is not None:
                actor_grads = [p.grad.norm().item() for p in self.agent.policy.parameters() if p.grad is not None]
                if actor_grads:
                    actor_grad_norm = float(np.mean(actor_grads))
            
            if hasattr(self.agent, "value") and self.agent.value is not None:
                critic_grads = [p.grad.norm().item() for p in self.agent.value.parameters() if p.grad is not None]
                if critic_grads:
                    critic_grad_norm = float(np.mean(critic_grads))
        except Exception as e:
            self.logger.error(f"Errore durante il calcolo delle norme dei gradienti: {e}")

        tracking_dict = getattr(self.agent, "tracking", {})
        actor_loss = tracking_dict.get("loss / actor loss", 0.0)
        critic_loss = tracking_dict.get("loss / critic loss", 0.0)

        return {
            "actor_grad_norm": actor_grad_norm,
            "critic_grad_norm": critic_grad_norm,
            "actor_loss": actor_loss,
            "critic_loss": critic_loss
        }

    def create_embdedding(self, logdir='runs', logfile='tensors.tsv', metadata_file = 'metadata.tsv', experiment_name='00001'):
        if not os.path.exists(logdir+'/'+experiment_name+"/Detector_config/"):
            os.makedirs(logdir+'/'+experiment_name+"/Detector_config/")
            
        with open(logdir+"/"+experiment_name+"/Detector_config/"+metadata_file, "w+") as record_file:
            print("%s %s %s %s" % ("reward", "cost", "iteration", "distribution_iter"), file=record_file)

        with open(logdir+"/projector_config.pbtxt", "a+") as projector_config:
            print("embeddings {\n\ttensor_name: \"Detector_config:"+experiment_name+"\"", file=projector_config)
            print("\tmetadata_path: \""+experiment_name+"/Detector_config/"+metadata_file+"\"", file=projector_config)
            print("\ttensor_path: \""+experiment_name+"/Detector_config/"+logfile+"\"", file=projector_config)
            print("}", file=projector_config)
        return
    
    def update_embedding(self, logdir = 'runs', logfile = 'tensors.tsv', metadata_file='metadata.tsv', experiment_name="00001", bandit=None, iteration=0):
        parameters = [k[-1] for k in bandit.parameters.values()]
        losses = [k[-1] for k in bandit.losses.values()]
        distribution_iter = iteration/bandit.window_size
        
        with open(logdir+'/'+experiment_name+'/Detector_config/'+logfile, "a+") as record_file:
            print("%f %f %f %d" % (parameters[0], parameters[1], parameters[2], parameters[3]), file=record_file)

        with open(logdir+'/'+experiment_name+'/Detector_config/'+metadata_file, "a+") as record_file:
            print("%f %f %d %d" % (losses[2], losses[1], iteration, distribution_iter), file=record_file)

        return
