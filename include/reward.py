import numpy as np
from scipy.stats import wasserstein_distance
from permetrics.regression import RegressionMetric

_EPS = 1e-12
    # ---------------------------------------------------------------- combinazione
COMBINERS = {
    'sum':       lambda a, b, wa, wb: wa * a + wb * b,
    'product':   lambda a, b, wa, wb: (a ** wa) * (b ** wb),
    'geometric': lambda a, b, wa, wb: (a ** (wa / (wa + wb))) * (b ** (wb / (wa + wb))),
    'harmonic':  lambda a, b, wa, wb: (wa + wb) / (wa / max(a, _EPS) + wb / max(b, _EPS)),
    'max':       lambda a, b, wa, wb: max(wa * a, wb * b),
}

PERMETRICS_FUNCTIONS = {
    'MAE' : lambda regression: regression.MAE(),    #Best score : 0, range: [0, +inf]
    'MRE' : lambda regression: regression.MRE(),    #Best score: 0, range: [0, +inf] (but more compressed, typically [0, 1])
    'RMSE': lambda regression: regression.RMSE(),   #Best score: 0, range [0, +inf]
    'JSD' : lambda regression: regression.JSD(),    #Best score, 0, range [0, ln(2)]
    'ME'  : lambda regression: regression.ME(),     #Best score, 0, range [0, +inf]
    'MASE': lambda regression: regression.MASE(),   #Best score, 0, range [0, +inf]
}

PRESET_FUNCTIONS = {
    'arctan':   lambda dist: np.arctan(dist + 1),
    'softplus': lambda dist: np.log(1 + np.exp(dist)),
}


def combine_scores(score_theta, score_beta, combine='product',
                scale_theta=1.0, scale_beta=1.0,
                weight_theta=1.0, weight_beta=1.0):
    a = score_theta / scale_theta
    b = score_beta / scale_beta
    fn = COMBINERS[combine] if isinstance(combine, str) else combine
    return fn(a, b, weight_theta, weight_beta)



class reward_calculator():
    def __init__(self, n_planes, spatial_res, time_res, tof_margin, n_tracks, detector_state, budget, gamma):
        self.n_planes = n_planes
        self.spatial_res = spatial_res
        self.time_res = time_res
        self.tof_margin = tof_margin
        self.n_tracks = n_tracks
        self.detector_state = detector_state
        self.budget = budget
        self.gamma = gamma

    def _set_detector_state_resolution(self, n_planes, spatial_res, time_res, tof_margin, detector_state):
        self.n_planes = n_planes
        self.spatial_res = spatial_res
        self.time_res = time_res
        self.tof_margin = tof_margin
        self.detector_state = detector_state

    def composite_cost(self):
        resolution_cost = 1/self.spatial_res + 1/self.time_res-0.1**2
        structural_cost = self.n_planes * 5 + np.sqrt(self.detector_state.max())
        return resolution_cost, structural_cost

    def combine_scores(score_theta, score_beta, combine='product',
                    scale_theta=1.0, scale_beta=1.0,
                    weight_theta=1.0, weight_beta=1.0):
        """Normalizza i due score (divisione per la scala) e li combina.
        `combine` può essere una chiave di COMBINERS o un callable fn(a, b, wa, wb)."""
        a = score_theta / scale_theta
        b = score_beta / scale_beta
        fn = COMBINERS[combine] if isinstance(combine, str) else combine
        return fn(a, b, weight_theta, weight_beta)

    def _calculate_score_permetrics(self, score_function, eval_theta, eval_beta):
        fn_theta = PERMETRICS_FUNCTIONS[score_function]
        fn_beta = PERMETRICS_FUNCTIONS[score_function]
        return fn_theta(eval_theta), fn_beta(eval_beta)

    def _calculate_score_preset(self, score_function, cleaned_theta, cleaned_theta_true, cleaned_beta, cleaned_beta_true):
        dist_theta = np.linalg.norm(cleaned_theta - cleaned_theta_true)
        dist_beta = np.linalg.norm(cleaned_beta - cleaned_beta_true)

        fn_theta = PRESET_FUNCTIONS[score_function]
        fn_beta = PRESET_FUNCTIONS[score_function]
        return fn_theta(dist_theta), fn_beta(dist_beta)

    def _calulate_score_lambda(self, score_function, source, cleaned_theta, cleaned_theta_true, cleaned_beta, cleaned_beta_true):
        return
        

    def _calculate_score(self, score_function, source, cleaned_theta, cleaned_theta_true, cleaned_beta, cleaned_beta_true):
        if(source == 'permetrics'):
            eval_theta = RegressionMetric(cleaned_theta, cleaned_theta_true)
            eval_beta = RegressionMetric(cleaned_beta, cleaned_beta_true)
            return self._calculate_score_permetrics(score_function, eval_theta, eval_beta)
        if(source == 'preset'):
            return self._calculate_score_preset(score_function, cleaned_theta, cleaned_theta_true, cleaned_beta, cleaned_beta_true)
        else:
            return self._calulate_score_lambda(**locals())


    def theta_beta_reward(self, score_function, metric_source, theta_meas, beta_meas, theta_true, beta_true,
                        hit_valid, spatial_resolution, time_resolution,
                        combine='product',
                        scale_theta=1.0, scale_beta=1.0,
                        weight_theta=1.0, weight_beta=1.0,
                        upper_val=10, cost_as_optimizer=False,
                        combine_geom='sum',
                        scale_geom_theta=1.0, scale_geom_beta=1.0,
                        weight_geom_theta=1.0, weight_geom_beta=1.0,
                        detector_combine='sum', return_positive_cost=False, particle_loss_penalty=0):
        if self.n_planes < 2:
            return 0, 0

        resolution_cost, structural_cost = self.composite_cost()
        cost = resolution_cost + structural_cost

        budget_gap = self.budget - cost
        if (budget_gap > 0 and return_positive_cost) or budget_gap < 0:
            excess_cost = budget_gap
        else:
            excess_cost = 0

        valid = hit_valid.all(axis=1)
        n_lost_particles = self.n_tracks - valid.sum()
        n_registerd_particles = valid.sum()

        cleaned_theta = theta_meas[valid]
        cleaned_beta = beta_meas[valid]
        cleaned_theta_true = theta_true[valid]
        cleaned_beta_true = beta_true[valid]

        if cleaned_theta.shape[0] > 0:
            eval_theta = RegressionMetric(cleaned_theta, cleaned_theta_true)
            eval_beta = RegressionMetric(cleaned_beta, cleaned_beta_true)

            mre_theta, mre_beta = eval_theta.MRE(), eval_beta.MRE()
            mae_theta, mae_beta = eval_theta.MAE(), eval_beta.MAE()

            geometric_efficiency_theta = (1 - mre_theta) / (1 - spatial_resolution)
            geometric_efficiency_beta = (1 - mre_beta) / (1 - time_resolution)

            score_theta, score_beta = self._calculate_score(score_function, metric_source, cleaned_theta, cleaned_theta_true, cleaned_beta, cleaned_beta_true)
            geometric_efficiency = combine_scores(geometric_efficiency_theta, geometric_efficiency_beta, combine_geom,
                                                 scale_geom_theta, scale_geom_beta,
                                                 weight_geom_theta, weight_geom_beta)

            detector_score = combine_scores(score_theta, score_beta, combine,
                                            scale_theta, scale_beta,
                                            weight_theta, weight_beta)

            performance = combine_scores((upper_val - detector_score), geometric_efficiency, detector_combine)
            dist_theta = np.linalg.norm(cleaned_theta - cleaned_theta_true)
            dist_beta = np.linalg.norm(cleaned_beta - cleaned_beta_true)
        else:
            score_theta = score_beta = detector_score = np.nan
            geometric_efficiency_theta = geometric_efficiency_beta = 0.0
            mre_theta = mre_beta = mae_theta = mae_beta = np.nan
            dist_theta = dist_beta = np.nan
            performance = 0.0

        rewards = (performance
                + int(cost_as_optimizer) * self.gamma * excess_cost
                - int((particle_loss_penalty > 0)) * n_lost_particles * particle_loss_penalty
                - int(particle_loss_penalty < 0) * n_registerd_particles * particle_loss_penalty)

        metrics = {
            'performance': performance,
            'reward': rewards,
            'theta_geom_efficiency': geometric_efficiency_theta,
            'beta_geom_efficiency': geometric_efficiency_beta,
            'detector_score': detector_score,
            'resolution_cost': resolution_cost,
            'structural_cost': structural_cost,
            'MRE_theta': mre_theta, 'MRE_Beta': mre_beta,
            'MAE_theta': mae_theta, 'MAE_beta': mae_beta,
            'n_lost_particles': n_lost_particles,
            'dist_theta': dist_theta, 'dist_beta': dist_beta,
            'score_theta': score_theta, 'score_beta': score_beta
        }

        return (rewards, cost, performance,
                cleaned_theta, cleaned_beta, cleaned_theta_true, cleaned_beta_true,
                metrics)