import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
import os
import arviz as az
from pytensor import tensor as Tensor
import joblib
from sksurv.metrics import integrated_brier_score, cumulative_dynamic_auc

import logging
logger = logging.getLogger("pymc")
logger.propagate = False


class EstimandTruncatedByDeath(object):

    def __init__(self, 
                col_long_outcome,
                col_event_time,
                col_event_bool,
                columns_for_pred,
                visits,
                col_long_outcome_treated= None, 
                col_long_outcome_placebo= None, 
                col_event_time_treated = None, 
                col_event_bool_treated =  None, 
                col_event_time_placebo =  None, 
                col_event_bool_placebo =  None
                ):
        
        self.col_long_outcome = col_long_outcome
        self.col_event_time = col_event_time
        self.col_event_bool = col_event_bool
        self.columns_for_pred = columns_for_pred
        self.visits = visits
        # If simulation
        if col_long_outcome_treated:
            self.col_long_outcome_treated = col_long_outcome_treated
            self.col_long_outcome_placebo = col_long_outcome_placebo
            self.col_event_time_treated = col_event_time_treated
            self.col_event_bool_treated = col_event_bool_treated
            self.col_event_time_placebo = col_event_time_placebo
            self.col_event_bool_placebo = col_event_bool_placebo

    ##########################################################################################################################################################
    #                                                               DATA METHODS
    ##########################################################################################################################################################


    def check_data(self, df):

        # Assert no loss of follow-up
        max_visit = df.index.get_level_values('TIME').max()
        assert len(df[(df[self.col_event_bool]==0)& (df[self.col_event_time]<max_visit)]) == 0

        # Assert no missing data
        for t_sel in self.visits: 
            index_alive_t_sel = df[df[self.col_event_time]>t_sel].groupby('ID').first().index
            index_visit_t_sel = df[(df[self.col_event_time]>t_sel)&(df.index.get_level_values('TIME') == t_sel)].index.get_level_values('ID')
            assert len(index_alive_t_sel.difference(index_visit_t_sel)) == 0
    
    ##########################################################################################################################################################
    #                                                               SURVIVAL
    ##########################################################################################################################################################

    
    @staticmethod
    def get_survival(hazard, interval_length):
        return np.exp(-((hazard*interval_length).cumsum(axis = -1)))
    
    @staticmethod
    def get_rmst(hazard, interval_length):
        survival_data = EstimandTruncatedByDeath.get_survival(hazard, interval_length)
        return (interval_length * survival_data).cumsum(axis=-1)

    @staticmethod
    def get_survival_trace(event_time, event_bool, covariates, arm, seed, show):
        # Model parameters
        interval_length = 1. # TODO: Make sure that all visit times are factors of interval_length 
        small_delta = 0.001

        # Sampling parameters
        n_samples = 1000
        n_tune = 1000
        n_cores = 4

        # Define intervals so that lambda0 is time varying
        interval_bounds = np.arange(0, event_time.max() + interval_length + 1, interval_length)
        n_intervals = interval_bounds.size - 1
        intervals = np.arange(n_intervals)
        coords_surv = {"intervals": intervals, "nb_cov": covariates[0]}

        last_period = np.floor((event_time - small_delta) / interval_length).astype(int)

        # Format death event
        death = np.zeros((len(event_time), n_intervals))
        death[np.arange(len(event_bool)), last_period] = event_bool

        exposure = np.greater_equal.outer(event_time.to_numpy(), interval_bounds[:-1]) * interval_length
        exposure[np.arange(len(event_bool)), last_period] = event_time - interval_bounds[last_period]


        with pm.Model(coords=coords_surv) as model:
            mean_gamma_prior = 0.035
            std_gamma_prior = 0.1
            lambda_0_j = pm.Gamma("lambda_0_j", 
                                mean_gamma_prior**2/std_gamma_prior**2, 
                                mean_gamma_prior/std_gamma_prior**2, 
                                dims="intervals")
            alpha_0 = pm.Normal("alpha_0", 0.01, sigma=3, dims = "nb_cov")
            lambda_0 = pm.Deterministic("lambda_0", Tensor.outer(Tensor.exp(covariates * alpha_0).sum(axis = 1, keepdims = True), lambda_0_j))

            lambda_1_j = pm.Gamma("lambda_1_j", 
                                mean_gamma_prior**2/std_gamma_prior**2, 
                                mean_gamma_prior/std_gamma_prior**2, 
                                dims="intervals")
            alpha_1 = pm.Normal("alpha_1", 0.01, sigma=3, dims = "nb_cov")
            lambda_1 = pm.Deterministic("lambda_1", Tensor.outer(Tensor.exp(covariates * alpha_1).sum(axis = 1, keepdims = True), lambda_1_j))

            mu = pm.Deterministic("mu", exposure * (arm* lambda_1 + (1-arm)* lambda_0)) #exposure * (arm* lambda_1 + (1-arm)* lambda_0)

            obs = pm.Poisson("obs", mu, observed=death)

            trace_survival = pm.sample(
                n_samples,
                tune=n_tune,
                target_accept=0.99,
                cores = n_cores,
                random_seed=seed,
            )
        if show:
            az.plot_trace(trace_survival, var_names=["alpha_0", "alpha_1"])
            plt.show()

            for function, function_name in [(EstimandTruncatedByDeath.get_survival, "Survival"), (EstimandTruncatedByDeath.get_rmst, "RMST")]:
                fig, ax = plt.subplots(ncols=2, sharex=True, sharey=True, figsize=(6, 4))
                for arm_flag in [0,1]:
                    base_hazard = trace_survival.posterior[f"lambda_{arm_flag}_j"]
                    cov_hazard = trace_survival.posterior[f"lambda_{arm_flag}_j"]* np.exp(trace_survival.posterior[f"alpha_{arm_flag}"]).sum(axis = 2)

                    for hazard_type_name, hazard, color in zip(["base", "cov"], [base_hazard, cov_hazard], ["C0", "C1"]):

                        # Compute survival
                        data_to_plot = function(hazard, interval_length)

                        # Plot survival
                        az.plot_hdi(interval_bounds[1:], data_to_plot, ax=ax[arm_flag], smooth=False, color=color)
                        ax[arm_flag].plot(interval_bounds[1:], data_to_plot.mean(("chain", "draw")), color=color, label = hazard_type_name)
                        ax[arm_flag].set_xlim(0, max(event_time))
                        ax[arm_flag].set_xlabel("Months since death")
                        ax[arm_flag].set_ylabel(function_name)
                        ax[arm_flag].set_title(f"Arm {arm_flag}")

                        ax[arm_flag].legend()
                    fig.suptitle(function_name)
        
        return trace_survival, interval_bounds, interval_length
    
    def get_survival_metrics(self, df, trace_survival, interval_bounds, interval_length, nb_draws = 100):
        # Baseline input data
        df_baseline = df.groupby('ID').first()[['ARM', self.col_event_time] + self.columns_for_pred]
        x_obs = df_baseline[self.columns_for_pred].values
        arm_obs = df_baseline[["ARM"]].values
        arm_obs_e = np.expand_dims(arm_obs,1)
        
        # Get reconstructed hazard
        cov_effect_0 = np.expand_dims(np.exp(np.expand_dims(np.expand_dims(x_obs, 2),3)*np.expand_dims(np.transpose(trace_survival.posterior[f"alpha_0"].values, (-1,0,1)), 0)).sum(axis = 1),3)
        hazard_0 = cov_effect_0 * trace_survival.posterior[f"lambda_0_j"].values
        cov_effect_1 = np.expand_dims(np.exp(np.expand_dims(np.expand_dims(x_obs, 2),3)*np.expand_dims(np.transpose(trace_survival.posterior[f"alpha_1"].values, (-1,0,1)), 0)).sum(axis = 1),3)
        hazard_1 = cov_effect_1 * trace_survival.posterior[f"lambda_1_j"].values

        hazard_rec = np.expand_dims((arm_obs_e),1)*hazard_1 + np.expand_dims((1-arm_obs_e),1) * hazard_0

        # Get reconstructed survival
        survival_rec = self.get_survival(hazard_rec, interval_length)


        ## Prepare data
        start_time_id = 3
        stop_time_id = -2
        times = interval_bounds[start_time_id+1: stop_time_id]
        train_a = np.core.records.fromarrays(df.groupby('ID').first()[['EVENT_BOOL', 'EVENT_TIME']].T.values,
                                            names='col1, col2',
                                            formats='bool, f')
        estimate = 1-survival_rec[:,:, :,start_time_id: stop_time_id] 

        # Compute metrics 
        list_ibs = []
        list_auc = []
        j_draws = int(nb_draws/4) + 1
        for i in range(4):
            for j in range(j_draws):
                    list_ibs.append(integrated_brier_score(train_a, train_a, (1 - estimate)[:,i, j,:], times))
                    list_auc.append(cumulative_dynamic_auc(train_a, train_a, estimate[:,i, j,:], times, tied_tol=1e-08)[1])

        return np.quantile(np.array(list_ibs),[0.025, 0.975]), np.quantile(np.array(list_auc),[0.025, 0.975])
        

    ##########################################################################################################################################################
    #                                                               LONGITUDINAL
    ##########################################################################################################################################################

    @staticmethod
    def get_schrodinger_order_from_distance(d_miss_harmed, w_miss_harmed, d_miss_beneficial, w_miss_beneficial):
        result_diff = (d_miss_harmed>0)*w_miss_harmed + (d_miss_beneficial>0)*w_miss_beneficial
        result_equal = (d_miss_beneficial==0)*w_miss_beneficial
        return result_diff + 0.5*result_equal

    @staticmethod
    def get_schrodinger_distance(t_obs, t_sel, s_miss, s_miss_obs, y_obs, y_miss, w):
        
        # HARMING MISSING
        # (if T_obs > t) & (t_miss <= t)
        d_t_miss_inf_t = (2*w-1)*np.inf
        p_t_miss_inf_t = (1 - s_miss)
    
        # (If T_obs <= t) & (t_miss < t_obs) # Probability of dying at the same time is 0
        d_t_miss_inf_t_obs = (2*w-1)*np.inf
        p_t_miss_inf_t_obs = (1 - s_miss_obs)

        # Store
        w_miss_harmed = np.where(t_obs > t_sel, p_t_miss_inf_t,p_t_miss_inf_t_obs)
        d_miss_harmed = np.where(t_obs > t_sel, d_t_miss_inf_t,d_t_miss_inf_t_obs)

        w_miss_harmed = np.broadcast_to(w_miss_harmed, y_miss.shape)
        d_miss_harmed = np.broadcast_to(d_miss_harmed, y_miss.shape)

        # BENEFICIAL MISSING
        # (if T_obs > t) & (t_miss > t)
        diff_long = (y_obs - y_miss)
        d_t_miss_sup_t = (2*w-1)*diff_long
        p_t_miss_sup_t = s_miss

        # (If T_obs <= t) & (t_miss > t_obs)
        d_t_miss_sup_t_obs = -(2*w-1)*np.inf  
        p_t_miss_sup_t_obs = s_miss_obs
        
        # Store
        w_miss_beneficial = np.where(t_obs > t_sel, p_t_miss_sup_t,p_t_miss_sup_t_obs)
        d_miss_beneficial = np.where(t_obs > t_sel, d_t_miss_sup_t,d_t_miss_sup_t_obs)

        w_miss_beneficial = np.broadcast_to(w_miss_beneficial, y_miss.shape)

        return d_miss_harmed, w_miss_harmed, d_miss_beneficial, w_miss_beneficial
        
    
##########################################################################################################################################################
#                                                               ESTIMAND
##########################################################################################################################################################


    def estimate_estimands(self, df, trace_survival, interval_bounds, interval_length, k_draws, seed, show, nb_jobs = 5):

        df_results = pd.DataFrame("-", 
                            index = ["PS parameters", "PS imputation", "Pairwise", "SIM"],
                            columns = self.visits)

        # Baseline input data
        df_baseline = df.groupby('ID').first()[['ARM', self.col_event_time, self.col_event_bool] + self.columns_for_pred]
        x_obs = df_baseline[self.columns_for_pred].values
        arm_obs = df_baseline[["ARM"]].values
        arm_obs_e = np.expand_dims(arm_obs,1)
        T_obs = np.expand_dims(np.expand_dims(np.expand_dims(df_baseline.groupby('ID').first()[self.col_event_time].values,0),0),3)
        bool_obs = np.expand_dims(np.expand_dims(np.expand_dims(df_baseline.groupby('ID').first()[self.col_event_bool].values,0),0),3)

        # Get predicted hazard
        cov_effect_0 = np.expand_dims(np.exp(np.expand_dims(np.expand_dims(x_obs, 2),3)*np.expand_dims(np.transpose(trace_survival.posterior[f"alpha_0"].values, (-1,0,1)), 0)).sum(axis = 1),3)
        hazard_0 = cov_effect_0 * trace_survival.posterior[f"lambda_0_j"].values
        cov_effect_1 = np.expand_dims(np.exp(np.expand_dims(np.expand_dims(x_obs, 2),3)*np.expand_dims(np.transpose(trace_survival.posterior[f"alpha_1"].values, (-1,0,1)), 0)).sum(axis = 1),3)
        hazard_1 = cov_effect_1 * trace_survival.posterior[f"lambda_1_j"].values

        hazard_pred = np.expand_dims((1-arm_obs_e),1)*hazard_1 + np.expand_dims(arm_obs_e,1) * hazard_0

        # Extract counterfactual time of death
        survival_pred = EstimandTruncatedByDeath.get_survival(hazard_pred, interval_length)

        # Get RMST
        rmst_data_pred = EstimandTruncatedByDeath.get_rmst(hazard_pred, interval_length)
        rmst_data_pred = np.transpose(rmst_data_pred, (-3,-2,0, -1))

        for t_sel in self.visits:

            # Join if observed longitudinal values
            df_t = df_baseline.join(df[df.index.get_level_values('TIME')==t_sel][[self.col_long_outcome]].reset_index("TIME"))
            df_t[self.col_long_outcome] = df_t[self.col_long_outcome].fillna(-120000)

            # Observed outcomes
            y_obs = df_t[[self.col_long_outcome]].values
            T_obs_t_sel = np.clip(T_obs, a_max = t_sel, a_min = None)

            # Counterfactual outcomes at t_sel
            surv_pred_t_sel = survival_pred[:,:,:,np.argmin((interval_bounds-t_sel)**2)]
            surv_pred_t_sel = np.expand_dims(np.transpose(surv_pred_t_sel, (-2,-1,0)),3)
            
            # Counterfactual outcomes at T_obs
            time_bound = ((T_obs_t_sel[0,0,:,:]/interval_length).astype(int))-1
            remaining_time = T_obs_t_sel[0,0,:,:] - time_bound*interval_length
            remaining_time = remaining_time.T[0]
            time_bound = time_bound.T[0]

            cum_hazard = (hazard_pred*interval_length).cumsum(axis= 2)
            hazard_stop_bound = np.stack([cum_hazard[i, :,:, time_bound_stop] for i, time_bound_stop in enumerate(time_bound)], axis = 0)
            hazard_remaining = np.stack([(remaining_time[i] * hazard_pred[i, :,:, time_bound_stop+1]) for i, time_bound_stop in enumerate(time_bound)], axis = 0)
            surv_pred_t_obs = np.exp(-(hazard_stop_bound*np.expand_dims(np.expand_dims((time_bound>0),1),2) + hazard_remaining))
            surv_pred_t_obs = np.expand_dims(np.transpose(surv_pred_t_obs, (-2,-1,0)),3)
            
            # Get always survivors
            always_survivor = (surv_pred_t_sel*((T_obs>t_sel)|((T_obs==t_sel)&(bool_obs==0))))[:,:,:,0]

            # RMST
            rmst_t_sel = rmst_data_pred[:,:,:,np.argmin((interval_bounds-t_sel)**2)]
            rmst_effect = (2*arm_obs_e.T - 1)*(T_obs_t_sel[:,:,:,0] - rmst_t_sel)
            
            # Survival linked results storage
            df_results.loc["Always survivors",t_sel] = EstimandTruncatedByDeath.to_string(always_survivor.sum(axis = 2))
            df_results.loc["RMST",t_sel] = EstimandTruncatedByDeath.to_string(rmst_effect.mean(axis = 2))

            res_parallel = joblib.Parallel(n_jobs=nb_jobs, 
                      prefer='processes')(joblib.delayed(self.one_survival_draw)(always_survivor, surv_pred_t_sel, 
                                                                                                             surv_pred_t_obs, x_obs, y_obs, arm_obs, 
                                                                                                             arm_obs_e, t_sel, T_obs, seed, k,
                                                                                                             show = show) for k in range(k_draws))

            list_ps_parameters = [one_draw[0] for one_draw in res_parallel]
            list_ps_imputation = [one_draw[1] for one_draw in res_parallel]
            list_sim = [one_draw[2] for one_draw in res_parallel]
            list_pairwise = [one_draw[3] for one_draw in res_parallel]
            list_bias = [one_draw[4] for one_draw in res_parallel]
            list_absolute_bias = [one_draw[5] for one_draw in res_parallel]
        
            # Treatment effect parameters
            df_results.loc["PS parameters", t_sel] = EstimandTruncatedByDeath.to_string(list_ps_parameters)
            df_results.loc["PS imputation",t_sel] = EstimandTruncatedByDeath.to_string(list_ps_imputation) 
            df_results.loc["Pairwise",t_sel] = EstimandTruncatedByDeath.to_string(list_pairwise) 
            df_results.loc["SIM",t_sel] = EstimandTruncatedByDeath.to_string(list_sim)
            df_results.loc["bias",t_sel] = EstimandTruncatedByDeath.to_string(list_bias)
            df_results.loc["absolute_bias",t_sel] = EstimandTruncatedByDeath.to_string(list_absolute_bias)
        
        return df_results
    
    def one_survival_draw(self, always_survivor, surv_pred_t_sel, surv_pred_t_obs, x_obs, y_obs, arm_obs, arm_obs_e, t_sel, T_obs, seed, k, show = False):

        non_informative_std = 100
        # Sampling parameters
        n_samples = 1000
        n_tune = 1000
        n_cores = 4                   

        # Plot the first iteration
        if (k == 0) and show:
            show_graph = True
        else:
            show_graph = False                                                 

        # Draw from survival posterior chains
        chain_nb = np.random.random_integers(0,3)
        draw_nb = np.random.random_integers(0,99)

        # Compute mask
        mask_data = np.array([always_survivor[int(chain_nb), int(draw_nb)]]).T
        surv_pred_t_sel_draw = np.array([surv_pred_t_sel[int(chain_nb), int(draw_nb)]]).T
        surv_pred_t_obs_draw = np.array([surv_pred_t_obs[int(chain_nb), int(draw_nb)]]).T

        coords_long = {"nb_cov": np.array(self.columns_for_pred)}
        # Estimation of parameters
        with pm.Model(coords=coords_long) as model_ps:
            
            # Input data
            x = pm.Data("x", x_obs)
            y = pm.Data("y", y_obs)
            arm = pm.Data("arm", arm_obs)
            mask = pm.Data("mask", mask_data)
            t_selected = pm.Data("t_selected", t_sel)

            # Priors
            beta_0_0 = pm.Normal("beta_0_0", mu=-2, tau=3)
            beta_1_0 = pm.Normal("beta_1_0", mu=-2, tau=3) 
            beta_0_x = pm.Normal("beta_0_x", mu=0, tau=non_informative_std, dims = "nb_cov")
            beta_1_x = pm.Normal("beta_1_x", mu=0, tau=non_informative_std, dims = "nb_cov")
            sigma = pm.HalfNormal("sigma", non_informative_std)
            mu = pm.Deterministic("mu", (beta_0_0 + (x*beta_0_x).sum(axis = 1, keepdims = True) \
                                        + arm*((beta_1_0 - beta_0_0) + (x*(beta_1_x - beta_0_x)).sum(axis = 1, keepdims = True)))*t_selected)

            # Likelihood
            obs = pm.Potential("obs", mask * pm.logp(pm.Normal.dist(mu=mu, sigma=sigma), y))
            
            # Sample
            trace_ps = pm.sample(n_samples,
                                tune=n_tune,
                                target_accept=0.99,
                                cores = n_cores,
                                random_seed=seed,
                                )
            # Plot
            if show_graph:
                az.plot_trace(trace_ps, var_names=["beta_0_0", "beta_1_0","beta_0_x", "beta_1_x", "sigma"])
                plt.show()
            

        # Make predictions  
        long_cov_effect_0 = (np.expand_dims(np.expand_dims(x_obs, 2),3)*np.expand_dims(np.transpose(trace_ps.posterior[f"beta_0_x"].values, (-1,0,1)), 0)).sum(axis = 1)
        long_cov_effect_1 = (np.expand_dims(np.expand_dims(x_obs, 2),3)*np.expand_dims(np.transpose(trace_ps.posterior[f"beta_1_x"].values, (-1,0,1)), 0)).sum(axis = 1)
        
        # Prediction
        y_pred = (trace_ps.posterior['beta_0_0'].values + long_cov_effect_0 \
        + (1- arm_obs_e)*((trace_ps.posterior['beta_1_0'].values - trace_ps.posterior['beta_0_0'].values) \
                            + (long_cov_effect_1 - long_cov_effect_0)))*t_sel
        y_pred = np.expand_dims(np.transpose(y_pred, (-2,-1,0)), 3)

        # Reconstruction
        y_rec = (trace_ps.posterior['beta_0_0'].values + long_cov_effect_0 \
        + (arm_obs_e)*((trace_ps.posterior['beta_1_0'].values - trace_ps.posterior['beta_0_0'].values) \
                            + (long_cov_effect_1 - long_cov_effect_0)))*t_sel
        y_rec = np.expand_dims(np.transpose(y_rec, (-2,-1,0)), 3)

        # Principal stratification effect with parameters
        ps_effect_parameters = (trace_ps.posterior['beta_1_0'] - trace_ps.posterior['beta_0_0'])*t_sel
        
        # Principal stratification with imputations
        ps_effect_imputation = np.average((2 *arm_obs - 1) * (y_obs - y_pred), 
                                                        axis = 2, 
                                                        weights = mask_data[:,0])

        # Get Survival Incorporate Median treatment effect
        d_miss_harmed, w_miss_harmed, d_miss_beneficial, w_miss_beneficial= EstimandTruncatedByDeath.get_schrodinger_distance(T_obs, t_sel, 
                                                                                                                                surv_pred_t_sel_draw, 
                                                                                                                                surv_pred_t_obs_draw, 
                                                                                                                                y_obs, y_pred, 
                                                                                                                                arm_obs)
        distances = np.concat([d_miss_harmed, d_miss_beneficial], axis = 2)
        weights = np.concat([w_miss_harmed, w_miss_beneficial], axis = 2)
        sim_effect = np.quantile(distances, 0.5, weights = weights, method= 'inverted_cdf', axis = 2)
        
        # Get pairwise comparison treatment effect
        compare_bool = EstimandTruncatedByDeath.get_schrodinger_order_from_distance(d_miss_harmed, w_miss_harmed, 
                                                                                    d_miss_beneficial, w_miss_beneficial)
        pairwise_effect = np.average(compare_bool,axis=2)

        # Metric
        bias = np.average(y_rec - y_obs, axis = 2, weights = mask_data[:,0])
        absolute_bias = np.average(abs(y_rec - y_obs), axis = 2, weights = mask_data[:,0])

        return ps_effect_parameters, ps_effect_imputation, sim_effect, pairwise_effect, bias, absolute_bias
        



    ##########################################################################################################################################################
    #                                                               OTHER
    ##########################################################################################################################################################

    @staticmethod
    def get_order_from_simulation(X_placebo, X_treated):
        return (X_treated>X_placebo) + 0.5*(X_treated == X_placebo)
        
    @staticmethod
    def get_death_distance_from_simulation(T_placebo,T_treated):
        result = np.where(T_treated>T_placebo, np.inf, 0)
        result = np.where(T_placebo>T_treated, -np.inf, result)
        return result


    def add_simulated_estimands(self, df, df_results_in, seed):
        # Update results format
        df_results = df_results_in.copy()
        df_results.columns = pd.MultiIndex.from_product([self.visits, ["e"], [seed]])

        for t_sel in self.visits:

            # Select patients
            df_t = df.groupby('ID').first()[['ARM', self.col_event_time, self.col_event_time_treated, self.col_event_time_placebo] + self.columns_for_pred]
            df_t = df_t.join(df[df.index.get_level_values('TIME')==t_sel][['ALSFRS_R_TOTAL', 
                                                                        self.col_long_outcome_treated, 
                                                                        self.col_long_outcome_placebo]].reset_index("TIME"))
            df_t.loc[:, "always_survivors"] = ((df_t[self.col_event_time_treated]>=t_sel).astype(int))*((df_t[self.col_event_time_placebo]>=t_sel).astype(int))
            df_t['ALSFRS_R_TOTAL'] = df_t['ALSFRS_R_TOTAL'].fillna(-120000000000)

            # RMST
            real_rmst = (df_t["EVENT_TIME_SIM_TREATED"].clip(upper = t_sel) - df_t["EVENT_TIME_SIM_PLACEBO"].clip(upper = t_sel)).mean()
            df_results.loc["RMST",(t_sel,f"s", seed)] = str(real_rmst)

            # Always survivors
            real_always_survivor = (df_t["EVENT_TIME_SIM_PLACEBO"]>t_sel)&(df_t["EVENT_TIME_SIM_TREATED"]>t_sel)
            df_results.loc["Always survivors",(t_sel,f"s", seed)] = str(real_always_survivor.sum())

            # Real principal stratification effect
            real_ps_effect = (df_t[real_always_survivor]['ALSFRS_R_TOTAL_SIM_TREATED'] - df_t[real_always_survivor]['ALSFRS_R_TOTAL_SIM_PLACEBO']).mean()
            df_results.loc["PS parameters",(t_sel,f"s", seed)] = str(real_ps_effect)
            df_results.loc["PS imputation",(t_sel,f"s", seed)] = str(real_ps_effect)

            # Get pairwise comparison treatment effect
            real_compare_bool = (1-real_always_survivor)*EstimandTruncatedByDeath.get_order_from_simulation(df_t["EVENT_TIME_SIM_PLACEBO"],
                                                                                                            df_t["EVENT_TIME_SIM_TREATED"]) \
                        + real_always_survivor*EstimandTruncatedByDeath.get_order_from_simulation(df_t["ALSFRS_R_TOTAL_SIM_PLACEBO"], 
                                                                                                  df_t["ALSFRS_R_TOTAL_SIM_TREATED"])
            real_pairwise_effect = np.average(real_compare_bool)
            df_results.loc["Pairwise",(t_sel,f"s", seed)] = str(real_pairwise_effect)


            # Get Survival Incorporate Median treatment effect
            real_compare_distance = np.where(real_always_survivor,
                                            (df_t["ALSFRS_R_TOTAL_SIM_TREATED"] - df_t["ALSFRS_R_TOTAL_SIM_PLACEBO"]),
                                            EstimandTruncatedByDeath.get_death_distance_from_simulation(df_t["EVENT_TIME_SIM_PLACEBO"],
                                                                                                        df_t["EVENT_TIME_SIM_TREATED"]))
            real_sim_effect = np.median(real_compare_distance)
            df_results.loc["SIM",(t_sel,f"s", seed)] = str(real_sim_effect)

        return df_results


    @staticmethod
    def to_string(input):
        return "[" + ", ".join(str(x) for x in np.quantile(input, [0.025, 0.975]).astype(str)) + "]"



