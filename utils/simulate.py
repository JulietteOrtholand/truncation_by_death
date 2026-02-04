import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import OrderedDict
from sklearn import tree, svm
from scipy.stats import t
import json
import copy

import math as m
EulerMascheroniApp = round( (1.-m.gamma(1+1.e-8))*1.e14 )*1.e-6


class SimulateData(object):

    def __init__(self):
        pass
        

    ##########################################################################################################################################################
    #                                                               DATA METHODS
    ##########################################################################################################################################################    

    def draw_covariates(self, dict_param):

        # Individual baseline covariates
        population = dict_param['population']

        name_covariates = list(population[0].keys())[1:]
        dict_covariates = {key: np.array([]) for key in name_covariates}

        for cov in name_covariates:

            if len(population[0][cov]) == 1:
                #print(cov, population[0][cov])
                for i in range(len(population)):
                    assert population[i][cov] == population[0][cov]
                dict_covariates[cov] = dict_covariates[population[0][cov]] 
            else:
                for i in range(len(population)):
                    if i ==len(population)-1:
                        N_strat = dict_param["N"] - len(dict_covariates[cov])
                    else:
                        N_strat = int(dict_param["N"]*population[i]['p'])
                    #print(cov, i, N_strat)
                if population[0][cov][0] == "B":
                    X_a_g = np.random.binomial(population[i][cov][1],population[i][cov][2], N_strat)
                elif population[0][cov][0] == "N":
                    X_a_g = np.random.normal(population[i][cov][1],population[i][cov][2], N_strat)
                else:
                    raise("Not implemented")
                dict_covariates[cov] = np.concatenate([dict_covariates[cov], X_a_g])

            # Resize
            dict_covariates[cov].resize(dict_param["N"],1)

        return dict_covariates

##########################################################################################################################################################
#                                                               OUTCOME COMPUTATIONS
##########################################################################################################################################################

    def compute_outcomes(self, visits, nb_patients, dict_covariates, dict_outcome_function):
        # Longitudinal visits
        times = np.array([visits]*nb_patients)

        # Survival
        event_placebo, event_treated = dict_outcome_function["surv"](dict_covariates['X'], dict_covariates['U'])

        # Longitudinal
        long_placebo, long_treated = dict_outcome_function["long"](dict_covariates['X'], dict_covariates['U'], times)

        # Longitudinal Censored
        long_placebo = np.where(times>=event_placebo, np.nan, long_placebo)
        long_treated = np.where(times>=event_treated, np.nan, long_treated)

        # Longitudinal format
        long_placebo.resize(nb_patients*len(visits))
        long_treated.resize(nb_patients*len(visits))

        # Event censored
        event_time_treated = np.where(np.max(visits)<=event_treated, np.max(visits),event_treated)
        event_bool_treated = np.where(np.max(visits)<=event_treated, 0, 1 )
        event_time_placebo = np.where(np.max(visits)<=event_placebo, np.max(visits),event_placebo)
        event_bool_placebo = np.where(np.max(visits)<=event_placebo, 0, 1 )

        return long_placebo, long_treated, event_time_treated, event_bool_treated, event_time_placebo, event_bool_placebo
    

    def get_dataframe(self, visits, long_placebo, long_treated, event_time_treated, event_bool_treated, event_time_placebo, event_bool_placebo, dict_covariates):

        nb_patient = len(event_bool_treated)

        # Get survival potential outcomes dataframe
        df_event = pd.DataFrame(np.array([event_time_placebo.T[0],
                                        event_bool_placebo.T[0],
                                        event_time_treated.T[0],
                                        event_bool_treated.T[0]]).T, 
                    columns = ["EVENT_TIME_SIM_PLACEBO", "EVENT_BOOL_SIM_PLACEBO", "EVENT_TIME_SIM_TREATED", "EVENT_BOOL_SIM_TREATED"],
                    index=[i for i in range(nb_patient)])
        df_event.index.name = 'ID'

        # Append baseline covariates
        df_event["ARM"] = np.random.binomial(1,0.5, size = nb_patient)
        df_event['COVARIATE'] = dict_covariates['X']

        # Get longitudinal potential outcomes in dataframe
        df_long = pd.DataFrame(np.array([long_placebo,long_treated]).T, 
                    columns = ["ALSFRS_R_TOTAL_SIM_PLACEBO", "ALSFRS_R_TOTAL_SIM_TREATED"],
                    index=pd.MultiIndex.from_product([[i for i in range(nb_patient)], visits], names=['ID', 'TIME']))

        # Joint them
        df = df_long.join(df_event)
        
        # Create observed variables
        df["ALSFRS_R_TOTAL"] = np.where(df['ARM'] == 0, df["ALSFRS_R_TOTAL_SIM_PLACEBO"], df["ALSFRS_R_TOTAL_SIM_TREATED"])
        df["EVENT_TIME"] = np.where(df['ARM'] == 0, df["EVENT_TIME_SIM_PLACEBO"], df["EVENT_TIME_SIM_TREATED"])
        df["EVENT_BOOL"] = np.where(df['ARM'] == 0, df["EVENT_BOOL_SIM_PLACEBO"], df["EVENT_BOOL_SIM_TREATED"])

        return df


