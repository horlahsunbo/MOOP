import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')
import functools
print = functools.partial(print, flush=True)
import os
import random
os.makedirs("results")


from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference

# Import TensorFlow and Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

# Import pymoo for NSGA-II
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.termination.max_gen import MaximumGenerationTermination
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV

# Set random seeds for reproducibility
def set_random_seeds(seed=42):
    """Set random seeds for reproducibility across NumPy, TensorFlow, and Python."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def create_model(input_dim, learning_rate, l2_reg=0.01, dropout_rate=0.2):
    """Create a neural network model with regularization."""
    model = Sequential([
        Dense(64, activation='relu', input_shape=(input_dim,), kernel_regularizer=l2(l2_reg)),
        Dropout(dropout_rate),
        Dense(32, activation='relu', kernel_regularizer=l2(l2_reg)),
        Dropout(dropout_rate),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='binary_crossentropy')
    return model

def calculate_gesd(model, X, sensitive_attr, X_train, 
                   num_perturbations=10, 
                   gaussian_scale=0.1, 
                   mask_prob=0.2, 
                   baseline_value=0.0,
                   sample_size=100):
    """
    Calculate GESD (Group Explanation Stability Disparity) using SHAP and LIME.
    This is the original GESD implementation from your Bail_dataset.py file.
    """
    def get_aggregated_explanation(instance, n_features, model, shap_explainer, lime_explainer):
        # Compute SHAP explanation using DeepExplainer for neural networks.
        shap_vals = shap_explainer.shap_values(instance.reshape(1, -1))
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        shap_vector = np.squeeze(shap_vals)
        if shap_vector.ndim != 1:
            shap_vector = shap_vector.flatten()

        # Compute LIME explanation.
        def predict_fn(x):
            probs = model.predict(x, verbose=0)
            two_class_probs = np.zeros((x.shape[0], 2))
            two_class_probs[:, 0] = 1 - probs.flatten()
            two_class_probs[:, 1] = probs.flatten()
            return two_class_probs

        lime_exp = lime_explainer.explain_instance(
            data_row=instance,
            predict_fn=predict_fn,
            num_features=n_features,
            top_labels=1
        )

        lime_map = lime_exp.as_map()
        if lime_map:
            key = list(lime_map.keys())[0]
            lime_values_list = lime_map[key]
        else:
            lime_values_list = []
        lime_vector = np.zeros(n_features)
        for feat_idx, weight in lime_values_list:
            lime_vector[feat_idx] = weight

        agg_explanation = (shap_vector + lime_vector) / 2.0
        return agg_explanation
    
    n_features = X.shape[1]
    background_indices = np.random.choice(X_train.shape[0], min(100, X_train.shape[0]), replace=False)
    background = X_train[background_indices]
    shap_explainer = shap.DeepExplainer(model, background)
    lime_explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=None,
        class_names=['class0', 'class1'],
        mode='classification'
    )

    sample_size = min(sample_size, X.shape[0])
    sample_indices = np.random.choice(X.shape[0], sample_size, replace=False)
    X_sample = X[sample_indices]
    sensitive_sample = sensitive_attr[sample_indices]

    stability_scores = []
    groups_list = []

    for i, instance in enumerate(X_sample):
        original_exp = get_aggregated_explanation(instance, n_features, model, shap_explainer, lime_explainer)
        instab_scores = []
        for _ in range(num_perturbations):
            perturbed = instance + np.random.normal(0, gaussian_scale, size=instance.shape)
            mask = np.random.rand(n_features) < mask_prob
            perturbed[mask] = baseline_value
            perturbed_exp = get_aggregated_explanation(perturbed, n_features, model, shap_explainer, lime_explainer)
            distance = np.linalg.norm(original_exp - perturbed_exp, ord=1)
            stability = 1 / (1 + distance)
            instab_scores.append(stability)
        avg_stability = np.mean(instab_scores)
        stability_scores.append(avg_stability)
        groups_list.append(sensitive_sample[i])

    stability_scores = np.array(stability_scores)
    groups_list = np.array(groups_list)
    unique_groups = np.unique(groups_list)
    group_stabilities = {group: np.mean(stability_scores[groups_list == group]) for group in unique_groups}

    if len(unique_groups) == 2:
        robust_gesd = np.abs(group_stabilities[unique_groups[0]] - group_stabilities[unique_groups[1]])
    else:
        overall_stability = np.mean(list(group_stabilities.values()))
        robust_gesd = np.mean([(group_stabilities[group] - overall_stability)**2 for group in unique_groups])

    return robust_gesd, group_stabilities

class NeuralNetworkProblem(Problem):
    def __init__(self, X_train, y_train, X_test, y_test, sensitive_train, sensitive_test):
        super().__init__(n_var=3, n_obj=3, n_constr=0, 
                         xl=np.array([1e-5, 0.0,  5]),
                         xu=np.array([1e-1, 1.0,  50]))
        
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.sensitive_train = sensitive_train
        self.sensitive_test = sensitive_test
        
    def _evaluate(self, x, out, *args, **kwargs):
        n_points = x.shape[0]
        f = np.zeros((n_points, 3))
        
        for i in range(n_points):
            learning_rate = x[i, 0]
            threshold = x[i, 1]
            epoch = int(round(x[i, 2]))
            
            try:
                model = create_model(self.X_train.shape[1], learning_rate)
                model.fit(self.X_train, self.y_train, epochs=epoch, batch_size=32, verbose=0)
                
                y_pred_prob = model.predict(self.X_test, verbose=0).flatten()
                y_pred = (y_pred_prob >= threshold).astype(int)
                
                auc = roc_auc_score(self.y_test, y_pred_prob)
                dp_diff = abs(demographic_parity_difference(
                    self.y_test, 
                    y_pred, 
                    sensitive_features=self.sensitive_test
                ))
                
                # Calculate GESD (full implementation)
                gesd, _ = calculate_gesd(model, self.X_test, self.sensitive_test, self.X_train,
                                        num_perturbations=10,  
                                        sample_size=100)       
                
                f[i, 0] = -auc  # Minimize negative AUC (maximize AUC)
                f[i, 1] = dp_diff  # Minimize DP
                f[i, 2] = gesd  # Minimize GESD
                
                print(f"  Solution {i+1}/{n_points}: AUC={auc:.4f}, DP={dp_diff:.4f}, GESD={gesd:.4f}")
                
            except Exception as e:
                print(f"Error in solution {i+1}: {e}")
                f[i, 0] = -0.5
                f[i, 1] = 1.0
                f[i, 2] = 1.0
                
        out["F"] = f

def chebyshev_scalarization(F, weights, ideal_point, epsilon=1e-6):
    """
    Chebyshev (Tchebycheff) scalarization - guarantees Pareto optimality.
    
    Minimizes: max_j {w_j * |f_j(x) - z*_j|} + epsilon * sum_j w_j * |f_j(x) - z*_j|
    
    Parameters:
    -----------
    F : array, shape (n_solutions, n_objectives)
        Objective values (already in minimization form)
    weights : array, shape (n_objectives,)
        Weight vector (should sum to 1)
    ideal_point : array, shape (n_objectives,)
        Ideal/utopia point (best value for each objective)
    epsilon : float
        Augmentation parameter for uniqueness (typically 1e-6)
    
    Returns:
    --------
    scores : array, shape (n_solutions,)
        Chebyshev scalarization scores (lower is better)
    """
    # Normalize weights
    weights = weights / (np.sum(weights) + 1e-12)
    
    # Compute weighted distances from ideal point
    weighted_distances = np.abs(F - ideal_point) * weights
    
    # Chebyshev: max weighted distance + augmentation term
    max_weighted = np.max(weighted_distances, axis=1)
    augmentation = epsilon * np.sum(weighted_distances, axis=1)
    
    return max_weighted + augmentation

def adaptive_scalarization(auc, dp, gesd, 
                          w_auc=0.4, w_fairness=0.3, w_explain=0.3,
                          auc_target=0.75, dp_target=0.1, gesd_target=0.1):
    """
    Adaptive scalarization with achievement-based formulation.
    """
    # Normalize to [0, 1] where 1 is best
    norm_auc = auc
    norm_dp = max(0, 1 - dp / 0.5)
    norm_gesd = max(0, 1 - gesd / 0.5)
    
    # Achievement scalarization
    achievement_auc = max(0, (auc - auc_target) / (1 - auc_target))
    achievement_dp = max(0, (dp_target - dp) / dp_target) if dp <= dp_target else -(dp - dp_target) / dp_target
    achievement_gesd = max(0, (gesd_target - gesd) / gesd_target) if gesd <= gesd_target else -(gesd - gesd_target) / gesd_target
    
    # Adaptive weights
    adaptive_w_auc = w_auc * (1 + max(0, auc_target - auc))
    adaptive_w_fairness = w_fairness * (1 + max(0, dp - dp_target))
    adaptive_w_explain = w_explain * (1 + max(0, gesd - gesd_target))
    
    total_weight = adaptive_w_auc + adaptive_w_fairness + adaptive_w_explain
    adaptive_w_auc /= total_weight
    adaptive_w_fairness /= total_weight
    adaptive_w_explain /= total_weight
    
    # Combined objective
    objective = (
        0.5 * (adaptive_w_auc * norm_auc + adaptive_w_fairness * norm_dp + adaptive_w_explain * norm_gesd) +
        0.5 * (adaptive_w_auc * achievement_auc + adaptive_w_fairness * achievement_dp + adaptive_w_explain * achievement_gesd)
    )
    
    return objective

def hypervolume_contribution_selection(F, ref_point):
    """
    Select solution with highest hypervolume contribution.
    """
    hv_indicator = HV(ref_point=ref_point)
    total_hv = hv_indicator(F)
    
    contributions = []
    for i in range(len(F)):
        F_without_i = np.delete(F, i, axis=0)
        hv_without_i = hv_indicator(F_without_i)
        contribution = total_hv - hv_without_i
        contributions.append(contribution)
    
    best_idx = np.argmax(contributions)
    return best_idx, contributions

def elbow_method_selection(F, weights=None):
    """
    Elbow method: find the "knee point" where improvements plateau.
    """
    if weights is None:
        weights = np.ones(F.shape[1]) / F.shape[1]
    
    # Normalize objectives to [0, 1]
    F_norm = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0) + 1e-12)
    
    # Compute aggregate scores
    scores = np.dot(F_norm, weights)
    
    # Sort by aggregate score
    sorted_indices = np.argsort(scores)
    sorted_F = F_norm[sorted_indices]
    
    if len(sorted_F) < 3:
        return sorted_indices[len(sorted_indices)//2], np.zeros(len(F))
    
    # Compute distance from line connecting first and last points
    p1 = sorted_F[0]
    p2 = sorted_F[-1]
    
    distances = np.zeros(len(sorted_F))
    for i in range(len(sorted_F)):
        point = sorted_F[i]
        line_vec = p2 - p1
        point_vec = point - p1
        
        if F.shape[1] == 2:
            cross = line_vec[0] * point_vec[1] - line_vec[1] * point_vec[0]
            distances[i] = abs(cross) / (np.linalg.norm(line_vec) + 1e-12)
        else:
            projection = np.dot(point_vec, line_vec) / (np.dot(line_vec, line_vec) + 1e-12)
            projection = np.clip(projection, 0, 1)
            closest_point = p1 + projection * line_vec
            distances[i] = np.linalg.norm(point - closest_point)
    
    elbow_idx_sorted = np.argmax(distances)
    elbow_idx_original = sorted_indices[elbow_idx_sorted]
    
    distances_original = np.zeros(len(F))
    distances_original[sorted_indices] = distances
    
    return elbow_idx_original, distances_original

def select_best_solution_multi_criteria(Xs, Fs, weights=None, targets=None):
    """
    Select best solution using multiple criteria and compare results.
    """
    if weights is None:
        weights = {'auc': 0.4, 'fairness': 0.3, 'explainability': 0.3}
    
    if targets is None:
        targets = {'auc': 0.75, 'dp': 0.1, 'gesd': 0.1}
    
    n_solutions = len(Fs)
    results = {
        'chebyshev': {},
        'adaptive': {},
        'hypervolume': {},
        'elbow': {}
    }
    
    # Prepare data for different methods
    # Fs format: [AUC (positive), DP (minimize), GESD (minimize)]
    Fs_min = np.column_stack([1 - Fs[:, 0], Fs[:, 1], Fs[:, 2]])  # All objectives in minimization form
    
    print("\n" + "="*80)
    print("MULTI-CRITERIA SOLUTION SELECTION")
    print("="*80)
    
    # ==================== METHOD 1: CHEBYSHEV SCALARIZATION ====================
    print("\n1. CHEBYSHEV SCALARIZATION")
    print("-" * 80)
    
    ideal_point = np.min(Fs_min, axis=0)
    w_cheby = np.array([weights['auc'], weights['fairness'], weights['explainability']])
    
    cheby_scores = chebyshev_scalarization(Fs_min, w_cheby, ideal_point)
    cheby_idx = np.argmin(cheby_scores)
    
    results['chebyshev']['index'] = cheby_idx
    results['chebyshev']['score'] = cheby_scores[cheby_idx]
    results['chebyshev']['params'] = Xs[cheby_idx]
    results['chebyshev']['metrics'] = Fs[cheby_idx]
    
    print(f"Selected Solution: #{cheby_idx + 1}")
    print(f"  AUC: {Fs[cheby_idx, 0]:.4f}")
    print(f"  DP: {Fs[cheby_idx, 1]:.4f}")
    print(f"  GESD: {Fs[cheby_idx, 2]:.4f}")
    print(f"  Chebyshev Score: {cheby_scores[cheby_idx]:.6f}")
    
    # ==================== METHOD 2: ADAPTIVE SCALARIZATION ====================
    print("\n2. ADAPTIVE SCALARIZATION")
    print("-" * 80)
    
    adaptive_scores = []
    for i in range(n_solutions):
        score = adaptive_scalarization(
            Fs[i, 0], Fs[i, 1], Fs[i, 2],
            w_auc=weights['auc'],
            w_fairness=weights['fairness'],
            w_explain=weights['explainability'],
            auc_target=targets['auc'],
            dp_target=targets['dp'],
            gesd_target=targets['gesd']
        )
        adaptive_scores.append(score)
    
    adaptive_scores = np.array(adaptive_scores)
    adaptive_idx = np.argmax(adaptive_scores)
    
    results['adaptive']['index'] = adaptive_idx
    results['adaptive']['score'] = adaptive_scores[adaptive_idx]
    results['adaptive']['params'] = Xs[adaptive_idx]
    results['adaptive']['metrics'] = Fs[adaptive_idx]
    
    print(f"Selected Solution: #{adaptive_idx + 1}")
    print(f"  AUC: {Fs[adaptive_idx, 0]:.4f}")
    print(f"  DP: {Fs[adaptive_idx, 1]:.4f}")
    print(f"  GESD: {Fs[adaptive_idx, 2]:.4f}")
    print(f"  Adaptive Score: {adaptive_scores[adaptive_idx]:.6f}")
    
    # ==================== METHOD 3: HYPERVOLUME CONTRIBUTION ====================
    print("\n3. HYPERVOLUME CONTRIBUTION")
    print("-" * 80)
    
    ref_point = np.max(Fs_min, axis=0) + 0.1
    hv_idx, hv_contributions = hypervolume_contribution_selection(Fs_min, ref_point)
    
    results['hypervolume']['index'] = hv_idx
    results['hypervolume']['contribution'] = hv_contributions[hv_idx]
    results['hypervolume']['params'] = Xs[hv_idx]
    results['hypervolume']['metrics'] = Fs[hv_idx]
    
    print(f"Selected Solution: #{hv_idx + 1}")
    print(f"  AUC: {Fs[hv_idx, 0]:.4f}")
    print(f"  DP: {Fs[hv_idx, 1]:.4f}")
    print(f"  GESD: {Fs[hv_idx, 2]:.4f}")
    print(f"  HV Contribution: {hv_contributions[hv_idx]:.6f}")
    
    # ==================== METHOD 4: ELBOW METHOD ====================
    print("\n4. ELBOW METHOD (Knee Point)")
    print("-" * 80)
    
    w_elbow = np.array([weights['auc'], weights['fairness'], weights['explainability']])
    elbow_idx, elbow_distances = elbow_method_selection(Fs_min, w_elbow)
    
    results['elbow']['index'] = elbow_idx
    results['elbow']['distance'] = elbow_distances[elbow_idx]
    results['elbow']['params'] = Xs[elbow_idx]
    results['elbow']['metrics'] = Fs[elbow_idx]
    
    print(f"Selected Solution: #{elbow_idx + 1}")
    print(f"  AUC: {Fs[elbow_idx, 0]:.4f}")
    print(f"  DP: {Fs[elbow_idx, 1]:.4f}")
    print(f"  GESD: {Fs[elbow_idx, 2]:.4f}")
    print(f"  Distance from Line: {elbow_distances[elbow_idx]:.6f}")
    
    # ==================== CONSENSUS ANALYSIS ====================
    print("\n" + "="*80)
    print("CONSENSUS ANALYSIS")
    print("="*80)
    
    selected_indices = {
        'Chebyshev': cheby_idx,
        'Adaptive': adaptive_idx,
        'Hypervolume': hv_idx,
        'Elbow': elbow_idx
    }
    
    from collections import Counter
    index_counts = Counter(selected_indices.values())
    
    print("\nSolution Selection Frequency:")
    for idx, count in index_counts.most_common():
        print(f"  Solution #{idx + 1}: selected by {count}/4 methods")
        methods_selecting = [name for name, sel_idx in selected_indices.items() if sel_idx == idx]
        print(f"    Methods: {', '.join(methods_selecting)}")
    
    consensus_idx = index_counts.most_common(1)[0][0]
    consensus_count = index_counts.most_common(1)[0][1]
    
    print(f"\n{'*'*80}")
    if consensus_count >= 3:
        print(f"STRONG CONSENSUS: Solution #{consensus_idx + 1} selected by {consensus_count}/4 methods")
    elif consensus_count == 2:
        print(f"MODERATE CONSENSUS: Solution #{consensus_idx + 1} selected by {consensus_count}/4 methods")
    else:
        print(f"NO CLEAR CONSENSUS: All methods selected different solutions")
    print(f"{'*'*80}")
    
    results['consensus'] = {
        'index': consensus_idx,
        'count': consensus_count,
        'params': Xs[consensus_idx],
        'metrics': Fs[consensus_idx],
        'agreement': consensus_count / 4.0
    }
    
    print("\nPairwise Metric Distances Between Selected Solutions:")
    methods = list(selected_indices.keys())
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            idx_i = selected_indices[methods[i]]
            idx_j = selected_indices[methods[j]]
            dist = np.linalg.norm(Fs[idx_i] - Fs[idx_j])
            print(f"  {methods[i]} vs {methods[j]}: {dist:.4f}")
    
    return results

def visualize_multi_criteria_selection(Fs, results, save_path='results/multi_criteria_selection.png'):
    """Visualize the solutions selected by different methods."""
    fig = plt.figure(figsize=(18, 12))
    
    # 3D scatter plot
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.scatter(Fs[:, 0], Fs[:, 1], Fs[:, 2], c='black', s=50, alpha=0.3, label='All Solutions')
    
    colors = {'chebyshev': 'blue', 'adaptive': 'green', 'hypervolume': 'red', 'elbow': 'orange'}
    markers = {'chebyshev': 'o', 'adaptive': 's', 'hypervolume': '^', 'elbow': 'D'}
    
    for method, color in colors.items():
        idx = results[method]['index']
        ax1.scatter([Fs[idx, 0]], [Fs[idx, 1]], [Fs[idx, 2]], 
                   c=color, s=300, marker=markers[method], edgecolors='black', linewidths=2,
                   label=f'{method.capitalize()}', zorder=10)
    
    ax1.set_xlabel('AUC (maximize)', fontsize=10)
    ax1.set_ylabel('DP (minimize)', fontsize=10)
    ax1.set_zlabel('GESD (minimize)', fontsize=10)
    ax1.set_title('3D Objective Space', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=8)
    
    # 2D projections
    projections = [
        (0, 1, 'AUC', 'DP', 2),
        (0, 2, 'AUC', 'GESD', 3),
        (1, 2, 'DP', 'GESD', 4)
    ]
    
    for dim1, dim2, label1, label2, subplot_idx in projections:
        ax = fig.add_subplot(2, 3, subplot_idx)
        ax.scatter(Fs[:, dim1], Fs[:, dim2], c='black', s=50, alpha=0.3)
        
        for method, color in colors.items():
            idx = results[method]['index']
            ax.scatter([Fs[idx, dim1]], [Fs[idx, dim2]], 
                      c=color, s=200, marker=markers[method], edgecolors='black', linewidths=2,
                      label=method.capitalize(), zorder=10)
        
        ax.set_xlabel(label1, fontsize=10)
        ax.set_ylabel(label2, fontsize=10)
        ax.set_title(f'{label1} vs {label2}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    
    # Bar chart comparing metrics
    ax5 = fig.add_subplot(2, 3, 5)
    methods_list = list(colors.keys())
    x = np.arange(len(methods_list))
    width = 0.25
    
    aucs = [results[m]['metrics'][0] for m in methods_list]
    dps = [results[m]['metrics'][1] for m in methods_list]
    gesds = [results[m]['metrics'][2] for m in methods_list]
    
    ax5.bar(x - width, aucs, width, label='AUC', color='skyblue')
    ax5.bar(x, dps, width, label='DP', color='salmon')
    ax5.bar(x + width, gesds, width, label='GESD', color='purple')
    
    ax5.set_xlabel('Selection Method', fontsize=10)
    ax5.set_ylabel('Metric Value', fontsize=10)
    ax5.set_title('Metrics Comparison', fontsize=11, fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels([m.capitalize() for m in methods_list], rotation=45, ha='right')
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Consensus analysis
    ax6 = fig.add_subplot(2, 3, 6)
    consensus_data = []
    unique_indices = list(set([results[m]['index'] for m in methods_list]))
    
    for idx in unique_indices:
        count = sum(1 for m in methods_list if results[m]['index'] == idx)
        consensus_data.append((f"Sol #{idx+1}", count))
    
    consensus_data.sort(key=lambda x: x[1], reverse=True)
    labels, counts = zip(*consensus_data) if consensus_data else ([], [])
    
    bars = ax6.barh(labels, counts, color='steelblue')
    ax6.set_xlabel('Number of Methods Selecting', fontsize=10)
    ax6.set_title('Consensus Analysis', fontsize=11, fontweight='bold')
    ax6.set_xlim(0, 4.5)
    ax6.grid(True, alpha=0.3, axis='x')
    
    # Add value labels on bars
    for bar in bars:
        width = bar.get_width()
        ax6.text(width + 0.1, bar.get_y() + bar.get_height()/2, 
                f'{int(width)}/4', ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nVisualization saved to: {save_path}")

def main():
    set_random_seeds(42)
    
    # Load and preprocess data
    print("Loading bail dataset...")
    data = pd.read_csv("bail.csv")
    
    categorical_features = data.select_dtypes(include=['object', 'bool'])
    for col in categorical_features:
        le = LabelEncoder()
        data[col] = data[col].fillna('missing')
        data[col] = le.fit_transform(data[col])
    
    X = data.drop(['MALE', 'RECID'], axis=1).values
    y = data['RECID'].values
    sensitive_attr = data['WHITE'].values
    
    # Train-test split
    X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
        X, y, sensitive_attr, test_size=0.3, random_state=42, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Create problem instance
    problem = NeuralNetworkProblem(X_train, y_train, X_test, y_test, sens_train, sens_test)
    
    # Configure NSGA-II algorithm
    algorithm = NSGA2(
        pop_size=20,  # Reduced for faster execution with full GESD
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True
    )
    
    print("\n" + "="*80)
    print("NSGA-II MULTI-OBJECTIVE OPTIMIZATION WITH GESD")
    print("="*80)
    print("Objectives:")
    print("  1. Maximize AUC (Utility)")
    print("  2. Minimize Demographic Parity (Fairness)")
    print("  3. Minimize GESD (Explainability)")
    print("="*80)
    print("\nStarting optimization...")
    print("Note: This will take longer due to full GESD calculation (SHAP + LIME)")
    
    termination = MaximumGenerationTermination(10)  # Reduced generations for speed
    optimization_results = minimize(problem, algorithm, termination, verbose=True, seed=42)
    
    Xs = optimization_results.X
    Fs = optimization_results.F
    Fs[:, 0] = -Fs[:, 0]  # Convert AUC back to positive
    
    print("\n" + "="*80)
    print(f"NSGA-II completed: {len(Xs)} Pareto-optimal solutions found")
    print("="*80)
    
    # Print all Pareto solutions
    print("\nPareto Optimal Solutions:")
    for i in range(len(Xs)):
        print(f"\nSolution {i+1}:")
        print(f"  Parameters:")
        print(f"    Learning Rate: {Xs[i, 0]:.6f}")
        print(f"    Threshold: {Xs[i, 1]:.4f}")
        print(f"    Epochs: {int(round(Xs[i, 2]))}")
        print(f"  Metrics:")
        print(f"    AUC: {Fs[i, 0]:.4f}")
        print(f"    DP: {Fs[i, 1]:.4f}")
        print(f"    GESD: {Fs[i, 2]:.4f}")
    
    # Multi-criteria selection
    weights = {'auc': 0.4, 'fairness': 0.3, 'explainability': 0.3}
    targets = {'auc': 0.75, 'dp': 0.1, 'gesd': 0.1}
    
    selection_results = select_best_solution_multi_criteria(Xs, Fs, weights, targets)
    
    # Visualize results
    visualize_multi_criteria_selection(Fs, selection_results)
    
    # Determine final recommended solution
    consensus_idx = selection_results['consensus']['index']
    consensus_agreement = selection_results['consensus']['agreement']
    
    print("\n" + "="*80)
    print("FINAL RECOMMENDATION")
    print("="*80)
    
    if consensus_agreement >= 0.75:
        print(f"✓ STRONG CONSENSUS (agreement: {consensus_agreement:.0%})")
        print(f"  Recommended: Solution #{consensus_idx + 1}")
        final_idx = consensus_idx
        selection_method = "Consensus"
    elif consensus_agreement >= 0.5:
        print(f"⚠ MODERATE CONSENSUS (agreement: {consensus_agreement:.0%})")
        print(f"  Recommended: Solution #{consensus_idx + 1}")
        print(f"  Note: Consider reviewing alternative solutions")
        final_idx = consensus_idx
        selection_method = "Consensus"
    else:
        print(f"⚠ NO CLEAR CONSENSUS (agreement: {consensus_agreement:.0%})")
        print(f"  Methods disagree significantly. Using Chebyshev as tiebreaker.")
        print(f"  Rationale: Chebyshev is theoretically guaranteed to be Pareto-optimal")
        final_idx = selection_results['chebyshev']['index']
        selection_method = "Chebyshev (Tiebreaker)"
    
    final_params = Xs[final_idx]
    final_metrics = Fs[final_idx]
    
    print(f"\nSelected Solution #{final_idx + 1} Details:")
    print(f"  Selection Method: {selection_method}")
    print(f"  Learning Rate: {final_params[0]:.6f}")
    print(f"  Threshold: {final_params[1]:.4f}")
    print(f"  Epochs: {int(round(final_params[2]))}")
    print(f"\n  Performance:")
    print(f"    AUC: {final_metrics[0]:.4f}")
    print(f"    Demographic Parity: {final_metrics[1]:.4f}")
    print(f"    GESD: {final_metrics[2]:.4f}")
    
    # Train final model with selected parameters
    print("\n" + "="*80)
    print("TRAINING FINAL MODEL")
    print("="*80)
    
    final_model = create_model(
        X_train.shape[1], 
        final_params[0],
        l2_reg=0.01,
        dropout_rate=0.2
    )
    
    final_epochs = int(round(final_params[4]))
    print(f"Training with {final_epochs} epochs...")
    final_model.fit(X_train, y_train, epochs=final_epochs, batch_size=32, verbose=1)
    
    # Final evaluation with full GESD calculation
    print("\n" + "="*80)
    print("FINAL MODEL EVALUATION")
    print("="*80)
    
    y_pred_prob = final_model.predict(X_test, verbose=0).flatten()
    y_pred = (y_pred_prob >= final_params[1]).astype(int)
    
    final_auc = roc_auc_score(y_test, y_pred_prob)
    final_dp = abs(demographic_parity_difference(y_test, y_pred, sensitive_features=sens_test))
    final_eod = abs(equalized_odds_difference(y_test, y_pred, sensitive_features=sens_test))
    final_f1 = f1_score(y_test, y_pred)
    
    # Calculate final GESD with more perturbations for accurate assessment
    print("\nCalculating final GESD (this may take a moment)...")
    final_gesd, group_stabilities = calculate_gesd(
        final_model, X_test, sens_test, X_train,
        num_perturbations=15,  # More perturbations for final evaluation
        sample_size=200        # Larger sample for final evaluation
    )
    
    print("\nPerformance Metrics:")
    print(f"  AUC: {final_auc:.4f}")
    print(f"  F1 Score: {final_f1:.4f}")
    print(f"  Demographic Parity: {final_dp:.4f}")
    print(f"  Equalized Odds: {final_eod:.4f}")
    print(f"\nExplainability Metrics:")
    print(f"  GESD: {final_gesd:.4f}")
    print(f"  Group Stabilities:")
    for group, stability in group_stabilities.items():
        print(f"    Group {group}: {stability:.4f}")
    
    # Save comprehensive results
    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)
    
    # Save selection comparison
    comparison_df = pd.DataFrame({
        'Method': ['Chebyshev', 'Adaptive', 'Hypervolume', 'Elbow', 'Consensus'],
        'Selected_Solution': [
            selection_results['chebyshev']['index'] + 1,
            selection_results['adaptive']['index'] + 1,
            selection_results['hypervolume']['index'] + 1,
            selection_results['elbow']['index'] + 1,
            selection_results['consensus']['index'] + 1
        ],
        'AUC': [
            selection_results['chebyshev']['metrics'][0],
            selection_results['adaptive']['metrics'][0],
            selection_results['hypervolume']['metrics'][0],
            selection_results['elbow']['metrics'][0],
            selection_results['consensus']['metrics'][0]
        ],
        'DP': [
            selection_results['chebyshev']['metrics'][1],
            selection_results['adaptive']['metrics'][1],
            selection_results['hypervolume']['metrics'][1],
            selection_results['elbow']['metrics'][1],
            selection_results['consensus']['metrics'][1]
        ],
        'GESD': [
            selection_results['chebyshev']['metrics'][2],
            selection_results['adaptive']['metrics'][2],
            selection_results['hypervolume']['metrics'][2],
            selection_results['elbow']['metrics'][2],
            selection_results['consensus']['metrics'][2]
        ]
    })
    comparison_df.to_csv('results/selection_methods_comparison.csv', index=False)
    
    # Save all Pareto solutions
    pareto_df = pd.DataFrame({
        'Solution': range(1, len(Xs) + 1),
        'Learning_Rate': Xs[:, 0],
        'Threshold': Xs[:, 1],
        'Epochs': [int(round(x)) for x in Xs[:, 2]],
        'AUC': Fs[:, 0],
        'DP': Fs[:, 1],
        'GESD': Fs[:, 2]
    })
    pareto_df.to_csv('results/pareto_solutions.csv', index=False)
    
    # Save final metrics
    with open("results/final_metrics.txt", "w") as f:
        f.write("="*80 + "\n")
        f.write("MULTI-CRITERIA SOLUTION SELECTION WITH GESD\n")
        f.write("="*80 + "\n\n")
        
        f.write("OBJECTIVES:\n")
        f.write("  1. Utility: AUC (maximize)\n")
        f.write("  2. Fairness: Demographic Parity (minimize)\n")
        f.write("  3. Explainability: GESD - Group Explanation Stability Disparity (minimize)\n\n")
        
        f.write("SELECTION METHODS COMPARISON:\n")
        f.write("-" * 80 + "\n")
        for method in ['chebyshev', 'adaptive', 'hypervolume', 'elbow']:
            idx = selection_results[method]['index']
            f.write(f"\n{method.upper()}:\n")
            f.write(f"  Selected: Solution #{idx + 1}\n")
            f.write(f"  AUC: {selection_results[method]['metrics'][0]:.4f}\n")
            f.write(f"  DP: {selection_results[method]['metrics'][1]:.4f}\n")
            f.write(f"  GESD: {selection_results[method]['metrics'][2]:.4f}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("CONSENSUS ANALYSIS:\n")
        f.write("="*80 + "\n")
        f.write(f"Agreement Level: {consensus_agreement:.0%}\n")
        f.write(f"Consensus Solution: #{consensus_idx + 1}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("FINAL RECOMMENDED SOLUTION:\n")
        f.write("="*80 + "\n")
        f.write(f"Selection Method: {selection_method}\n")
        f.write(f"Solution Number: #{final_idx + 1}\n")
        f.write(f"\nHyperparameters:\n")
        f.write(f"  Learning Rate: {final_params[0]:.6f}\n")
        f.write(f"  Threshold: {final_params[1]:.4f}\n")
        f.write(f"  Epochs: {int(round(final_params[2]))}\n")
        f.write(f"\nPerformance Metrics:\n")
        f.write(f"  AUC: {final_auc:.4f}\n")
        f.write(f"  F1 Score: {final_f1:.4f}\n")
        f.write(f"  Demographic Parity: {final_dp:.4f}\n")
        f.write(f"  Equalized Odds: {final_eod:.4f}\n")
        f.write(f"\nExplainability Metrics:\n")
        f.write(f"  GESD: {final_gesd:.4f}\n")
        f.write(f"  Group Stabilities:\n")
        for group, stability in group_stabilities.items():
            f.write(f"    Group {group}: {stability:.4f}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("METHODOLOGY NOTES:\n")
        f.write("="*80 + "\n")
        f.write("GESD (Group Explanation Stability Disparity):\n")
        f.write("  - Measures disparity in explanation stability across protected groups\n")
        f.write("  - Uses ensemble of SHAP and LIME explanations\n")
        f.write("  - Perturbation-based stability assessment\n")
        f.write("  - Lower GESD indicates more equitable explainability\n\n")
        f.write("Selection Methods:\n")
        f.write("  1. CHEBYSHEV: Theoretically guaranteed Pareto-optimal\n")
        f.write("  2. ADAPTIVE: Context-aware weighting with achievement scalarization\n")
        f.write("  3. HYPERVOLUME: Set coverage measure, diversity-focused\n")
        f.write("  4. ELBOW: Knee point detection, balanced trade-off\n\n")
        f.write("Consensus indicates robustness across different theoretical frameworks.\n")
        f.write("Strong consensus (≥75% agreement) provides high confidence.\n")
        f.write("Moderate consensus (≥50% agreement) suggests reviewing alternatives.\n")
        f.write("No consensus (<50% agreement) triggers Chebyshev tiebreaker.\n")
    
    print("\nFiles generated:")
    print("  - results/selection_methods_comparison.csv")
    print("  - results/pareto_solutions.csv")
    print("  - results/final_metrics.txt")
    print("  - results/multi_criteria_selection.png")
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total Pareto solutions: {len(Xs)}")
    print(f"Selection agreement: {consensus_agreement:.0%}")
    print(f"Final solution: #{final_idx + 1}")
    print(f"Method: {selection_method}")
    print(f"\nFinal Metrics:")
    print(f"  AUC: {final_auc:.4f}")
    print(f"  DP: {final_dp:.4f}")
    print(f"  GESD: {final_gesd:.4f}")
    print(f"  EOD: {final_eod:.4f}")
    print(f"  F1: {final_f1:.4f}")
    
    if consensus_agreement >= 0.75:
        print("\n✓ High confidence: Multiple methods converged on similar solution")
    elif consensus_agreement >= 0.5:
        print("\n⚠ Moderate confidence: Consider context-specific factors for final choice")
    else:
        print("\n⚠ Low consensus: Methods diverge. Chebyshev selected as theoretically sound default")
        print("  Recommendation: Review all candidate solutions based on domain requirements")
    
    print("\n" + "="*80)
    print("OPTIMIZATION COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()