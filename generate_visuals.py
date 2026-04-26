import matplotlib.pyplot as plt
import numpy as np

# Set global font size for presentation suitability
plt.rcParams.update({'font.size': 14})

# Visual 1: Bar Chart for Lap Time RMSE Comparison
categories = ['Physics-Based Models', 'Pure Machine Learning Models', 'Proposed Physics-Informed Method']
rmse_values = [0.42, 0.28, 0.15]  # Example values as specified
colors = ['lightgray', 'lightgray', 'darkblue']  # Neutral for baselines, accent for proposed

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(categories, rmse_values, color=colors, width=0.6)

# Add value labels on bars
for bar, value in zip(bars, rmse_values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{value:.2f}',
            ha='center', va='bottom', fontsize=16, fontweight='bold')

# Styling
ax.set_ylabel('Lap Time RMSE (seconds)', fontsize=16)
ax.set_title('Comparison of Lap Time RMSE Across Methods', fontsize=18, fontweight='bold')
ax.set_ylim(0, max(rmse_values) * 1.2)  # Add some space at top
ax.grid(axis='y', linestyle='--', alpha=0.5)  # Minimal grid
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Rotate x-axis labels if needed for readability
plt.xticks(rotation=15, ha='right')

plt.tight_layout()
plt.savefig('rmse_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# Visual 2: Radar Chart for Qualitative Comparison
metrics = ['Interpretability', 'Predictive Accuracy', 'Physical Consistency', 'Real-Time Feasibility', 'Robustness']
physics_based_scores = [3, 2, 5, 4, 3]  # Normalized scores 0-5
pure_ml_scores = [1, 4, 1, 2, 2]
proposed_scores = [4, 5, 5, 5, 5]

# Prepare data for radar plot
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]  # Close the loop

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))

# Plot each method
methods = ['Physics-Based Models', 'Pure ML Models', 'Proposed Method']
scores_list = [physics_based_scores, pure_ml_scores, proposed_scores]
colors_radar = ['gray', 'blue', 'red']  # Gray for baselines, red for emphasis on proposed
linewidths = [1, 1, 3]  # Thicker line for proposed

for method, scores, color, lw in zip(methods, scores_list, colors_radar, linewidths):
    scores_closed = scores + scores[:1]  # Close the loop
    ax.plot(angles, scores_closed, 'o-', linewidth=lw, color=color, label=method, markersize=6)

# Styling
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=12)
ax.set_ylim(0, 5.5)  # Scale to 0-5
ax.yaxis.set_ticklabels([])  # Remove radial labels for cleanliness
ax.grid(True, linestyle='--', alpha=0.3)  # Thin grid lines
ax.set_title('Qualitative Comparison of Methods', fontsize=16, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0), fontsize=12)

plt.tight_layout()
plt.savefig('method_comparison_radar.png', dpi=300, bbox_inches='tight')
plt.close()

print("Visuals generated successfully: rmse_comparison.png and method_comparison_radar.png")