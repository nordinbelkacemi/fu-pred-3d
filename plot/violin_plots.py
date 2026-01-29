"""
Box plot generation for metrics comparison.

Usage:
    python -m plot.violin_plots --metrics_csv /path/to/metrics.csv --output_dir /path/to/output
"""

import argparse
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from matplotlib.patches import Patch


def style_box_parts_with_mean_display(ax, data, positions, colors, decimal_places=3):
    """Helper function to create styled box plots with mean value display"""
    bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                    showmeans=True, meanline=True)

    # Style box parts
    for j, box in enumerate(bp['boxes']):
        box.set_facecolor(colors[j % len(colors)])
        box.set_alpha(0.85)
        box.set_edgecolor('black')
        box.set_linewidth(1.5)

    for whisker in bp['whiskers']:
        whisker.set_color('black')
        whisker.set_linewidth(1.2)
    for cap in bp['caps']:
        cap.set_color('black')
        cap.set_linewidth(1.2)
    for median in bp['medians']:
        median.set_color('white')
        median.set_linewidth(2)
    for mean in bp['means']:
        mean.set_color('black')
        mean.set_linewidth(1.5)
        mean.set_linestyle('--')
    for flier in bp['fliers']:
        flier.set(marker='o', markerfacecolor='gray', alpha=0.5, markersize=4)

    # Add mean value text
    for j, dataset in enumerate(data):
        mean_val = np.mean(dataset)
        pos = positions[j]

        # Calculate vertical offset based on data range for better positioning
        data_range = np.max(dataset) - np.min(dataset)
        vertical_offset = data_range * 0.02  # 2% of data range

        # Add mean value text closer to center
        ax.text(pos+0.1, mean_val + vertical_offset, f'{mean_val:.{decimal_places}f}', 
                ha='center', va='bottom', fontweight='bold', 
                fontsize=18, color='black',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.95, 
                         edgecolor='black', linewidth=1))


def bin_data_by_time(df, metric, bin_edges):
    """Bin data by follow-up time."""
    binned_data = []
    for i in range(len(bin_edges) - 1):
        mask = (df['fu_time'] >= bin_edges[i]) & (df['fu_time'] < bin_edges[i+1])
        if i == len(bin_edges) - 2:
            mask = (df['fu_time'] >= bin_edges[i]) & (df['fu_time'] <= bin_edges[i+1])
        binned_data.append(df[mask][metric].values)
    return binned_data


def plot_metrics_by_time(
    metrics_df: pd.DataFrame,
    metric_names: list[str],
    output_path: str,
    title: str = "Metrics by Follow-up Time",
    color: str = '#1E3A8A',
):
    """
    Create box plots of metrics binned by follow-up time.
    
    Args:
        metrics_df: DataFrame with metrics and fu_time column (excluding mean/std rows).
        metric_names: List of metric column names to plot.
        output_path: Path to save the figure.
        title: Figure title.
        color: Color for the box plots.
    """
    # Set style for nicer plots
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # Remove mean/std rows if present
    metrics_df = metrics_df[metrics_df['pred_path'] != 'mean']
    metrics_df = metrics_df[metrics_df['pred_path'] != 'std']
    
    # Automatic binning by fu_time
    all_fu_times = metrics_df['fu_time'].values
    n_bins = min(4, max(3, len(all_fu_times) // 50))
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(all_fu_times, quantiles)
    bin_edges = np.unique(bin_edges.astype(int))
    
    # Create bin labels
    bin_labels = []
    for i in range(len(bin_edges) - 1):
        bin_labels.append(f"{bin_edges[i]}-{bin_edges[i+1]-1}")
    
    n_metrics = len(metric_names)
    fig, axes = plt.subplots(1, n_metrics, figsize=(7 * n_metrics, 8))
    if n_metrics == 1:
        axes = [axes]
    
    fig.patch.set_facecolor('white')
    fig.suptitle(title, fontsize=20, fontweight='bold', y=0.98)
    
    for i, metric in enumerate(metric_names):
        binned_data = bin_data_by_time(metrics_df, metric, bin_edges)
        
        # Filter out empty bins
        valid_bins = [(j, data) for j, data in enumerate(binned_data) if len(data) > 0]
        if not valid_bins:
            continue
            
        valid_indices, valid_data = zip(*valid_bins)
        valid_labels = [bin_labels[j] for j in valid_indices]
        
        spacing = 2.0
        positions = np.arange(len(valid_data)) * spacing + 0.75
        
        # Plot box plots
        bp = axes[i].boxplot(valid_data, positions=positions, widths=0.8,
                             patch_artist=True, showmeans=True, meanline=True)
        for box in bp['boxes']:
            box.set_facecolor(color)
            box.set_alpha(0.85)
            box.set_edgecolor('black')
            box.set_linewidth(1.5)
        
        # Style elements
        for whisker in bp['whiskers']:
            whisker.set_color('black')
            whisker.set_linewidth(1.2)
        for cap in bp['caps']:
            cap.set_color('black')
            cap.set_linewidth(1.2)
        for median in bp['medians']:
            median.set_color('white')
            median.set_linewidth(2)
        for mean in bp['means']:
            mean.set_color('black')
            mean.set_linewidth(1.5)
            mean.set_linestyle('--')
        for flier in bp['fliers']:
            flier.set(marker='o', markerfacecolor='gray', alpha=0.5, markersize=4)
        
        axes[i].set_title(metric.upper().replace('_', ' '), fontweight='bold', fontsize=16, pad=20)
        axes[i].set_xticks(positions)
        axes[i].set_xticklabels(valid_labels, rotation=0, fontsize=14, fontweight='bold')
        axes[i].set_xlabel('Days after treatment', fontsize=14, fontweight='bold', labelpad=10)
        axes[i].tick_params(axis='y', labelsize=14)
        axes[i].grid(True, alpha=0.4, linewidth=0.8)
        axes[i].set_facecolor('white')
        axes[i].spines['top'].set_visible(False)
        axes[i].spines['right'].set_visible(False)
        axes[i].spines['left'].set_linewidth(1.2)
        axes[i].spines['bottom'].set_linewidth(1.2)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved plot to {output_path}")


def plot_dice_by_time(metrics_df: pd.DataFrame, output_dir: str, color: str = '#1E3A8A'):
    """Plot Dice metrics by follow-up time."""
    dice_metrics = ['dice_csf', 'dice_gm', 'dice_wm']
    available_metrics = [m for m in dice_metrics if m in metrics_df.columns]
    
    if not available_metrics:
        print("No Dice metrics found in DataFrame")
        return
    
    output_path = Path(output_dir) / 'dice_by_time.png'
    plot_metrics_by_time(
        metrics_df=metrics_df,
        metric_names=available_metrics,
        output_path=str(output_path),
        title='Dice Coefficient by Follow-up Time',
        color=color,
    )


def plot_image_quality_by_time(metrics_df: pd.DataFrame, output_dir: str, color: str = '#1E3A8A'):
    """Plot image quality metrics by follow-up time."""
    quality_metrics = ['mse', 'psnr', 'ssim']
    available_metrics = [m for m in quality_metrics if m in metrics_df.columns]
    
    if not available_metrics:
        print("No image quality metrics found in DataFrame")
        return
    
    output_path = Path(output_dir) / 'image_quality_by_time.png'
    plot_metrics_by_time(
        metrics_df=metrics_df,
        metric_names=available_metrics,
        output_path=str(output_path),
        title='Image Quality Metrics by Follow-up Time',
        color=color,
    )


def plot_all_metrics_summary(metrics_df: pd.DataFrame, output_dir: str, color: str = '#1E3A8A'):
    """Plot summary box plots for all metrics (not binned by time)."""
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # Remove mean/std rows if present
    metrics_df = metrics_df[metrics_df['pred_path'] != 'mean']
    metrics_df = metrics_df[metrics_df['pred_path'] != 'std']
    
    # Get all numeric columns except fu_time and pred_path
    metric_cols = [c for c in metrics_df.columns if c not in ['pred_path', 'fu_time'] 
                   and metrics_df[c].dtype in ['float64', 'int64']]
    
    if not metric_cols:
        print("No metric columns found")
        return
    
    n_metrics = len(metric_cols)
    n_cols = min(4, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    fig.patch.set_facecolor('white')
    fig.suptitle('Metrics Summary', fontsize=20, fontweight='bold', y=1.02)
    
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    for idx, metric in enumerate(metric_cols):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]
        
        data = metrics_df[metric].dropna().values
        if len(data) == 0:
            continue
        
        bp = ax.boxplot([data], positions=[1], widths=0.6, 
                        patch_artist=True, showmeans=True, meanline=True)
        
        for box in bp['boxes']:
            box.set_facecolor(color)
            box.set_alpha(0.85)
            box.set_edgecolor('black')
            box.set_linewidth(1.5)
        
        for whisker in bp['whiskers']:
            whisker.set_color('black')
            whisker.set_linewidth(1.2)
        for cap in bp['caps']:
            cap.set_color('black')
            cap.set_linewidth(1.2)
        for median in bp['medians']:
            median.set_color('white')
            median.set_linewidth(2)
        for mean in bp['means']:
            mean.set_color('black')
            mean.set_linewidth(1.5)
            mean.set_linestyle('--')
        for flier in bp['fliers']:
            flier.set(marker='o', markerfacecolor='gray', alpha=0.5, markersize=4)
        
        mean_val = np.mean(data)
        ax.text(1, mean_val, f'{mean_val:.4f}', ha='center', va='bottom', 
                fontweight='bold', fontsize=12, color='black',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
        
        ax.set_title(metric.upper().replace('_', ' '), fontweight='bold', fontsize=12)
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=10)
        ax.grid(True, alpha=0.4)
        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # Hide unused axes
    for idx in range(n_metrics, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].set_visible(False)
    
    plt.tight_layout()
    output_path = Path(output_dir) / 'metrics_summary.png'
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved summary plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate box plots from metrics CSV')
    parser.add_argument('--metrics_csv', type=str, required=True, help='Path to metrics CSV file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for plots')
    parser.add_argument('--color', type=str, default='#1E3A8A', help='Color for box plots')
    args = parser.parse_args()
    
    # Read metrics
    metrics_df = pd.read_csv(args.metrics_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate all plots
    plot_all_metrics_summary(metrics_df, str(output_dir), args.color)
    
    if 'fu_time' in metrics_df.columns:
        plot_dice_by_time(metrics_df, str(output_dir), args.color)
        plot_image_quality_by_time(metrics_df, str(output_dir), args.color)
    else:
        print("Warning: fu_time column not found, skipping time-based plots")


if __name__ == '__main__':
    main()
