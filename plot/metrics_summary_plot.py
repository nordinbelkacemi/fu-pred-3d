"""
Box plot generation for metrics comparison.

Usage:
    python -m plot.metrics_summary_plot --metrics_csv /path/to/metrics.csv --output_dir /path/to/output
"""

import argparse
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path


def style_boxplot(bp, color: str = '#1E3A8A'):
    """Apply consistent styling to a boxplot."""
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


def style_axis(ax):
    """Apply consistent styling to an axis."""
    ax.grid(True, alpha=0.4, linewidth=0.8)
    ax.set_facecolor('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)


def filter_df(df: pd.DataFrame) -> pd.DataFrame:
    """Remove mean/std summary rows from dataframe."""
    return df[~df['pred_path'].isin(['mean', 'std'])]


def bin_data_by_time(df: pd.DataFrame, metric: str, bin_edges: np.ndarray) -> list:
    """Bin data by follow-up time."""
    binned_data = []
    for i in range(len(bin_edges) - 1):
        is_last = i == len(bin_edges) - 2
        if is_last:
            mask = (df['fu_time'] >= bin_edges[i]) & (df['fu_time'] <= bin_edges[i+1])
        else:
            mask = (df['fu_time'] >= bin_edges[i]) & (df['fu_time'] < bin_edges[i+1])
        binned_data.append(df[mask][metric].values)
    return binned_data


def plot_metrics_by_time(
    metrics_df: pd.DataFrame,
    metric_names: list[str],
    output_path: str,
    title: str = "Metrics by Follow-up Time",
    color: str = '#1E3A8A',
):
    """Create box plots of metrics binned by follow-up time."""
    plt.style.use('seaborn-v0_8-whitegrid')
    metrics_df = filter_df(metrics_df)
    
    # Automatic binning by fu_time
    all_fu_times = metrics_df['fu_time'].values
    n_bins = min(4, max(3, len(all_fu_times) // 50))
    bin_edges = np.unique(np.quantile(all_fu_times, np.linspace(0, 1, n_bins + 1)).astype(int))
    bin_labels = [f"{bin_edges[i]}-{bin_edges[i+1]-1}" for i in range(len(bin_edges) - 1)]
    
    n_metrics = len(metric_names)
    fig, axes = plt.subplots(1, n_metrics, figsize=(7 * n_metrics, 8))
    axes = [axes] if n_metrics == 1 else axes
    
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
        positions = np.arange(len(valid_data)) * 2.0 + 0.75
        
        bp = axes[i].boxplot(valid_data, positions=positions, widths=0.8,
                             patch_artist=True, showmeans=True, meanline=True)
        style_boxplot(bp, color)
        
        axes[i].set_title(metric.upper().replace('_', ' '), fontweight='bold', fontsize=16, pad=20)
        axes[i].set_xticks(positions)
        axes[i].set_xticklabels(valid_labels, fontsize=14, fontweight='bold')
        axes[i].set_xlabel('Days after treatment', fontsize=14, fontweight='bold', labelpad=10)
        axes[i].tick_params(axis='y', labelsize=14)
        style_axis(axes[i])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved plot to {output_path}")


def plot_dice_by_time(metrics_df: pd.DataFrame, output_dir: str, color: str = '#1E3A8A'):
    """Plot Dice metrics by follow-up time."""
    dice_metrics = ['dice_csf', 'dice_gm', 'dice_wm']
    available = [m for m in dice_metrics if m in metrics_df.columns]
    if not available:
        print("No Dice metrics found in DataFrame")
        return
    
    plot_metrics_by_time(
        metrics_df=metrics_df,
        metric_names=available,
        output_path=str(Path(output_dir) / 'dice_by_time.png'),
        title='Dice Coefficient by Follow-up Time',
        color=color,
    )


def plot_image_quality_by_time(metrics_df: pd.DataFrame, output_dir: str, color: str = '#1E3A8A'):
    """Plot image quality metrics by follow-up time."""
    quality_metrics = ['mse', 'psnr', 'ssim']
    available = [m for m in quality_metrics if m in metrics_df.columns]
    if not available:
        print("No image quality metrics found in DataFrame")
        return
    
    plot_metrics_by_time(
        metrics_df=metrics_df,
        metric_names=available,
        output_path=str(Path(output_dir) / 'image_quality_by_time.png'),
        title='Image Quality Metrics by Follow-up Time',
        color=color,
    )


def plot_hippo_vol_by_time(metrics_df: pd.DataFrame, output_dir: str):
    """Plot hippocampus volumes (GT vs predicted) against follow-up time.
    
    Creates one plot per patient. Each plot shows left (green) and right (red)
    hippocampus volumes, with solid lines for GT and dashed lines for predicted.
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    df = filter_df(metrics_df)
    
    # Check required columns exist
    required = ['fu_time', 'hippo_vol_left_gt', 'hippo_vol_left_pred',
                'hippo_vol_right_gt', 'hippo_vol_right_pred']
    available = [c for c in required if c in df.columns]
    if len(available) < len(required):
        missing = set(required) - set(available)
        print(f"Missing columns for hippocampus volume plot: {missing}")
        return

    # Extract patient ID and run dir from pred_path
    df = df.copy()
    
    def get_info(p):
        path = Path(p)
        try:
            pred_idx = path.parts.index('predictions')
            run_dir = Path(*path.parts[:pred_idx])
            patient_id = path.parts[pred_idx + 1]
            return pd.Series([patient_id, run_dir])
        except ValueError:
            return pd.Series([path.parent.parent.name, path.parents[3]])
            
    df[['patient', 'run_dir']] = df['pred_path'].apply(get_info)
    
    left_color = '#16A34A'   # green
    right_color = '#DC2626'  # red
    
    error_summary = []
    
    for patient_id, patient_df in df.groupby('patient'):
        patient_df = patient_df.sort_values('fu_time')
        fu = patient_df['fu_time'].values
        
        # Calculate errors
        err_left = patient_df['hippo_vol_left_pred'] - patient_df['hippo_vol_left_gt']
        err_right = patient_df['hippo_vol_right_pred'] - patient_df['hippo_vol_right_gt']
        rel_err_left = (err_left / patient_df['hippo_vol_left_gt']) * 100
        rel_err_right = (err_right / patient_df['hippo_vol_right_gt']) * 100
        patient_errors = pd.DataFrame({
            'patient': patient_id,
            'fu_time': fu,
            'abs_diff_left': err_left.abs(),
            'rel_diff_left_%': rel_err_left.abs(),
            'abs_diff_right': err_right.abs(),
            'rel_diff_right_%': rel_err_right.abs(),
        })
        error_summary.append(patient_errors)
        
        run_dir = patient_df['run_dir'].iloc[0]
        left_txt = run_dir / 'segmentations' / patient_id / 'hippo-vol-left.txt'
        right_txt = run_dir / 'segmentations' / patient_id / 'hippo-vol-right.txt'
        
        base_left, base_right = None, None
        if left_txt.exists() and right_txt.exists():
            base_left = float(left_txt.read_text().strip())
            base_right = float(right_txt.read_text().strip())
            
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.patch.set_facecolor('white')
        fig.suptitle(f'Hippocampus Volumes — {patient_id}', fontsize=16, fontweight='bold')
        
        # GT Arrays
        if base_left is not None:
            fu_gt = np.insert(fu, 0, 0)
            vol_left_gt = np.insert(patient_df['hippo_vol_left_gt'].values, 0, base_left)
            vol_right_gt = np.insert(patient_df['hippo_vol_right_gt'].values, 0, base_right)
        else:
            fu_gt = fu
            vol_left_gt = patient_df['hippo_vol_left_gt'].values
            vol_right_gt = patient_df['hippo_vol_right_gt'].values
        
        # Left hippocampus (green): solid=GT, dashed=pred
        ax.plot(fu_gt, vol_left_gt, color=left_color,
                linestyle='-', linewidth=2, marker='o', markersize=5, label='Left GT')
        ax.plot(fu, patient_df['hippo_vol_left_pred'].values, color=left_color,
                linestyle='--', linewidth=2, marker='x', markersize=6, label='Left Pred')
        
        # Right hippocampus (red): solid=GT, dashed=pred
        ax.plot(fu_gt, vol_right_gt, color=right_color,
                linestyle='-', linewidth=2, marker='o', markersize=5, label='Right GT')
        ax.plot(fu, patient_df['hippo_vol_right_pred'].values, color=right_color,
                linestyle='--', linewidth=2, marker='x', markersize=6, label='Right Pred')
        
        ax.set_xlabel('Days after treatment', fontsize=12, fontweight='bold')
        ax.set_ylabel('Volume (mm³)', fontsize=12, fontweight='bold')
        ax.legend(fontsize=11, framealpha=0.9)
        ax.set_xlim(left=0)
        ax.tick_params(labelsize=11)
        style_axis(ax)
        
        plt.tight_layout()
        output_path = str(Path(output_dir) / f'hippo_vol_{patient_id}.pdf')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved hippocampus volume plot to {output_path}")

    # Save error summary table
    if error_summary:
        error_df = pd.concat(error_summary)
        error_df = error_df[['patient', 'fu_time', 'abs_diff_left', 'rel_diff_left_%', 'abs_diff_right', 'rel_diff_right_%']]
        err_out = Path(output_dir) / 'hippo_volume_differences.csv'
        error_df.to_csv(err_out, index=False, float_format="%.2f")
        print(f"Saved hippocampus volume differences summary to {err_out}")

        # Save mean error summary table per patient
        mean_error_df = error_df.drop(columns=['fu_time']).groupby('patient').mean().reset_index()
        mean_err_out = Path(output_dir) / 'hippo_volume_differences_mean.csv'
        mean_error_df.to_csv(mean_err_out, index=False, float_format="%.2f")
        print(f"Saved mean hippocampus volume differences summary to {mean_err_out}")

def plot_all_metrics_summary(metrics_df: pd.DataFrame, output_dir: str, color: str = '#1E3A8A'):
    """Plot summary box plots for all metrics (not binned by time)."""
    plt.style.use('seaborn-v0_8-whitegrid')
    metrics_df = filter_df(metrics_df)
    
    # Get all numeric columns except fu_time and pred_path
    metric_cols = [c for c in metrics_df.columns 
                   if c not in ['pred_path', 'fu_time'] and metrics_df[c].dtype in ['float64', 'int64']]
    if not metric_cols:
        print("No metric columns found")
        return
    
    n_metrics = len(metric_cols)
    n_cols = min(4, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    fig.patch.set_facecolor('white')
    fig.suptitle('Metrics Summary', fontsize=20, fontweight='bold', y=1.02)
    
    # Normalize axes to 2D array
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    for idx, metric in enumerate(metric_cols):
        ax = axes[idx // n_cols, idx % n_cols]
        data = metrics_df[metric].dropna().values
        if len(data) == 0:
            continue
        
        bp = ax.boxplot([data], positions=[1], widths=0.6, 
                        patch_artist=True, showmeans=True, meanline=True)
        style_boxplot(bp, color)
        
        mean_val = np.mean(data)
        ax.text(1, mean_val, f'{mean_val:.4f}', ha='center', va='bottom', 
                fontweight='bold', fontsize=12, color='black',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
        
        ax.set_title(metric.upper().replace('_', ' '), fontweight='bold', fontsize=12)
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=10)
        style_axis(ax)
    
    # Hide unused axes
    for idx in range(n_metrics, n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(str(Path(output_dir) / 'metrics_summary.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved summary plot to {Path(output_dir) / 'metrics_summary.png'}")


def main():
    parser = argparse.ArgumentParser(description='Generate box plots from metrics CSV')
    parser.add_argument('--metrics_csv', type=str, required=True, help='Path to metrics CSV file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for plots')
    parser.add_argument('--color', type=str, default='#1E3A8A', help='Color for box plots')
    args = parser.parse_args()
    
    metrics_df = pd.read_csv(args.metrics_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_all_metrics_summary(metrics_df, str(output_dir), args.color)
    
    if 'fu_time' in metrics_df.columns:
        plot_dice_by_time(metrics_df, str(output_dir), args.color)
        plot_image_quality_by_time(metrics_df, str(output_dir), args.color)
        plot_hippo_vol_by_time(metrics_df, str(output_dir))
    else:
        print("Warning: fu_time column not found, skipping time-based plots")


if __name__ == '__main__':
    main()
