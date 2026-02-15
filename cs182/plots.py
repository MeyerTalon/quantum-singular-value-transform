#!/usr/bin/env python3
"""
Script to analyze training data and create visualizations similar to the provided plots.

This script provides:
1. Analysis of the summary statistics from the CSV files
2. Visualizations of model performance across configurations
3. A template for plotting epoch-by-epoch training/validation losses

Note: To create training/validation curves over epochs, you'll need CSV files with
columns like: epoch, model_config, train_loss, val_loss
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_data():
    """Load all CSV files"""
    ave_val_loss = pd.read_csv('./cs182/ave_val_loss.csv', index_col=0)
    best_epochs = pd.read_csv('./cs182/best_epochs.csv', index_col=0)
    best_stats = pd.read_csv('./cs182/best_stats.csv', index_col=0)
    
    return ave_val_loss, best_epochs, best_stats

def create_configuration_label(row):
    """Create a readable label for each configuration"""
    return f"{row['mlp']}+{row['activation']}"

def plot_summary_statistics(df):
    """Plot summary statistics across different configurations"""
    
    # Create configuration labels
    df['config'] = df.apply(create_configuration_label, axis=1)
    
    # Create figure with subplots for each feature_size/depths combination
    unique_configs = df[['feature_size', 'depths']].drop_duplicates()
    
    fig, axes = plt.subplots(len(unique_configs), 1, figsize=(12, 4*len(unique_configs)))
    if len(unique_configs) == 1:
        axes = [axes]
    
    for idx, (_, config_row) in enumerate(unique_configs.iterrows()):
        feature_size = config_row['feature_size']
        depths = config_row['depths']
        
        # Filter data for this configuration
        subset = df[(df['feature_size'] == feature_size) & (df['depths'] == depths)]
        
        ax = axes[idx]
        
        # Create bar plot
        x_pos = np.arange(len(subset))
        bars = ax.bar(x_pos, subset['Average Validation Loss'], 
                      yerr=subset['Std. Dev of Validation Loss'],
                      capsize=5, alpha=0.7)
        
        # Color bars by mlp type
        colors = {'SwiGLU': '#8B4789', 'Mlp': '#D4A017'}
        for i, (_, row) in enumerate(subset.iterrows()):
            bars[i].set_color(colors.get(row['mlp'], 'gray'))
            
        ax.set_xlabel('Model Configuration', fontsize=12, fontweight='bold')
        ax.set_ylabel('Average Validation Loss', fontsize=12, fontweight='bold')
        ax.set_title(f'Feature Size: {feature_size}, Depths: {depths}', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(subset['config'], rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#8B4789', label='SwiGLU'),
                          Patch(facecolor='#D4A017', label='Mlp')]
        ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.savefig('./cs182/outputs/summary_statistics.png', dpi=300, bbox_inches='tight')
    print("Summary statistics plot saved!")
    return fig

def plot_best_epochs(df):
    """Plot best epochs for each configuration"""
    df['config'] = df.apply(create_configuration_label, axis=1)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Group by feature_size and depths
    groups = df.groupby(['feature_size', 'depths'])
    x_offset = 0
    x_positions = []
    x_labels = []
    
    colors = {'SwiGLU': '#8B4789', 'Mlp': '#D4A017'}
    markers = {'LeakyReLU': 'x', 'ReLUSquared': 'o'}
    
    for (feature_size, depths), group in groups:
        for i, (_, row) in enumerate(group.iterrows()):
            color = colors.get(row['mlp'], 'gray')
            marker = markers.get(row['activation'], 's')
            ax.scatter(x_offset + i*0.3, row['Best Epoch'], 
                      c=color, marker=marker, s=100, alpha=0.7,
                      label=f"{row['mlp']}+{row['activation']}" if x_offset == 0 else "")
            x_positions.append(x_offset + i*0.3)
            x_labels.append(row['config'])
        
        x_offset += len(group) * 0.3 + 1
    
    ax.set_xlabel('Model Configuration', fontsize=12, fontweight='bold')
    ax.set_ylabel('Best Epoch', fontsize=12, fontweight='bold')
    ax.set_title('Best Epoch by Model Configuration', fontsize=14, fontweight='bold')
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Remove duplicate labels in legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right')
    
    plt.tight_layout()
    plt.savefig('./cs182/outputs/best_epochs_plot.png', dpi=300, bbox_inches='tight')
    print("Best epochs plot saved!")
    return fig

def load_epoch_data(epoch_file_path: str = './cs182/epoch_data.csv'):
    """
    Load epoch-by-epoch training and validation loss data.
    
    Args:
        epoch_file_path: Path to CSV file containing epoch-by-epoch data
        
    Returns:
        DataFrame with epoch data or None if file doesn't exist
    """
    epoch_path = Path(epoch_file_path)
    if not epoch_path.exists():
        # Try alternative common names
        alt_paths = [
            './cs182/training_curves.csv',
            './cs182/epoch_losses.csv',
            './cs182/train_val_loss.csv'
        ]
        for alt_path in alt_paths:
            if Path(alt_path).exists():
                epoch_path = Path(alt_path)
                break
        else:
            return None
    
    try:
        epoch_data = pd.read_csv(epoch_path)
        # Check for required columns
        required_cols = ['epoch', 'train_loss', 'val_loss']
        config_cols = ['feature_size', 'depths', 'mlp', 'activation']
        
        if not all(col in epoch_data.columns for col in required_cols):
            print(f"Warning: {epoch_file_path} missing required columns: {required_cols}")
            return None
        
        return epoch_data
    except Exception as e:
        print(f"Error loading epoch data: {e}")
        return None

def plot_epoch_curves(epoch_data: pd.DataFrame = None, best_stats: pd.DataFrame = None):
    """
    Plot training and validation loss curves over epochs using real data.
    
    Args:
        epoch_data: DataFrame with epoch-by-epoch data (columns: epoch, feature_size, 
                   depths, mlp, activation, train_loss, val_loss)
        best_stats: DataFrame with best statistics to determine which configs to plot
    """
    # Try to load epoch data if not provided
    if epoch_data is None:
        epoch_data = load_epoch_data()
    
    if epoch_data is None:
        print("\n" + "="*80)
        print("WARNING: No epoch-by-epoch data found!")
        print("="*80)
        print("\nTo plot training/validation curves, you need a CSV file with epoch data.")
        print("\nExpected CSV format:")
        print("epoch,feature_size,depths,mlp,activation,train_loss,val_loss")
        print("0,24,[2, 2, 2, 2],SwiGLU,ReLUSquared,0.85,0.83")
        print("1,24,[2, 2, 2, 2],SwiGLU,ReLUSquared,0.75,0.78")
        print("...")
        print("\nPlace the file as: ./cs182/epoch_data.csv")
        print("="*80)
        return None
    
    print("\n" + "="*80)
    print("PLOTTING EPOCH CURVES FROM REAL DATA")
    print("="*80)
    print(f"\nLoaded {len(epoch_data)} epoch records")
    
    # Determine which configurations to plot based on available data
    if best_stats is not None:
        # Get unique configurations from best_stats
        configs_to_plot = best_stats[['feature_size', 'depths']].drop_duplicates()
    else:
        # Get unique configurations from epoch data
        if 'feature_size' in epoch_data.columns and 'depths' in epoch_data.columns:
            configs_to_plot = epoch_data[['feature_size', 'depths']].drop_duplicates()
        else:
            print("Warning: Cannot determine configurations from data")
            return None
    
    # Limit to top 3 configurations for readability
    configs_to_plot = configs_to_plot.head(3)
    n_configs = len(configs_to_plot)
    
    # Create figure with subplots
    fig, axes = plt.subplots(n_configs, 2, figsize=(14, 4*n_configs))
    if n_configs == 1:
        axes = axes.reshape(1, -1)
    fig.suptitle('Training and Validation Loss Curves', 
                 fontsize=16, fontweight='bold')
    
    colors = {'SwiGLU': '#8B4789', 'Mlp': '#D4A017'}
    line_styles = {'ReLUSquared': '-', 'LeakyReLU': '--'}
    
    for config_idx, (_, config_row) in enumerate(configs_to_plot.iterrows()):
        feature_size = config_row['feature_size']
        depths = config_row['depths']
        
        # Filter epoch data for this configuration
        config_data = epoch_data[
            (epoch_data['feature_size'] == feature_size) & 
            (epoch_data['depths'] == depths)
        ]
        
        if len(config_data) == 0:
            print(f"Warning: No epoch data found for feature_size={feature_size}, depths={depths}")
            continue
        
        ax_train = axes[config_idx, 0]
        ax_val = axes[config_idx, 1]
        
        # Plot each model configuration
        for mlp in ['SwiGLU', 'Mlp']:
            for activation in ['ReLUSquared', 'LeakyReLU']:
                model_data = config_data[
                    (config_data['mlp'] == mlp) & 
                    (config_data['activation'] == activation)
                ]
                
                if len(model_data) == 0:
                    continue
                
                # Sort by epoch
                model_data = model_data.sort_values('epoch')
                
                color = colors.get(mlp, 'gray')
                linestyle = line_styles.get(activation, '-')
                
                # Plot training loss
                ax_train.plot(model_data['epoch'], model_data['train_loss'],
                            color=color, linestyle=linestyle,
                            linewidth=2, alpha=0.8,
                            label=f"{mlp}+{activation}" if config_idx == 0 else "")
                
                # Plot validation loss
                ax_val.plot(model_data['epoch'], model_data['val_loss'],
                          color=color, linestyle=linestyle,
                          linewidth=2, alpha=0.8,
                          label=f"{mlp}+{activation}")
        
        # Format training subplot
        ax_train.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax_train.set_ylabel('Generalized Dice Loss', fontsize=11, fontweight='bold')
        ax_train.set_title(f"Training\nfeature size: {feature_size}\n" + 
                          f"depths: {depths}", 
                          fontsize=12, fontweight='bold')
        ax_train.grid(True, alpha=0.3)
        if len(config_data) > 0:
            max_epoch = config_data['epoch'].max()
            ax_train.set_xlim(0, max_epoch)
        
        # Format validation subplot
        ax_val.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax_val.set_ylabel('Generalized Dice Loss', fontsize=11, fontweight='bold')
        ax_val.set_title(f"Validation\nfeature size: {feature_size}\n" + 
                        f"depths: {depths}", 
                        fontsize=12, fontweight='bold')
        ax_val.grid(True, alpha=0.3)
        ax_val.legend(loc='upper right', fontsize=9)
        if len(config_data) > 0:
            max_epoch = config_data['epoch'].max()
            ax_val.set_xlim(0, max_epoch)
    
    plt.tight_layout()
    plt.savefig('./cs182/outputs/template_epoch_curves.png', dpi=300, bbox_inches='tight')
    print("\nEpoch curves plot saved!")
    return fig

def create_template_for_epoch_curves(best_stats: pd.DataFrame = None):
    """
    Plot training/validation curves over epochs using real data.
    Falls back to informative message if epoch data is not available.
    
    Args:
        best_stats: DataFrame with best statistics (used to determine configs to plot)
    """
    return plot_epoch_curves(epoch_data=None, best_stats=best_stats)

def print_data_summary(ave_val_loss, best_epochs, best_stats):
    """Print a summary of the loaded data"""
    print("\n" + "="*80)
    print("DATA SUMMARY")
    print("="*80)
    
    print("\n1. Average Validation Loss Statistics:")
    print(ave_val_loss.to_string())
    
    print("\n2. Best Epochs:")
    print(best_epochs.to_string())
    
    print("\n3. Best Statistics (Combined):")
    print(best_stats.to_string())
    
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    
    # Find best performing configuration
    best_config = best_stats.loc[best_stats['Average Validation Loss'].idxmin()]
    print(f"\nBest performing configuration:")
    print(f"  - Feature Size: {best_config['feature_size']}")
    print(f"  - Depths: {best_config['depths']}")
    print(f"  - MLP: {best_config['mlp']}")
    print(f"  - Activation: {best_config['activation']}")
    print(f"  - Average Val Loss: {best_config['Average Validation Loss']:.3f} ± {best_config['Std. Dev of Validation Loss']:.3f}")
    print(f"  - Best Epoch: {best_config['Best Epoch']}")
    
    # Compare by MLP type
    print("\nPerformance by MLP Type:")
    mlp_comparison = best_stats.groupby('mlp')['Average Validation Loss'].agg(['mean', 'std', 'min'])
    print(mlp_comparison.to_string())
    
    # Compare by activation
    print("\nPerformance by Activation Function:")
    activation_comparison = best_stats.groupby('activation')['Average Validation Loss'].agg(['mean', 'std', 'min'])
    print(activation_comparison.to_string())

def main():
    """Main analysis function"""
    print("Loading data...")
    ave_val_loss, best_epochs, best_stats = load_data()
    
    # Print summary
    print_data_summary(ave_val_loss, best_epochs, best_stats)
    
    # Create visualizations
    print("\n" + "="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    
    print("\nCreating summary statistics plot...")
    plot_summary_statistics(best_stats)
    
    print("\nCreating best epochs plot...")
    plot_best_epochs(best_stats)
    
    print("\nCreating epoch-by-epoch curves...")
    create_template_for_epoch_curves(best_stats)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  1. ./cs182/outputs/summary_statistics.png")
    print("  2. ./cs182/outputs/best_epochs_plot.png")
    print("  3. ./cs182/outputs/template_epoch_curves.png")
    print("\nNote: To create actual training/validation curves like in your images,")
    print("you'll need CSV files containing epoch-by-epoch loss values.")
    print("="*80)

if __name__ == "__main__":
    main()