"""
Visualize the Expanding Window Time-Series Cross-Validation Strategy.

This script creates a diagram showing how the training and test sets
expand across folds, demonstrating the prevention of data leakage.

Usage:
    python visualize_cv_strategy.py
    python visualize_cv_strategy.py --output ./cv_diagram.png
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

from src.models.cross_validation import ExpandingWindowTimeSeriesSplit
from src.config import CV_ERA_BOUNDARIES, OUTPUTS_DIR


def visualize_expanding_window(
    era_boundaries: list = None,
    n_splits: int = 3,
    output_path: Path = None,
    show: bool = True
):
    """
    Create a visual diagram of the expanding window CV strategy.
    
    Args:
        era_boundaries: Optional manual era boundaries
        n_splits: Number of splits if era_boundaries not provided
        output_path: Path to save the diagram
        show: Whether to display the plot
    """
    # Create synthetic season data
    seasons = list(range(1950, 2023))
    df = pd.DataFrame({
        'season': np.repeat(seasons, 10),  # 10 samples per season
        'dummy': np.random.randn(len(seasons) * 10)
    })
    
    # Initialize splitter
    splitter = ExpandingWindowTimeSeriesSplit(
        n_splits=n_splits,
        era_boundaries=era_boundaries
    )
    
    # Get splits
    splits = list(splitter.split(df))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Define colors
    train_color = '#2E86AB'  # Blue
    test_color = '#A23B72'   # Purple
    
    # Plot each fold
    fold_height = 1.0
    gap = 0.3
    
    for i, (train_idx, test_idx, train_start, train_end, test_start, test_end) in enumerate(splits):
        y_pos = i * (fold_height + gap)
        
        # Plot training window
        train_width = train_end - train_start + 1
        train_rect = mpatches.Rectangle(
            (train_start, y_pos),
            train_width,
            fold_height,
            facecolor=train_color,
            edgecolor='black',
            linewidth=1.5,
            alpha=0.8
        )
        ax.add_patch(train_rect)
        
        # Plot test window
        test_width = test_end - test_start + 1
        test_rect = mpatches.Rectangle(
            (test_start, y_pos),
            test_width,
            fold_height,
            facecolor=test_color,
            edgecolor='black',
            linewidth=1.5,
            alpha=0.8
        )
        ax.add_patch(test_rect)
        
        # Add labels
        train_label = f"Train: {train_start}–{train_end}"
        test_label = f"Test: {test_start}–{test_end}"
        
        # Position labels in the middle of each section
        train_mid = train_start + train_width / 2
        test_mid = test_start + test_width / 2
        
        ax.text(
            train_mid,
            y_pos + fold_height / 2,
            train_label,
            ha='center',
            va='center',
            fontsize=10,
            fontweight='bold',
            color='white'
        )
        
        ax.text(
            test_mid,
            y_pos + fold_height / 2,
            test_label,
            ha='center',
            va='center',
            fontsize=10,
            fontweight='bold',
            color='white'
        )
        
        # Fold number on the left
        ax.text(
            1940,
            y_pos + fold_height / 2,
            f"Fold {i+1}",
            ha='right',
            va='center',
            fontsize=12,
            fontweight='bold'
        )
        
        # Add era interpretation on the right
        if test_end <= 1985:
            era_text = "High DNF Era\n(R² ~0.03-0.10)"
        elif test_end <= 2003:
            era_text = "Transitional Era\n(R² ~0.13-0.20)"
        else:
            era_text = "Modern Era\n(R² ~0.30-0.40)"
        
        ax.text(
            2030,
            y_pos + fold_height / 2,
            era_text,
            ha='left',
            va='center',
            fontsize=9,
            style='italic',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3)
        )
    
    # Add final holdout set
    final_y = len(splits) * (fold_height + gap)
    final_train_rect = mpatches.Rectangle(
        (1950, final_y),
        2022 - 1950 + 1,
        fold_height,
        facecolor=train_color,
        edgecolor='black',
        linewidth=1.5,
        alpha=0.8
    )
    ax.add_patch(final_train_rect)
    
    final_test_rect = mpatches.Rectangle(
        (2023, final_y),
        2026 - 2023 + 1,
        fold_height,
        facecolor=test_color,
        edgecolor='black',
        linewidth=1.5,
        alpha=0.8
    )
    ax.add_patch(final_test_rect)
    
    ax.text(
        (1950 + 2022) / 2,
        final_y + fold_height / 2,
        "Final Train: 1950–2022",
        ha='center',
        va='center',
        fontsize=10,
        fontweight='bold',
        color='white'
    )
    
    ax.text(
        (2023 + 2026) / 2,
        final_y + fold_height / 2,
        "Holdout: 2023–2026",
        ha='center',
        va='center',
        fontsize=10,
        fontweight='bold',
        color='white'
    )
    
    ax.text(
        1940,
        final_y + fold_height / 2,
        "Final",
        ha='right',
        va='center',
        fontsize=12,
        fontweight='bold'
    )
    
    ax.text(
        2030,
        final_y + fold_height / 2,
        "Production\nEvaluation",
        ha='left',
        va='center',
        fontsize=9,
        style='italic',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3)
    )
    
    # Set axis properties
    ax.set_xlim(1935, 2040)
    ax.set_ylim(-0.5, final_y + fold_height + 0.5)
    ax.set_xlabel('Season Year', fontsize=14, fontweight='bold')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add title
    title = "F1-Predict: Expanding Window Time-Series Cross-Validation"
    subtitle = "Training sets expand on each fold to prevent data leakage"
    ax.text(
        0.5,
        1.08,
        title,
        transform=ax.transAxes,
        ha='center',
        fontsize=16,
        fontweight='bold'
    )
    ax.text(
        0.5,
        1.03,
        subtitle,
        transform=ax.transAxes,
        ha='center',
        fontsize=12,
        style='italic'
    )
    
    # Add legend
    train_patch = mpatches.Patch(color=train_color, label='Training Data', alpha=0.8)
    test_patch = mpatches.Patch(color=test_color, label='Test Data', alpha=0.8)
    ax.legend(
        handles=[train_patch, test_patch],
        loc='lower right',
        fontsize=11,
        framealpha=0.9
    )
    
    # Add explanation box
    explanation = (
        "⚠️ Standard K-Fold is FORBIDDEN\n"
        "Random shuffling would leak future data into training.\n\n"
        "✓ Expanding Window Benefits:\n"
        "  • Respects chronological order\n"
        "  • Maximizes training data\n"
        "  • Validates rolling features\n"
        "  • Increasing R² proves no leakage"
    )
    
    ax.text(
        0.02,
        0.02,
        explanation,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment='bottom',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9),
        family='monospace'
    )
    
    plt.tight_layout()
    
    # Save if output path provided
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Diagram saved to: {output_path}")
    
    # Show if requested
    if show:
        plt.show()
    
    return fig, ax


def visualize_comparison(output_path: Path = None, show: bool = True):
    """
    Create a side-by-side comparison of K-Fold vs Expanding Window.
    
    Args:
        output_path: Path to save the diagram
        show: Whether to display the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Colors
    train_color = '#2E86AB'
    test_color = '#A23B72'
    
    # Left: Standard K-Fold (INVALID)
    ax1.set_title(
        '❌ Standard K-Fold\n(INVALID for Time-Series)',
        fontsize=14,
        fontweight='bold',
        color='red'
    )
    
    # Simulate random K-Fold
    np.random.seed(42)
    years = list(range(1950, 2023))
    for i in range(3):
        y_pos = i * 1.3
        
        # Random splits (simulated)
        shuffled_years = np.random.choice(years, size=len(years), replace=False)
        train_years = sorted(shuffled_years[:int(len(years) * 0.7)])
        test_years = sorted(shuffled_years[int(len(years) * 0.7):])
        
        # Plot scattered train/test blocks
        for year in years:
            if year in train_years:
                rect = mpatches.Rectangle(
                    (year, y_pos), 1, 0.8,
                    facecolor=train_color, alpha=0.6
                )
            else:
                rect = mpatches.Rectangle(
                    (year, y_pos), 1, 0.8,
                    facecolor=test_color, alpha=0.6
                )
            ax1.add_patch(rect)
        
        ax1.text(1940, y_pos + 0.4, f"Fold {i+1}", ha='right', va='center', fontsize=11)
    
    ax1.set_xlim(1935, 2030)
    ax1.set_ylim(-0.5, 4)
    ax1.set_xlabel('Season Year', fontsize=12)
    ax1.set_yticks([])
    ax1.spines['left'].set_visible(False)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Add warning
    warning = (
        "⚠️ DATA LEAKAGE DETECTED\n\n"
        "• Training on 2020 data\n"
        "• Testing on 2000 data\n"
        "• Rolling features broken\n"
        "• Invalid R² scores"
    )
    ax1.text(
        0.5, 0.5,
        warning,
        transform=ax1.transAxes,
        ha='center',
        va='center',
        fontsize=10,
        bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.9),
        family='monospace'
    )
    
    # Right: Expanding Window (VALID)
    ax2.set_title(
        '✓ Expanding Window\n(VALID for Time-Series)',
        fontsize=14,
        fontweight='bold',
        color='green'
    )
    
    # Create expanding window splits
    splits_info = [
        (1950, 1967, 1968, 1985),
        (1950, 1985, 1986, 2003),
        (1950, 2003, 2004, 2022)
    ]
    
    for i, (train_start, train_end, test_start, test_end) in enumerate(splits_info):
        y_pos = i * 1.3
        
        # Train block
        train_rect = mpatches.Rectangle(
            (train_start, y_pos),
            train_end - train_start + 1,
            0.8,
            facecolor=train_color,
            alpha=0.8,
            edgecolor='black'
        )
        ax2.add_patch(train_rect)
        
        # Test block
        test_rect = mpatches.Rectangle(
            (test_start, y_pos),
            test_end - test_start + 1,
            0.8,
            facecolor=test_color,
            alpha=0.8,
            edgecolor='black'
        )
        ax2.add_patch(test_rect)
        
        ax2.text(1940, y_pos + 0.4, f"Fold {i+1}", ha='right', va='center', fontsize=11)
    
    ax2.set_xlim(1935, 2030)
    ax2.set_ylim(-0.5, 4)
    ax2.set_xlabel('Season Year', fontsize=12)
    ax2.set_yticks([])
    ax2.spines['left'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # Add validation
    validation = (
        "✓ NO DATA LEAKAGE\n\n"
        "• Training always < Test\n"
        "• Window expands each fold\n"
        "• Rolling features valid\n"
        "• R² scores reliable"
    )
    ax2.text(
        0.5, 0.5,
        validation,
        transform=ax2.transAxes,
        ha='center',
        va='center',
        fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9),
        family='monospace'
    )
    
    # Add shared legend
    train_patch = mpatches.Patch(color=train_color, label='Training Data', alpha=0.8)
    test_patch = mpatches.Patch(color=test_color, label='Test Data', alpha=0.8)
    fig.legend(
        handles=[train_patch, test_patch],
        loc='lower center',
        ncol=2,
        fontsize=11,
        framealpha=0.9
    )
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    
    # Save if output path provided
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Comparison saved to: {output_path}")
    
    # Show if requested
    if show:
        plt.show()
    
    return fig, (ax1, ax2)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Visualize Expanding Window Cross-Validation Strategy'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for diagram (default: outputs/cv_diagram.png)'
    )
    parser.add_argument(
        '--comparison',
        action='store_true',
        help='Show comparison between K-Fold and Expanding Window'
    )
    parser.add_argument(
        '--no-show',
        action='store_true',
        help='Do not display the plot (only save)'
    )
    parser.add_argument(
        '--era-boundaries',
        type=int,
        nargs='+',
        default=None,
        help='Custom era boundaries (e.g., --era-boundaries 1967 1985 2003)'
    )
    
    args = parser.parse_args()
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        filename = 'cv_comparison.png' if args.comparison else 'cv_diagram.png'
        output_path = OUTPUTS_DIR / filename
    
    # Use configured boundaries if not provided
    era_boundaries = args.era_boundaries if args.era_boundaries else CV_ERA_BOUNDARIES
    
    print("=" * 80)
    print("F1-PREDICT: TIME-SERIES CROSS-VALIDATION VISUALIZATION")
    print("=" * 80)
    print(f"\nEra Boundaries: {era_boundaries}")
    print(f"Output Path: {output_path}")
    print()
    
    # Create visualization
    if args.comparison:
        visualize_comparison(
            output_path=output_path,
            show=not args.no_show
        )
    else:
        visualize_expanding_window(
            era_boundaries=era_boundaries,
            n_splits=3,
            output_path=output_path,
            show=not args.no_show
        )
    
    print("\n" + "=" * 80)
    print("✓ Visualization complete")
    print("=" * 80)


if __name__ == "__main__":
    main()
