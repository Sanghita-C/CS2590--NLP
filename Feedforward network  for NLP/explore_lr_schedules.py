#!/usr/bin/env python3
"""
Exploration script for learning rate schedules in Logistic Regression.
Plots training objective (log likelihood) and development accuracy vs iterations
for different step size schedules.
"""

import argparse
import matplotlib.pyplot as plt
import numpy as np
from models import *
from sentiment_data import *

def plot_lr_schedules(train_exs, dev_exs, feat_extractor, learning_rate=0.05, num_iterations=50):
    """
    Train models with different LR schedules and plot results.
    """
    schedules = [
        ('constant', 'Constant', {}),
        ('decay', 'Decay (factor=0.9, every 10 epochs)', {'lr_decay_factor': 0.9, 'lr_decay_epochs': 10}),
        ('inverse_t', 'Inverse t (1/t)', {}),
    ]
    
    all_metrics = {}
    
    print("Training models with different learning rate schedules...")
    print("=" * 60)
    
    for schedule_type, schedule_name, schedule_params in schedules:
        print(f"\nTraining with {schedule_name} schedule...")
        
        model, metrics = train_logistic_regression(
            train_exs=train_exs,
            feat_extractor=feat_extractor,
            dev_exs=dev_exs,
            learning_rate=learning_rate,
            num_iterations=num_iterations,
            lr_schedule=schedule_type,
            track_metrics=True,
            **schedule_params
        )
        
        all_metrics[schedule_name] = metrics
        print(f"Final training log likelihood: {metrics['train_log_likelihoods'][-1]:.4f}")
        if metrics['dev_accuracies'][-1] is not None:
            print(f"Final dev accuracy: {metrics['dev_accuracies'][-1]:.4f}")
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Training Objective (Log Likelihood) vs Iterations
    ax1.set_xlabel('Training Iterations (Epochs)')
    ax1.set_ylabel('Training Log Likelihood')
    ax1.set_title('Training Objective vs Iterations')
    ax1.grid(True, alpha=0.3)
    
    for schedule_name, metrics in all_metrics.items():
        ax1.plot(metrics['iterations'], metrics['train_log_likelihoods'], 
                label=schedule_name, linewidth=2)
    
    ax1.legend()
    
    # Plot 2: Development Accuracy vs Iterations
    ax2.set_xlabel('Training Iterations (Epochs)')
    ax2.set_ylabel('Development Accuracy')
    ax2.set_title('Development Accuracy vs Iterations')
    ax2.grid(True, alpha=0.3)
    
    for schedule_name, metrics in all_metrics.items():
        if metrics['dev_accuracies'][0] is not None:
            ax2.plot(metrics['iterations'], metrics['dev_accuracies'], 
                    label=schedule_name, linewidth=2)
    
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('lr_schedules_comparison.png', dpi=300, bbox_inches='tight')
    print("\n" + "=" * 60)
    print("Plots saved to 'lr_schedules_comparison.png'")
    plt.show()
    
    return all_metrics

def compare_different_lr_values(train_exs, dev_exs, feat_extractor, lr_values=[0.01, 0.05, 0.1], num_iterations=50):
    """
    Compare different initial learning rate values with constant schedule.
    """
    print("\nComparing different initial learning rates (constant schedule)...")
    print("=" * 60)
    
    all_metrics = {}
    
    for lr in lr_values:
        print(f"\nTraining with learning rate = {lr}...")
        
        model, metrics = train_logistic_regression(
            train_exs=train_exs,
            feat_extractor=feat_extractor,
            dev_exs=dev_exs,
            learning_rate=lr,
            num_iterations=num_iterations,
            lr_schedule='constant',
            track_metrics=True
        )
        
        all_metrics[f'LR={lr}'] = metrics
        print(f"Final training log likelihood: {metrics['train_log_likelihoods'][-1]:.4f}")
        if metrics['dev_accuracies'][-1] is not None:
            print(f"Final dev accuracy: {metrics['dev_accuracies'][-1]:.4f}")
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Training Objective
    ax1.set_xlabel('Training Iterations (Epochs)')
    ax1.set_ylabel('Training Log Likelihood')
    ax1.set_title('Training Objective vs Iterations (Different LR Values)')
    ax1.grid(True, alpha=0.3)
    
    for lr_name, metrics in all_metrics.items():
        ax1.plot(metrics['iterations'], metrics['train_log_likelihoods'], 
                label=lr_name, linewidth=2)
    
    ax1.legend()
    
    # Plot 2: Development Accuracy
    ax2.set_xlabel('Training Iterations (Epochs)')
    ax2.set_ylabel('Development Accuracy')
    ax2.set_title('Development Accuracy vs Iterations (Different LR Values)')
    ax2.grid(True, alpha=0.3)
    
    for lr_name, metrics in all_metrics.items():
        if metrics['dev_accuracies'][0] is not None:
            ax2.plot(metrics['iterations'], metrics['dev_accuracies'], 
                    label=lr_name, linewidth=2)
    
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('lr_values_comparison.png', dpi=300, bbox_inches='tight')
    print("\n" + "=" * 60)
    print("Plots saved to 'lr_values_comparison.png'")
    plt.show()
    
    return all_metrics

def main():
    parser = argparse.ArgumentParser(description='Explore learning rate schedules for Logistic Regression')
    parser.add_argument('--train_path', type=str, default='data/train.txt', help='path to train set')
    parser.add_argument('--dev_path', type=str, default='data/dev.txt', help='path to dev set')
    parser.add_argument('--feats', type=str, default='UNIGRAM', help='feature extractor (UNIGRAM, BIGRAM, BETTER)')
    parser.add_argument('--lr', type=float, default=0.05, help='initial learning rate')
    parser.add_argument('--num_epochs', type=int, default=50, help='number of training epochs')
    parser.add_argument('--compare_lr_values', action='store_true', 
                       help='compare different LR values instead of schedules')
    args = parser.parse_args()
    
    # Load data
    print("Loading data...")
    train_exs = read_sentiment_examples(args.train_path)
    dev_exs = read_sentiment_examples(args.dev_path)
    print(f"Loaded {len(train_exs)} training examples and {len(dev_exs)} dev examples")
    
    # Initialize feature extractor
    if args.feats == "UNIGRAM":
        feat_extractor = UnigramFeatureExtractor(Indexer())
    elif args.feats == "BIGRAM":
        feat_extractor = BigramFeatureExtractor(Indexer())
    elif args.feats == "BETTER":
        feat_extractor = BetterFeatureExtractor(Indexer())
    else:
        raise Exception("Pass in UNIGRAM, BIGRAM, or BETTER")
    
    # Run exploration
    if args.compare_lr_values:
        compare_different_lr_values(train_exs, dev_exs, feat_extractor, 
                                   lr_values=[0.01, 0.05, 0.1], 
                                   num_iterations=args.num_epochs)
    else:
        plot_lr_schedules(train_exs, dev_exs, feat_extractor, 
                         learning_rate=args.lr, 
                         num_iterations=args.num_epochs)

if __name__ == '__main__':
    main()
