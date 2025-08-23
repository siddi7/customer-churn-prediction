"""
Command Line Interface for the Customer Churn Prediction Pipeline.
"""

import click
from churn_prediction.training.train import cli

def main():
    """Main CLI entry point."""
    cli()

if __name__ == "__main__":
    main()