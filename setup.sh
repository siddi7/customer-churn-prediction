#!/bin/bash

# Customer Churn Prediction ML Pipeline Setup Script
# This script sets up the complete development environment

set -e  # Exit on any error

echo "🚀 Setting up Customer Churn Prediction ML Pipeline..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is installed
check_python() {
    print_status "Checking Python installation..."
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
        print_success "Python $PYTHON_VERSION found"
        
        # Check if version is 3.8+
        if python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)"; then
            print_success "Python version is compatible (3.8+)"
        else
            print_error "Python 3.8+ is required. Current version: $PYTHON_VERSION"
            exit 1
        fi
    else
        print_error "Python 3 is not installed. Please install Python 3.8+ first."
        exit 1
    fi
}

# Check if Git is installed
check_git() {
    print_status "Checking Git installation..."
    if command -v git &> /dev/null; then
        GIT_VERSION=$(git --version | cut -d' ' -f3)
        print_success "Git $GIT_VERSION found"
    else
        print_error "Git is not installed. Please install Git first."
        exit 1
    fi
}

# Create virtual environment
setup_venv() {
    print_status "Setting up virtual environment..."
    
    if [ ! -d "venv" ]; then
        python3 -m venv venv
        print_success "Virtual environment created"
    else
        print_warning "Virtual environment already exists"
    fi
    
    # Activate virtual environment
    source venv/bin/activate || source venv/Scripts/activate
    print_success "Virtual environment activated"
    
    # Upgrade pip
    python -m pip install --upgrade pip
    print_success "Pip upgraded"
}

# Install dependencies
install_dependencies() {
    print_status "Installing dependencies..."
    
    # Install main dependencies
    pip install -r requirements.txt
    print_success "Main dependencies installed"
    
    # Install package in development mode
    pip install -e ".[dev]"
    print_success "Package installed in development mode"
    
    # Install pre-commit hooks
    pre-commit install
    print_success "Pre-commit hooks installed"
}

# Setup directories
setup_directories() {
    print_status "Creating project directories..."
    
    mkdir -p data/{raw,processed,features}
    mkdir -p models/{trained,artifacts}
    mkdir -p logs
    mkdir -p outputs/{models,evaluation,results}
    
    print_success "Project directories created"
}

# Initialize Git repository
setup_git() {
    print_status "Setting up Git repository..."
    
    if [ ! -d ".git" ]; then
        git init
        print_success "Git repository initialized"
    else
        print_warning "Git repository already exists"
    fi
    
    # Add all files
    git add .
    
    # Create initial commit if no commits exist
    if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
        git commit -m "feat: initial commit with complete ML pipeline"
        print_success "Initial commit created"
    else
        print_warning "Git repository already has commits"
    fi
}

# Run initial tests
run_tests() {
    print_status "Running initial tests..."
    
    # Run a quick test to ensure everything works
    python -c "
import sys
sys.path.insert(0, 'src')
from churn_prediction import ModelFactory
print('✅ Package imports successfully')
"
    
    # Run unit tests
    if command -v pytest &> /dev/null; then
        pytest tests/unit/ -v --tb=short
        print_success "Unit tests passed"
    else
        print_warning "pytest not found, skipping tests"
    fi
}

# Create sample data
create_sample_data() {
    print_status "Creating sample data..."
    
    python -c "
from churn_prediction.data.data_loader import create_sample_data
create_sample_data('data/raw/sample_churn_data.csv', n_samples=1000)
print('Sample data created: data/raw/sample_churn_data.csv')
"
    
    print_success "Sample data created"
}

# Test pipeline
test_pipeline() {
    print_status "Testing ML pipeline..."
    
    churn-train test-pipeline
    print_success "Pipeline test completed"
}

# Display setup summary
display_summary() {
    echo ""
    echo "🎉 Setup completed successfully!"
    echo ""
    echo "📋 Project Summary:"
    echo "  • Python environment: $(python --version)"
    echo "  • Virtual environment: venv/"
    echo "  • Sample data: data/raw/sample_churn_data.csv"
    echo "  • Project structure: Ready"
    echo "  • Dependencies: Installed"
    echo "  • Pre-commit hooks: Configured"
    echo ""
    echo "🚀 Quick Start Commands:"
    echo "  # Activate virtual environment"
    echo "  source venv/bin/activate  # On Windows: venv\\Scripts\\activate"
    echo ""
    echo "  # Train models"
    echo "  make train"
    echo ""
    echo "  # Run tests"
    echo "  make test"
    echo ""
    echo "  # Start API server"
    echo "  make serve"
    echo ""
    echo "  # Format code"
    echo "  make format"
    echo ""
    echo "📚 Documentation:"
    echo "  • README.md - Project overview and usage"
    echo "  • CONTRIBUTING.md - Development guidelines"
    echo "  • docs/ - Detailed documentation"
    echo ""
    echo "🔗 Next Steps:"
    echo "  1. Create GitHub repository"
    echo "  2. Set up CI/CD secrets"
    echo "  3. Configure deployment environments"
    echo "  4. Customize configuration in .env"
    echo ""
    print_success "Happy coding! 🎯"
}

# Main execution
main() {
    echo "========================================"
    echo " Customer Churn Prediction ML Pipeline"
    echo "========================================"
    echo ""
    
    check_python
    check_git
    setup_venv
    install_dependencies
    setup_directories
    setup_git
    create_sample_data
    run_tests
    test_pipeline
    display_summary
}

# Error handling
trap 'print_error "Setup failed! Check the error messages above."' ERR

# Run main function
main "$@"