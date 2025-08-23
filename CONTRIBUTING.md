# Contributing to Customer Churn Prediction ML Pipeline

Thank you for your interest in contributing to the Customer Churn Prediction ML Pipeline! This document provides guidelines and instructions for contributing to the project.

## 📋 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Contributing Process](#contributing-process)
- [Development Guidelines](#development-guidelines)
- [Testing Guidelines](#testing-guidelines)
- [Documentation Guidelines](#documentation-guidelines)
- [Pull Request Process](#pull-request-process)
- [Release Process](#release-process)

## 📜 Code of Conduct

This project adheres to a Code of Conduct. By participating, you are expected to uphold this code. Please report unacceptable behavior to the project maintainers.

### Our Pledge

We pledge to make participation in our project a harassment-free experience for everyone, regardless of age, body size, disability, ethnicity, gender identity and expression, level of experience, nationality, personal appearance, race, religion, or sexual identity and orientation.

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Git
- Docker (optional but recommended)

### Development Setup

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/your-username/customer-churn-prediction.git
   cd customer-churn-prediction
   ```

3. **Set up the development environment**:
   ```bash
   make setup-dev
   ```

4. **Verify the setup**:
   ```bash
   make test
   ```

## 🔄 Contributing Process

### 1. Create an Issue

Before starting work, create an issue to discuss your proposed changes:

- **Bug fixes**: Use the bug report template
- **New features**: Use the feature request template
- **Documentation**: Create a simple issue describing the improvement

### 2. Create a Branch

Create a new branch for your work:

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

Branch naming conventions:
- `feature/` - for new features
- `fix/` - for bug fixes
- `docs/` - for documentation updates
- `refactor/` - for code refactoring
- `test/` - for test improvements

### 3. Make Changes

Follow the development guidelines below when making changes.

### 4. Test Your Changes

Before submitting, ensure all tests pass:

```bash
make ci  # Run all CI checks
```

### 5. Submit a Pull Request

Create a pull request using the provided template.

## 💻 Development Guidelines

### Code Style

- **Python**: Follow PEP 8 style guide
- **Line length**: Maximum 88 characters (Black default)
- **Imports**: Use isort for import organization
- **Type hints**: Required for all public functions
- **Docstrings**: Google-style docstrings for all modules, classes, and functions

### Code Quality Tools

The project uses several tools to maintain code quality:

```bash
# Format code
make format

# Check formatting
make format-check

# Run linting
make lint

# Type checking
mypy src/churn_prediction/
```

### Project Structure

Follow the established project structure:

```
src/churn_prediction/
├── api/              # FastAPI application
├── data/             # Data loading and preprocessing
├── features/         # Feature engineering
├── models/           # Model implementations
├── training/         # Training pipeline
├── evaluation/       # Model evaluation
├── mlops/           # MLOps components
├── monitoring/      # Monitoring and metrics
└── utils/           # Utility functions
```

### Coding Standards

#### Function Design
- Functions should be small and focused on a single responsibility
- Use descriptive names for functions and variables
- Avoid deep nesting (max 3 levels)
- Use early returns to reduce complexity

#### Error Handling
- Use specific exception types
- Include meaningful error messages
- Log errors appropriately
- Handle edge cases gracefully

#### Configuration
- Use environment variables for configuration
- Provide sensible defaults
- Document all configuration options

## 🧪 Testing Guidelines

### Test Structure

- **Unit tests**: Test individual functions and classes
- **Integration tests**: Test component interactions
- **End-to-end tests**: Test complete workflows

### Writing Tests

```python
import pytest
from unittest.mock import Mock, patch

class TestDataProcessor:
    """Test cases for data processor."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
    
    def test_process_data_success(self, sample_data):
        """Test successful data processing."""
        processor = DataProcessor()
        result = processor.process(sample_data)
        
        assert result is not None
        assert len(result) == len(sample_data)
    
    def test_process_data_empty_input(self):
        """Test processing with empty input."""
        processor = DataProcessor()
        
        with pytest.raises(ValueError, match="Empty data"):
            processor.process(pd.DataFrame())
```

### Test Requirements

- **Coverage**: Maintain >85% test coverage
- **Naming**: Use descriptive test names
- **Isolation**: Tests should be independent
- **Fixtures**: Use pytest fixtures for common test data
- **Mocking**: Mock external dependencies

### Running Tests

```bash
# Run all tests
make test

# Run specific test categories
make test-unit
make test-integration

# Run with coverage
pytest --cov=churn_prediction --cov-report=html
```

## 📚 Documentation Guidelines

### Code Documentation

- **Docstrings**: All public functions, classes, and modules must have docstrings
- **Type hints**: Required for all function parameters and return values
- **Comments**: Explain complex logic and business rules

### Documentation Format

Use Google-style docstrings:

```python
def train_model(X: pd.DataFrame, y: pd.Series, model_type: str) -> BaseModel:
    """Train a machine learning model.
    
    Args:
        X: Feature matrix with shape (n_samples, n_features).
        y: Target vector with shape (n_samples,).
        model_type: Type of model to train ('rf', 'xgb', 'nn').
    
    Returns:
        Trained model instance.
    
    Raises:
        ValueError: If model_type is not supported.
        RuntimeError: If training fails.
    
    Example:
        >>> X = pd.DataFrame({"feature1": [1, 2, 3]})
        >>> y = pd.Series([0, 1, 0])
        >>> model = train_model(X, y, "rf")
    """
```

### README Updates

When adding new features, update the README:
- Add new CLI commands
- Update installation instructions
- Add configuration options
- Include usage examples

## 🔍 Pull Request Process

### Before Submitting

1. **Rebase** your branch on the latest main:
   ```bash
   git fetch origin
   git rebase origin/main
   ```

2. **Run all checks**:
   ```bash
   make ci
   ```

3. **Update documentation** if needed

4. **Add tests** for new functionality

### Pull Request Requirements

- [ ] Clear description of changes
- [ ] All tests pass
- [ ] Code coverage maintained/improved
- [ ] Documentation updated
- [ ] No merge conflicts
- [ ] Follows project conventions

### Review Process

1. **Automated checks** must pass
2. **Code review** by maintainer
3. **Testing** in review environment
4. **Approval** and merge

### After Merge

- Delete your feature branch
- Pull the latest main branch
- Celebrate! 🎉

## 🚀 Release Process

### Version Numbering

We follow [Semantic Versioning](https://semver.org/):
- **MAJOR**: Breaking changes
- **MINOR**: New features (backward compatible)
- **PATCH**: Bug fixes (backward compatible)

### Release Steps

1. Update version in `setup.py` and `__init__.py`
2. Update CHANGELOG.md
3. Create release PR
4. After merge, create GitHub release
5. Automated deployment via CI/CD

## 🆘 Getting Help

### Support Channels

- **GitHub Issues**: For bugs and feature requests
- **GitHub Discussions**: For questions and general discussion
- **Email**: ml-team@company.com for private inquiries

### Resources

- [Project Documentation](docs/)
- [API Reference](docs/api/)
- [Model Documentation](docs/models/)
- [Deployment Guide](docs/deployment/)

## 🏆 Recognition

Contributors will be recognized in:
- CONTRIBUTORS.md file
- Release notes
- Project README
- Annual contributor highlights

## 📝 License

By contributing to this project, you agree that your contributions will be licensed under the same license as the project (MIT License).

---

Thank you for contributing to the Customer Churn Prediction ML Pipeline! Your contributions help make this project better for everyone. 🙏