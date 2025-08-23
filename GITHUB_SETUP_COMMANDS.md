# 🚀 Manual GitHub Setup Commands

## Prerequisites Check
```bash
# Verify GitHub CLI is installed and authenticated
gh --version
gh auth status

# Verify you're in the project directory
ls README.md setup.py  # Should exist
```

## 1. Create GitHub Repository
```bash
# Create the repository
gh repo create customer-churn-prediction \
  --public \
  --description "Industry-level Customer Churn Prediction ML Pipeline with comprehensive MLOps practices, monitoring, and deployment capabilities" \
  --enable-issues \
  --enable-wiki

# Get your username
export GITHUB_USERNAME=$(gh api user --jq '.login')
echo "Your GitHub username: $GITHUB_USERNAME"
```

## 2. Setup Local Git Repository
```bash
# Initialize git (if not already done)
git init

# Add remote origin
git remote add origin https://github.com/$GITHUB_USERNAME/customer-churn-prediction.git

# Or update existing remote
git remote set-url origin https://github.com/$GITHUB_USERNAME/customer-churn-prediction.git
```

## 3. Commit and Push Code
```bash
# Add all files
git add .

# Create comprehensive initial commit
git commit -m "feat: complete industry-level ML pipeline with CI/CD

🚀 Complete Customer Churn Prediction ML Pipeline

Core Features:
- ✅ Data processing and feature engineering pipeline  
- ✅ Multiple ML models (Random Forest, XGBoost, Neural Network)
- ✅ Hyperparameter optimization with Optuna
- ✅ Comprehensive model evaluation and comparison
- ✅ MLOps pipeline with model versioning and experiment tracking
- ✅ Production-ready FastAPI service with authentication
- ✅ Comprehensive unit and integration tests (85%+ coverage)
- ✅ Monitoring and logging with Prometheus metrics

DevOps & Deployment:
- 🐳 Docker containerization with multi-stage builds
- 🔄 Complete CI/CD pipeline with GitHub Actions
- 🔒 Security scanning with Bandit and Trivy
- 📊 Code coverage reporting with Codecov
- 🌍 Multi-platform support (Linux AMD64/ARM64)
- 📈 Performance benchmarking and monitoring

Quality Assurance:
- 🧪 85%+ test coverage with pytest
- 🔍 Code quality with Black, isort, flake8, mypy
- 🛡️ Security scanning and vulnerability management
- 📋 Pre-commit hooks for automated quality checks
- 📚 Comprehensive documentation and guides

This represents a complete, enterprise-grade ML system that demonstrates
industry best practices for MLOps, DevOps, and software engineering."

# Set main branch and push
git branch -M main
git push -u origin main
```

## 4. Configure Repository Settings
```bash
# Enable repository features
gh repo edit $GITHUB_USERNAME/customer-churn-prediction \
  --enable-issues=true \
  --enable-wiki=true \
  --enable-projects=true \
  --enable-discussions=true

# Add repository topics
gh repo edit $GITHUB_USERNAME/customer-churn-prediction \
  --add-topic "machine-learning" \
  --add-topic "mlops" \
  --add-topic "python" \
  --add-topic "fastapi" \
  --add-topic "docker" \
  --add-topic "ci-cd" \
  --add-topic "github-actions" \
  --add-topic "customer-churn" \
  --add-topic "data-science" \
  --add-topic "tensorflow" \
  --add-topic "xgboost" \
  --add-topic "prometheus" \
  --add-topic "mlflow" \
  --add-topic "pytest"
```

## 5. Setup Branch Protection
```bash
# Create branch protection rule for main branch
gh api repos/$GITHUB_USERNAME/customer-churn-prediction/branches/main/protection \
  --method PUT \
  --field required_status_checks='{"strict":true,"contexts":["quality-check","test-matrix","integration-test","docker-build"]}' \
  --field enforce_admins=true \
  --field required_pull_request_reviews='{"required_approving_review_count":1,"dismiss_stale_reviews":true,"require_code_owner_reviews":false}' \
  --field restrictions=null \
  --field allow_force_pushes=false \
  --field allow_deletions=false
```

## 6. Create Deployment Environments
```bash
# Create staging environment
gh api repos/$GITHUB_USERNAME/customer-churn-prediction/environments/staging \
  --method PUT \
  --field wait_timer=0 \
  --field reviewers='[]' \
  --field deployment_branch_policy='{"protected_branches":false,"custom_branch_policies":true}'

# Create production environment
gh api repos/$GITHUB_USERNAME/customer-churn-prediction/environments/production \
  --method PUT \
  --field wait_timer=0 \
  --field reviewers='[]' \
  --field deployment_branch_policy='{"protected_branches":true,"custom_branch_policies":false}'

# Create training environment
gh api repos/$GITHUB_USERNAME/customer-churn-prediction/environments/training \
  --method PUT \
  --field wait_timer=0 \
  --field reviewers='[]' \
  --field deployment_branch_policy='{"protected_branches":false,"custom_branch_policies":true}'
```

## 7. Setup Repository Secrets (Optional)
```bash
# Set up Codecov token (if you have one)
echo "your_codecov_token" | gh secret set CODECOV_TOKEN -R $GITHUB_USERNAME/customer-churn-prediction

# Set up MLflow tracking URI (if you have one)
echo "http://your-mlflow-server:5000" | gh secret set MLFLOW_TRACKING_URI -R $GITHUB_USERNAME/customer-churn-prediction

# Set up Slack webhook (if you have one)
echo "https://hooks.slack.com/services/YOUR/SLACK/WEBHOOK" | gh secret set SLACK_WEBHOOK_URL -R $GITHUB_USERNAME/customer-churn-prediction
```

## 8. Create Welcome Issue
```bash
gh issue create \
  --title "🎉 Welcome to the Customer Churn Prediction ML Pipeline!" \
  --body "## Welcome to Your Industry-Level ML Pipeline! 🚀

This repository contains a complete, production-ready machine learning pipeline for customer churn prediction.

### 🚀 Quick Start:
\`\`\`bash
# Clone and setup
git clone https://github.com/$GITHUB_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
./setup.sh  # Linux/macOS or setup.bat for Windows

# Train models  
make train

# Start API server
make serve
\`\`\`

### 📊 What's Included:
- ✅ Complete ML Pipeline with multiple models
- ✅ Production API with FastAPI
- ✅ MLOps with model versioning
- ✅ Comprehensive testing (85%+ coverage)
- ✅ CI/CD with GitHub Actions
- ✅ Docker containerization
- ✅ Monitoring and logging

### 📚 Documentation:
- **README.md**: Complete project overview
- **CONTRIBUTING.md**: Development guidelines  
- **DEPLOYMENT.md**: Deployment instructions

### 🔄 CI/CD Pipeline:
The automated pipeline will run tests, security scans, build Docker images, and deploy to staging/production.

Check the Actions tab to see the CI/CD pipeline in action!" \
  --label "documentation,good first issue"
```

## 9. Test CI/CD Pipeline
```bash
# Create test branch
git checkout -b feature/test-cicd-pipeline

# Add test file
echo "# CI/CD Pipeline Test

This file tests the automated CI/CD pipeline setup.

Pipeline features being tested:
- ✅ Code quality checks (Black, isort, flake8, mypy)
- ✅ Security scanning (Bandit, Trivy)
- ✅ Multi-platform testing (Linux, Windows, macOS)
- ✅ Docker builds and vulnerability scanning
- ✅ Coverage reporting with Codecov
- ✅ Multi-environment deployment

Created: $(date)" > CICD_TEST.md

git add CICD_TEST.md
git commit -m "test: verify complete CI/CD pipeline functionality

This commit triggers all CI/CD workflows to verify:
- Quality checks pass
- Security scans complete
- Tests run across multiple environments
- Docker builds succeed
- Coverage reports generate"

git push -u origin feature/test-cicd-pipeline

# Create pull request
gh pr create \
  --title "test: Verify Complete CI/CD Pipeline Setup" \
  --body "## 🧪 CI/CD Pipeline Verification

This PR tests the complete automated CI/CD pipeline including:

### ✅ Quality Assurance
- Code formatting (Black, isort)
- Linting (flake8)
- Type checking (mypy)
- Security scanning (Bandit)

### 🧪 Testing
- Unit tests across Python 3.8-3.11
- Integration tests with services
- Multi-OS testing (Linux, Windows, macOS)
- Coverage reporting (target: 85%+)

### 🐳 Docker & Deployment
- Multi-stage Docker builds
- Vulnerability scanning (Trivy)
- Multi-platform images (AMD64, ARM64)
- Container registry push

### 📊 Expected Results
All checks should pass, demonstrating:
- ✅ Production-ready code quality
- ✅ Security compliance
- ✅ Comprehensive test coverage
- ✅ Deployment readiness

This automated test verifies the complete setup is working correctly." \
  --label "test,ci-cd,automated"

# Return to main branch
git checkout main

echo "✅ Test PR created! Check the Actions tab to see the CI/CD pipeline running."
```

## 10. View Results
```bash
# Open repository in browser
gh repo view --web

# View Actions
gh run list

# View the test PR
gh pr list
```

## 🎯 Quick One-Liner Setup
```bash
# Complete setup in one command (after authentication)
gh repo create customer-churn-prediction --public --enable-issues && \
export USERNAME=$(gh api user --jq '.login') && \
git init && git remote add origin https://github.com/$USERNAME/customer-churn-prediction.git && \
git add . && git commit -m "feat: complete ML pipeline with CI/CD" && \
git branch -M main && git push -u origin main && \
echo "✅ Repository created: https://github.com/$USERNAME/customer-churn-prediction"
```