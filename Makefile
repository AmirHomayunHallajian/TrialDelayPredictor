install:
	pip install -r requirements.txt

data:
	python scripts/generate_synthetic_clinical_ops_data.py
features:
	python scripts/feature_engineering.py
train:
	python scripts/train_models.py
evaluate:
	python scripts/evaluate_models.py
explain:
	python scripts/explain_models.py
outputs:
	python scripts/create_dashboard_outputs.py
test:
	pytest
all: data features train evaluate explain outputs
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
