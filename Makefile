.PHONY: install run test drift monitor serve dashboard reset clean

install:
	python -m pip install -e ".[dev]"

run:
	churn-mlops run

test:
	pytest -q

drift:
	churn-mlops simulate-drift --severity severe

monitor:
	churn-mlops monitor --input data/incoming/churn_drift_batch.csv

serve:
	churn-mlops serve

dashboard:
	churn-mlops dashboard

reset:
	churn-mlops reset --yes

clean: reset
