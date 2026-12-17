# Run inside the conda env:  conda activate torch
PY ?= python
RUN = PYTHONPATH=src $(PY) -W ignore::UserWarning

.PHONY: setup validate train experiment final report test

setup:
	$(PY) -m pip install -r requirements.lock.txt
	$(RUN) -m replan.validate --download

validate:
	$(RUN) -m replan.validate

train:
	$(RUN) -m replan.train

experiment:
	$(RUN) -m replan.evaluate experiment
	$(RUN) -m replan.stats

final:
	$(RUN) -m replan.evaluate final --final

report:
	$(RUN) -m replan.report --gif

test:
	$(RUN) -m pytest -q
