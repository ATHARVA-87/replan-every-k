# Run inside the conda env:  conda activate torch
PY ?= python
RUN = PYTHONPATH=src $(PY) -W ignore::UserWarning

.PHONY: setup validate train experiment final report test train-flow v2-experiment v2-final v2-report train-mlp150k v21-experiment v21-report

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

# ---- v2 ----
train-flow:
	$(RUN) -m replan.train --kind flow

v2-experiment:
	$(RUN) -m replan.evaluate v2experiment
	$(RUN) -m replan.stats --v2

v2-final:
	$(RUN) -m replan.evaluate v2final --final

v2-report:
	$(RUN) -m replan.report --v2
	$(RUN) -m replan.report

# ---- v2.1 (development starts only) ----
train-mlp150k:
	$(RUN) -m replan.train --variant mlp150k

v21-experiment:
	$(RUN) -m replan.evaluate v21experiment
	$(RUN) -m replan.analysis_v21

v21-report:
	$(RUN) -m replan.report --v21
