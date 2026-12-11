PYTHON ?= python3

.PHONY: data summary validate calibrate predict experiments exploratory statistics garch figures numbers test all
.NOTPARALLEL:

data:
	$(PYTHON) -m data.download

summary:
	$(PYTHON) -m analysis.stylized_facts

validate:
	$(PYTHON) -m analysis.validation

calibrate:
	$(PYTHON) -m analysis.calibration

predict:
	$(PYTHON) -m analysis.prediction

experiments:
	$(PYTHON) -m analysis.experiments

exploratory:
	$(PYTHON) -m analysis.exploratory

statistics:
	$(PYTHON) -m analysis.statistics

garch:
	$(PYTHON) -m analysis.garch

figures:
	$(PYTHON) -m analysis.figures

numbers:
	$(PYTHON) -m analysis.report_numbers

test:
	$(PYTHON) -m pytest

all: data summary validate calibrate predict experiments exploratory statistics garch figures numbers
