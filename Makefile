.PHONY: data features baselines train eval rag agent loadtest test serve all

data:
	python -m orderpulse.data.policies
	python -m orderpulse.data.enrich

features:
	python -m orderpulse.features.pipeline

baselines:
	python -m orderpulse.models.baselines

train:
	python -m orderpulse.models.trainer

eval:
	python -m orderpulse.evaluation.model_eval

rag:
	python -m orderpulse.rag.retriever

agent:
	python -m orderpulse.evaluation.agent_eval

loadtest:
	python -m orderpulse.evaluation.load_test

test:
	pytest -v

serve:
	uvicorn orderpulse.api.main:app --host 0.0.0.0 --port 8000

all: data features baselines train eval rag agent loadtest test