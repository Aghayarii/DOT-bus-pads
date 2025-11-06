train:
	python -m src.buspads.model.train --config experiments/exp_local.yaml

infer:
	python -m src.buspads.infer --weights models/exp_local_unet_tiny/best.pt --images_dir data/interim/tiles/images --out_dir models/exp_local_unet_tiny/preds

test:
	pytest -q
