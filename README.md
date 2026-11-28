# Hickathon team 37

## python environement

install uv: 

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then install the python env with 
```
uv sync
```

If you want to install optional deep learning dependency, run
```
uv sync --group dl
```
They are kinda big houwever, and I'm not sure we will be using them

To activate to environement, run 
```
source .venv/bin/activate
```
from the top-level directory

## Dataset

Download and place all data files in a `data` subdirectory of this dir

## Code

Train the transformer model with
```
python -m hickathon_team37.transformer
```
(ideally in the `runs`folder)

Then `predict_new_splits.ipynb` runs inference on 1000 lines of test dataset and plots correlation with mean A and V