# Forcasting-ai-training
A repo for training the ai model for forcasting


## Set up for Windows
* winget install AstralSoftware.Uv //for installing uv use in powershell
* uv sync // using in project folder to sync dependecies and python version. this will create a .venv for the project, that you should use.


## adding dependencies
add the dependency to pyproject.toml
then run uv sync in terminal

## downloading dataset
first download the dataset, this can be done with curl or from this [website](https://www.kaggle.com/api/v1/datasets/download/jeanmidev/smart-meters-in-london).
```shell
curl -L -o data/smart_meters_in_london.zip https://www.kaggle.com/api/v1/datasets/download/jeanmidev/smart-meters-in-london
```
Then unzip the file so that the files are in the data directory.

## Useing model training code.
* step 1 download dataset.
* step 2 run generate_formatted_data.py (takes long time)
* step 3 call the new doc, formatted_data_1200.csv(or change pathname in training code)
* and keep it in the root folder next to the readme.
