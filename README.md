# Still Waiting

Donors promise a few ringgit to a rescue pet and are charged only if the pet still has no home at its
day 30 or day 90 check-in. A small model, running in the browser, estimates how likely that is.

Entry for the Kaggle hackathon *PetFinder.my - AI Fur Good*. Not an official PetFinder.my service.
Demo pets are made up and payments are simulated.

| Path | What it is |
|---|---|
| `app/` | The whole web app: static files, no build step, no server |
| `app/ledger.js` | Pledge rules: promise, check in, charge, release, hold |
| `app/model.js`, `app/model.json` | The model in JavaScript and its weights |
| `notebook.py`, `notebook.ipynb` | Training, validation and export (same code) |
| `test.mjs` | Checks the browser model against the notebook, and the pledge rules |

Run the app: `python -m http.server 8123 --directory app`, then open http://localhost:8123

Run the tests (Node 20+): `node --test`

Retrain: put the competition data, or `petfinder-mini`, in `data/` and run the notebook (Python with
pandas, scikit-learn and matplotlib). It writes `app/model.json` and `app/fixtures.json`. On Kaggle it
finds the competition data by itself; download the two files from the output and put them in `app/`.

Publish: serve `app/` from any static host. Do not publish `data/`.

Training data: PetFinder.my. Code: MIT.
