# Deploy the portfolio application

Use the public repository `barissoy/hospital-readmission-prediction`. The original app component and five JSON imports are unchanged. The deployment wrapper uses React 18.3.1 (matching the course starter) and Vite 8.4.6, with relative asset paths for GitHub project Pages URLs.

1. Open the repository root in VSCodium. Check `git status` and confirm no raw data, patient-level splits, virtual environments or node_modules are staged.
2. From `app/`, run `npm ci`, `npm run build` and `npm run preview`. Inspect the production preview locally, including the explorer, calibration and navigation. Node 24 is selected in `app/.node-version`.
3. Create an empty public GitHub repository named `hospital-readmission-prediction` (do not initialize a competing README). Review licensing decisions before making source public.
4. From the repository root, initialize Git on `main`, commit the reviewed files and add the remote `https://github.com/barissoy/hospital-readmission-prediction.git`. Push `main`.
5. In GitHub repository Settings → Pages, choose **GitHub Actions** as the source under Build and deployment. The provided workflow builds only the front end and publishes `app/dist`. If the initial workflow ran before Pages was enabled, re-run it from Actions.
6. Open `https://barissoy.github.io/hospital-readmission-prediction/`, check the final layout and test the controls. Only after the URL works, use it in the Medium article and LinkedIn announcement.

The standalone site uses a static React build; no Python server, database, domain purchase, API key or accounting service is needed. Do not upload patient-level records.
