# Application Deployment

The application is a standalone React/Vite website that uses frozen
model parameters and aggregate research results stored locally in JSON files.

The published application is available at:

https://barissoy.github.io/hospital-readmission-prediction/

## Prerequisites

- Git
- Node.js 24 (recommended; used by the deployment workflow)
- npm

The application does not require Python, a database, an API key or a backend server.

## Local Development

Clone the repository:

```bash
git clone https://github.com/barissoy/hospital-readmission-prediction.git
cd hospital-readmission-prediction/app
```

Install dependencies and start the development server:

```bash
npm ci
npm run dev
```

Open the local URL displayed in the terminal.

## Production Build

From the `app/` directory, run:

```bash
npm run build
npm run preview
```

The production build is generated in `app/dist/`.

Verify that the application loads correctly, including the model explorer,
calibration charts, navigation and interactive controls.

## Deployment to GitHub Pages

1. Fork the repository or use a GitHub repository containing the project files.
2. Enable GitHub Actions if necessary.
3. Open the repository's **Settings → Pages**.
4. Under **Build and deployment**, select **GitHub Actions** as the source.
5. Run the provided workflow from the Actions tab or push a commit to `main`.
6. Open the deployment URL reported by GitHub Pages and verify that the
   production application functions correctly.

The workflow is defined in `.github/workflows/deploy.yml`.
It installs the frontend dependencies, builds the application and
publishes `app/dist/`.

Vite is configured to use relative asset paths, allowing deployment
under a GitHub Pages project URL.

## Data and Privacy

The application uses only frozen model coefficients and aggregate
research results. It does not retrain the model or access patient-level data.

Do not commit or deploy raw healthcare records, recreated patient-level
partitions, virtual environments or generated dependency directories.