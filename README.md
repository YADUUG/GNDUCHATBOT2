# GNDU Chatbot Deployment (Google Cloud Run)

## Prerequisites
- Google Cloud account
- gcloud CLI installed and authenticated
- Docker installed (for local builds)

## Environment Variables
Set these in Cloud Run (do NOT hardcode in code):
- `SECRET_KEY`: Django secret key
- `MISTRAL_API_KEY`: Your Mistral AI API key
- `DEBUG`: `False` for production

## Build and Deploy

1. **Build Docker image:**
   ```bash
   docker build -t gcr.io/YOUR_PROJECT_ID/gnduchatbot .
   ```
2. **Push to Google Container Registry:**
   ```bash
   docker push gcr.io/YOUR_PROJECT_ID/gnduchatbot
   ```
3. **Deploy to Cloud Run:**
   ```bash
   gcloud run deploy gnduchatbot \
     --image gcr.io/YOUR_PROJECT_ID/gnduchatbot \
     --platform managed \
     --region YOUR_REGION \
     --allow-unauthenticated \
     --set-env-vars SECRET_KEY=your-secret-key,MISTRAL_API_KEY=your-mistral-key,DEBUG=False
   ```

## Notes
- Static files are served by WhiteNoise.
- Place your PDFs in the `/app/data` directory (mount a volume or upload as needed).
- Logs are available in Google Cloud Console. 