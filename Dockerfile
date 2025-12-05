# Step 1: Use an official Python runtime as a parent image
# Using python:3.9-slim is a good balance between size and functionality.
FROM python:3.9-slim

# Step 2: Set the working directory in the container
# This is where your application code will live.
WORKDIR /app

# Step 3: Copy the dependencies file first to leverage Docker cache
# This is a key optimization. Docker will only re-run this step if requirements.txt changes.
COPY requirements.txt .

# Step 4: Install any needed packages specified in requirements.txt
# --no-cache-dir keeps the image size smaller.
# --timeout=600 gives pip 10 minutes to download files, preventing timeout errors on slow networks.
RUN pip install --no-cache-dir --timeout=600 -r requirements.txt

# Step 5: Copy the rest of your application code into the container
# This includes your app.py, and the /data and /frontend directories.
COPY . .

# Step 6: Expose the port your app runs on
# This tells Docker that the container listens on port 8000.
EXPOSE 8000

# Step 7: Define the command to run your application
# This command starts the Uvicorn server.
# It listens on 0.0.0.0 to be accessible from outside the container.
# The entrypoint is "app:app" which means the 'app' object in the 'app.py' file.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

