# scripts/s3.py
import os
import boto3

bucket_name = "mybucket-1758719891"  # replace with your bucket name
s3 = boto3.client("s3", region_name="us-east-1")

def download_dir(local_path: str, model_name: str):
    """
    Download an entire model directory from S3 into local storage.
    """
    s3_prefix = "ml-models/" + model_name
    os.makedirs(local_path, exist_ok=True)

    paginator = s3.get_paginator("list_objects_v2")
    for result in paginator.paginate(Bucket=bucket_name, Prefix=s3_prefix):
        if "Contents" in result:
            for key in result["Contents"]:
                s3_key = key["Key"]

                # Skip folder placeholders
                if s3_key.endswith("/"):
                    continue

                local_file = os.path.join(local_path, os.path.relpath(s3_key, s3_prefix))
                os.makedirs(os.path.dirname(local_file), exist_ok=True)

                print(f"Downloading {s3_key} -> {local_file}")
                s3.download_file(bucket_name, s3_key, local_file)



# if you are using computer vision model, then you need to upload images to s3 bucket first, 

