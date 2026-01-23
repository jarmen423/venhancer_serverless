"""
Storage utilities for Cloudflare R2 (S3-compatible) integration.

Handles downloading input videos and uploading enhanced outputs.
"""

import os
import logging
import tempfile
from typing import Optional
from urllib.parse import urlparse, unquote
import re

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
import requests

logger = logging.getLogger(__name__)


class R2Storage:
    """Cloudflare R2 storage client for video upload/download operations."""

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
        bucket_name: Optional[str] = None,
        public_domain: Optional[str] = None,
        presigned_url_expiry: int = 3600,
    ):
        """
        Initialize R2 storage client.

        Args:
            endpoint_url: R2 endpoint URL (e.g., https://<account_id>.r2.cloudflarestorage.com)
            access_key_id: R2 access key ID
            secret_access_key: R2 secret access key
            bucket_name: Default bucket name for operations
            public_domain: Optional custom domain for public URLs
            presigned_url_expiry: Expiry time for presigned URLs in seconds (default: 1 hour)
        """
        self.endpoint_url = endpoint_url or os.environ.get("R2_ENDPOINT_URL")
        self.access_key_id = access_key_id or os.environ.get("R2_ACCESS_KEY_ID")
        self.secret_access_key = secret_access_key or os.environ.get(
            "R2_SECRET_ACCESS_KEY"
        )
        self.bucket_name = bucket_name or os.environ.get("R2_BUCKET_NAME")
        self.public_domain = public_domain or os.environ.get("R2_PUBLIC_DOMAIN")
        self.presigned_url_expiry = int(
            os.environ.get("PRESIGNED_URL_EXPIRY", presigned_url_expiry)
        )

        # Validate required configuration
        if not all([self.endpoint_url, self.access_key_id, self.secret_access_key]):
            raise ValueError(
                "R2 credentials not configured. Set R2_ENDPOINT_URL, "
                "R2_ACCESS_KEY_ID, and R2_SECRET_ACCESS_KEY environment variables."
            )

        # Initialize S3 client with R2 configuration
        self._client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=self.access_key_id,
            aws_secret_access_key=self.secret_access_key,
            config=Config(
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "adaptive"},
            ),
        )

        logger.info(f"R2 storage initialized with endpoint: {self.endpoint_url}")

    def download_file(self, url: str, local_path: str) -> str:
        """
        Download a file from a URL to local path.

        Supports both R2 presigned URLs and regular HTTP URLs.

        Args:
            url: URL to download from (presigned R2 URL or any HTTP URL)
            local_path: Local path to save the file

        Returns:
            The local path where the file was saved
        """
        logger.info(f"Downloading file from: {url[:100]}...")

        # Ensure parent directory exists
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)

        # Download using requests (works for both presigned URLs and regular URLs)
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()

        # Get content length for progress logging
        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(local_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)

        logger.info(f"Downloaded {downloaded / 1024 / 1024:.2f} MB to {local_path}")
        return local_path

    def upload_file(
        self,
        local_path: str,
        key: str,
        bucket: Optional[str] = None,
        content_type: str = "video/mp4",
    ) -> str:
        """
        Upload a file to R2 bucket.

        Args:
            local_path: Path to local file to upload
            key: Object key (path within bucket)
            bucket: Bucket name (uses default if not specified)
            content_type: MIME type of the file

        Returns:
            The object key
        """
        bucket = bucket or self.bucket_name
        if not bucket:
            raise ValueError("Bucket name not specified and no default configured")

        logger.info(f"Uploading {local_path} to s3://{bucket}/{key}")

        file_size = os.path.getsize(local_path)

        # Use multipart upload for large files (>100MB)
        if file_size > 100 * 1024 * 1024:
            logger.info(
                f"Using multipart upload for {file_size / 1024 / 1024:.2f} MB file"
            )
            self._multipart_upload(local_path, bucket, key, content_type)
        else:
            with open(local_path, "rb") as f:
                self._client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=f,
                    ContentType=content_type,
                )

        logger.info(f"Upload complete: s3://{bucket}/{key}")
        return key

    def _multipart_upload(
        self,
        local_path: str,
        bucket: str,
        key: str,
        content_type: str,
        part_size: int = 50 * 1024 * 1024,  # 50MB parts
    ) -> None:
        """Perform multipart upload for large files."""
        # Initiate multipart upload
        response = self._client.create_multipart_upload(
            Bucket=bucket,
            Key=key,
            ContentType=content_type,
        )
        upload_id = response["UploadId"]

        parts = []
        part_number = 1

        try:
            with open(local_path, "rb") as f:
                while True:
                    data = f.read(part_size)
                    if not data:
                        break

                    response = self._client.upload_part(
                        Bucket=bucket,
                        Key=key,
                        UploadId=upload_id,
                        PartNumber=part_number,
                        Body=data,
                    )

                    parts.append(
                        {
                            "PartNumber": part_number,
                            "ETag": response["ETag"],
                        }
                    )
                    logger.info(f"Uploaded part {part_number}")
                    part_number += 1

            # Complete multipart upload
            self._client.complete_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
            )
        except Exception as e:
            # Abort multipart upload on failure
            self._client.abort_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
            )
            raise e

    def generate_presigned_url(
        self,
        key: str,
        bucket: Optional[str] = None,
        expiry: Optional[int] = None,
        method: str = "get_object",
    ) -> str:
        """
        Generate a presigned URL for an object.

        Args:
            key: Object key
            bucket: Bucket name (uses default if not specified)
            expiry: URL expiry time in seconds (uses default if not specified)
            method: S3 method ('get_object' for download, 'put_object' for upload)

        Returns:
            Presigned URL string
        """
        bucket = bucket or self.bucket_name
        expiry = expiry or self.presigned_url_expiry

        if not bucket:
            raise ValueError("Bucket name not specified and no default configured")

        url = self._client.generate_presigned_url(
            ClientMethod=method,
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=expiry,
        )

        # If a public domain is configured, replace the R2 endpoint
        if self.public_domain and method == "get_object":
            parsed = urlparse(url)
            # Replace host with public domain, keep path and query
            url = f"https://{self.public_domain}{parsed.path}?{parsed.query}"

        logger.info(f"Generated presigned URL for {key} (expires in {expiry}s)")
        return url

    def delete_file(self, key: str, bucket: Optional[str] = None) -> None:
        """
        Delete a file from R2 bucket.

        Args:
            key: Object key to delete
            bucket: Bucket name (uses default if not specified)
        """
        bucket = bucket or self.bucket_name
        if not bucket:
            raise ValueError("Bucket name not specified and no default configured")

        self._client.delete_object(Bucket=bucket, Key=key)
        logger.info(f"Deleted s3://{bucket}/{key}")


def parse_r2_url(
    url: str, endpoint_url: Optional[str] = None
) -> Optional[tuple[str, str]]:
    """
    Parse an R2 URL to extract bucket and key.

    Supports two URL formats:
    1. Virtual-hosted style: https://<bucket>.<account_id>.r2.cloudflarestorage.com/<key>
    2. Path style: https://<account_id>.r2.cloudflarestorage.com/<bucket>/<key>

    Args:
        url: The URL to parse
        endpoint_url: The configured R2 endpoint (e.g., https://<account_id>.r2.cloudflarestorage.com)

    Returns:
        Tuple of (bucket, key) if URL is an R2 URL, None otherwise
    """
    if not url:
        return None

    parsed = urlparse(url)
    host = parsed.netloc.lower()

    # Check if this is an R2 URL
    if "r2.cloudflarestorage.com" not in host:
        return None

    # Get the path without leading slash and query params
    path = unquote(parsed.path.lstrip("/"))
    if not path:
        return None

    # If endpoint_url is provided, check if this URL matches it (path style)
    if endpoint_url:
        endpoint_parsed = urlparse(endpoint_url)
        endpoint_host = endpoint_parsed.netloc.lower()

        if host == endpoint_host:
            # Path style: /<bucket>/<key>
            parts = path.split("/", 1)
            if len(parts) >= 2:
                return (parts[0], parts[1])
            return None

    # Check for virtual-hosted style: <bucket>.<account_id>.r2.cloudflarestorage.com
    # Pattern: bucket is the subdomain before account_id
    r2_pattern = r"^([^.]+)\.([a-f0-9]+)\.r2\.cloudflarestorage\.com$"
    match = re.match(r2_pattern, host)
    if match:
        bucket = match.group(1)
        return (bucket, path)

    # Fallback: path style without endpoint check
    # Host is <account_id>.r2.cloudflarestorage.com, path is /<bucket>/<key>
    account_pattern = r"^([a-f0-9]+)\.r2\.cloudflarestorage\.com$"
    if re.match(account_pattern, host):
        parts = path.split("/", 1)
        if len(parts) >= 2:
            return (parts[0], parts[1])

    return None


def download_video(
    url: str,
    local_path: Optional[str] = None,
    r2_client: Optional[boto3.client] = None,
    r2_endpoint_url: Optional[str] = None,
    r2_bucket: Optional[str] = None,
) -> str:
    """
    Download a video from any URL to a local path.

    Supports:
    - R2 URLs (authenticated via boto3 client if provided)
    - Presigned URLs (no auth needed)
    - Regular HTTP URLs

    Args:
        url: URL to download from
        local_path: Local path to save (auto-generated if not specified)
        r2_client: Optional boto3 S3 client for authenticated R2 downloads
        r2_endpoint_url: Optional R2 endpoint URL to help parse R2 URLs
        r2_bucket: Optional default bucket name (used if URL parsing finds no bucket)

    Returns:
        Local path where the video was saved
    """
    if local_path is None:
        # Generate a temp path
        suffix = ".mp4"
        if "." in url.split("/")[-1].split("?")[0]:
            suffix = "." + url.split("/")[-1].split("?")[0].split(".")[-1]
        fd, local_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

    # Ensure parent directory exists
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)

    # Check if this is an R2 URL that we can download with credentials
    r2_info = parse_r2_url(url, r2_endpoint_url)

    if r2_info and r2_client:
        bucket, key = r2_info
        logger.info(f"Downloading from R2 (authenticated): s3://{bucket}/{key}")

        try:
            r2_client.download_file(bucket, key, local_path)
            file_size = os.path.getsize(local_path)
            logger.info(f"Downloaded {file_size / 1024 / 1024:.2f} MB to {local_path}")
            return local_path
        except ClientError as e:
            logger.warning(
                f"R2 authenticated download failed: {e}, falling back to HTTP"
            )
            # Fall through to HTTP download

    # HTTP download (for presigned URLs, external URLs, or fallback)
    logger.info(f"Downloading video from: {url[:100]}...")

    response = requests.get(url, stream=True, timeout=600)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    downloaded = 0

    with open(local_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)

    logger.info(f"Downloaded {downloaded / 1024 / 1024:.2f} MB to {local_path}")
    return local_path
